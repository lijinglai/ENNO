"""Predictions of the trained IR069 models (seed 0, best validation) for the figures; no training.

Every model is evaluated on the whole test set as in its training script (the pooled MSE per lead is compared with
results/sevir/<name>/test_best.json) and the predictions for one event are saved (results/sevir/figures/pred_<model>.npz).
The event is the one whose ENNO error, averaged over the leads 5, ..., 60 min, is the median over the test events; the enno
run selects it (event.json) and must come first.
  enno          : 10-min steps, odd leads with one final 5-min step
  osgfno        : every lead by one jump
  kno, convlstm : 10-min steps, odd leads by linear interpolation in time

    python sevir/predict_ir069.py --model enno       (then kno, convlstm)
The evaluation can be split: --part i evaluates the events i::8, --merge combines the parts and selects the event,
--event-only skips the evaluation on the whole test set.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["enno", "kno", "osgfno", "convlstm"], required=True)
p.add_argument("--part", type=int, default=None)
p.add_argument("--sub", type=int, default=1, help="with --part: only every sub-th event of the part")
p.add_argument("--merge", action="store_true")
p.add_argument("--event-only", action="store_true")
a = p.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "sevir")
OUT = os.path.join(RES, "figures")
os.makedirs(OUT, exist_ok=True)
NAME = dict(enno="ir069f_encrec_couple_s0",kno="ir069f_kno_s0", osgfno="ir069f_osgfno_s0", convlstm="ir069f_convlstm_s0")[a.model]
KEY = dict(enno="10min", kno="10min+interp", osgfno="60min", convlstm="10min+interp")[a.model]
norm = json.load(open(f"{ROOT}/data/sevir/ir069_full_norm.json"))
OFF, SC = float(norm["mean"]), float(norm["std"])
ORIGIN, H, SO, TIN, B = 36, 12, 2, 10, 25
D = np.load(f"{ROOT}/data/sevir/test_192_ir069_full.npy", mmap_mode="r")
HERE = os.path.dirname(os.path.abspath(__file__))

if a.model == "enno":
    src = open(os.path.join(HERE, "train_sevir.py")).read()
    head = src[:src.index("# ---------------- training ----------------")]        # data scales and model, as trained
    sys.argv = ("train_sevir.py --dataset ir069 --tag 192_ir069_full_obs2 --test-tag 192_ir069_full --norm "
                "ir069_full_norm.json --n-train 10340 --n-val 500 --n-test 2439 --obs-stride 2 --taus 2,4 --rollout 12 "
                "--phi1 --steps 50000 --val-every 1000 --eval-steps 1,2,3,4,6,12 --seed 0 --tin 10 --latent 4 --recon 1 "
                "--couple --name figures").split()
    g = {"__name__": "head", "__file__": os.path.join(HERE, "train_sevir.py")}
    exec(compile(head, "train_sevir_head", "exec"), g)
    eqx, jnp = g["eqx"], g["jnp"]
    m = eqx.tree_deserialise_leaves(f"{RES}/{NAME}/model_best.eqx", g["model"])

    def predict(X):
        w = g["enc_states"](m, jnp.asarray((X[:, ORIGIN - SO * (TIN - 1):ORIGIN + 1:SO].astype(np.float32) - OFF) / SC))
        chain, out = [w], []
        for _ in range(H // SO):
            chain.append(g["step_states"](m, chain[-1], 10.0))
        for L in range(1, H + 1):
            q, r = divmod(L, SO)
            out.append(np.asarray(g["dec_states"](m, chain[q] if r == 0 else g["step_states"](m, chain[q], 5.0))))
        return np.stack(out, 1)
else:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = a.model == "convlstm"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.model == "kno":
        sys.path.insert(0, os.path.join(ROOT, "third_party"))
        from koopmanlab.models import kno
        m = kno.KNO2d(kno.encoder_mlp(TIN, 16), kno.decoder_mlp(TIN, 16), 16, modes_x=12, modes_y=12, decompose=6)
    elif a.model == "osgfno":
        sys.path.insert(0, os.path.join(ROOT, "third_party"))
        from due.networks.fno import osg_fno2d
        torch.set_float32_matmul_precision("highest")
        cfg = dict(problem_dim=1, modes1=12, modes2=12, depth=4, width=6, activation="gelu")
        m = osg_fno2d(np.full(1, -1.0, np.float32), np.full(1, 1.0, np.float32), 10.0, 60.0, cfg, multiscale=False)
    else:
        src = open(os.path.join(HERE, "train_convlstm_ir069.py")).read()
        i0, i1 = src.index("class ConvLSTMNowcast"), src.index("def make_model():")
        sys.path.insert(0, os.path.join(ROOT, "third_party"))
        from convlstm import ConvLSTMCell
        g = dict(nn=torch.nn, torch=torch, checkpoint=None, ConvLSTMCell=ConvLSTMCell, N=192)
        exec(compile(src[i0:i1], "convlstm_model", "exec"), g)
        m = g["ConvLSTMNowcast"]()
    m = m.to(dev)
    m.load_state_dict(torch.load(f"{RES}/{NAME}/model_best.pt", map_location=dev))
    m.eval()

    @torch.no_grad()
    def predict(X):
        X = (torch.from_numpy(X).to(dev).float() - OFF) / SC
        if a.model == "osgfno":
            u, out = X[:, ORIGIN], []
            for L in range(1, H + 1):
                tt = torch.full(u.shape + (1,), 2 * (5.0 * L - 35.0) / 50.0, device=dev)
                out.append(m(torch.cat([u[..., None], tt], dim=-1))[..., 0])
            return torch.stack(out, 1).cpu().numpy()
        win = X[:, ORIGIN - SO * (TIN - 1):ORIGIN + 1:SO]
        states = [win[:, -1]]
        for _ in range(H // SO):
            y = m(win.permute(0, 2, 3, 1))[0][..., -1] if a.model == "kno" else m(win)
            states.append(y)
            win = torch.cat([win[:, 1:], y[:, None]], dim=1)
        out = [states[L // 2] if L % 2 == 0 else 0.5 * (states[L // 2] + states[L // 2 + 1]) for L in range(1, H + 1)]
        return torch.stack(out, 1).cpu().numpy()

t0, ev = time.time(), []


def errors(X):
    tgt = (X[:, ORIGIN + 1:ORIGIN + H + 1].astype(np.float32) - OFF) / SC
    return ((predict(X) - tgt) ** 2).mean(axis=(2, 3), dtype=np.float64)


if a.event_only:
    k = json.load(open(f"{OUT}/event.json"))["event"]
    X = np.asarray(D[k:k + 1])
    e = errors(X)[0]
    np.savez_compressed(f"{OUT}/pred_{a.model}.npz", event=k, mse=e,
                        pred=((predict(X)[0] * SC + OFF) / 100).astype(np.float16),
                        truth=(X[0, ORIGIN - SO * (TIN - 1):] / 100).astype(np.float16))
    print(f"{a.model}: event {k}: mean MSE {e.mean():.5f}", flush=True)
    raise SystemExit(0)
idx = np.arange(len(D)) if a.part is None else np.arange(a.part, len(D), 8)[::a.sub]
if a.merge:
    ev = np.zeros((len(D), H))
    for i in range(8):
        ev[i::8] = np.load(f"{OUT}/part_{a.model}_{i}.npy")
else:
    for i in range(0, len(idx), B):
        ev.append(errors(np.stack([D[j] for j in idx[i:i + B]])))
        if i % (4 * B) == 0:
            print(f"{i + B}/{len(idx)} events, {time.time() - t0:.0f} s", flush=True)
    ev = np.concatenate(ev)
if a.part is not None:
    np.save(f"{OUT}/{'part' if a.sub == 1 else 'sub'}_{a.model}_{a.part}.npy", ev)
    if a.sub > 1:
        np.save(f"{OUT}/subidx_{a.model}_{a.part}.npy", idx)
    print(f"part {a.part}: {len(ev)} events in {time.time() - t0:.0f} s", flush=True)
    raise SystemExit(0)
ref = np.array(json.load(open(f"{RES}/{NAME}/test_best.json"))["anylead"][KEY]["mse"])
print(f"{a.model}: {len(ev)} events in {time.time() - t0:.0f} s; mean {ev.mean():.6f}, reported {ref.mean():.6f}; largest "
      f"relative difference per lead {np.abs(ev.mean(0) / ref - 1).max():.2e}", flush=True)
np.save(f"{OUT}/ev_{a.model}.npy", ev)
if a.model == "enno":
    e = ev.mean(1)
    k = int(np.argsort(e)[len(e) // 2])
    json.dump(dict(event=k, mse=float(e[k]), median=float(np.median(e))), open(f"{OUT}/event.json", "w"))
k = json.load(open(f"{OUT}/event.json"))["event"]
X = np.asarray(D[k:k + 1])
np.savez_compressed(f"{OUT}/pred_{a.model}.npz", event=k, mse=ev[k],
                    pred=((predict(X)[0] * SC + OFF) / 100).astype(np.float16),
                    truth=(X[0, ORIGIN - SO * (TIN - 1):] / 100).astype(np.float16))
print(f"event {k}: mean MSE {ev[k].mean():.5f}", flush=True)
