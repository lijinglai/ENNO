"""KNO (KoopmanLab KNO2d, third_party/koopmanlab) on SEVIR IR069, with the settings of the Swift-Hohenberg example: o = 16,
12 x 12 modes, r = 6, MLP encoder/decoder over the input frames, 74,346 real parameters; loss 5 MSE(prediction) +
0.5 sum MSE(reconstruction) over a ten-step rollout, Adam (learning rate 1e-4, weight decay 1e-4), batch 20, learning
rate halved after 80% of the updates.

Data and protocol as sevir/train_sevir.py. The model step is the observation interval (10 min) and the inputs are the
last --tin observed frames. Test from origin 36: predictions at 10, 20, ..., 60 min; the leads 5, 15, ..., 55 min by linear
interpolation in time between the neighbouring predictions (5 min: between the last input frame and the 10-min
prediction).

    python sevir/train_kno_sevir.py --name ir069f_kno_s0 --seed 0 --obs-stride 2 --steps 50000 --val-every 1000
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party"))
from koopmanlab.models import kno  # noqa: E402  (seeds torch with 0 at import; seeded again below)

p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(ROOT, "data", "sevir"))
p.add_argument("--dataset", choices=["ir069"], default="ir069")
p.add_argument("--tag", default=None, help="train/val file train_val_<tag>.npy")
p.add_argument("--test-tag", default="192_ir069_full")
p.add_argument("--norm", default="ir069_full_norm.json")
p.add_argument("--obs-stride", type=int, default=2, help="2 = train/val arrays hold every second frame (10 min)")
p.add_argument("--n-train", type=int, default=10340)
p.add_argument("--n-val", type=int, default=500)
p.add_argument("--n-test", type=int, default=2439)
p.add_argument("--o", type=int, default=16)
p.add_argument("--m", type=int, default=12)
p.add_argument("--r", type=int, default=6)
p.add_argument("--tin", type=int, default=10)
p.add_argument("--tout", type=int, default=10)
p.add_argument("--stride", type=int, default=1,
               help="model step in frames (1 = 5 min, 2 = 10 min); input frames are taken at the same spacing")
p.add_argument("--steps", type=int, default=10000)
p.add_argument("--batch", type=int, default=20)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--val-every", type=int, default=500)
p.add_argument("--log-every", type=int, default=100)
p.add_argument("--eval-batch", type=int, default=25)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out-root", default=os.path.join(ROOT, "results", "sevir"))
p.add_argument("--name", required=True)
p.add_argument("--time-budget", type=float, default=0.0,
               help="seconds per job (0 = off): checkpoint and exit 0, the next job resumes")
args = p.parse_args()

T_JOB = time.time()
out = os.path.join(args.out_root, args.name)
os.makedirs(out, exist_ok=True)
if args.time_budget > 0 and os.path.exists(os.path.join(out, "summary.json")):
    print("run already finished (summary.json exists)", flush=True)
    raise SystemExit(0)
json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=1)


def over_budget(frac=1.0):
    return args.time_budget > 0 and time.time() - T_JOB > frac * args.time_budget
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", flush=True)

# ---------------- data (as train_sevir.py) ----------------
NT, ORIGIN, HORIZON = 49, 36, 12
tag = "192_ir069_full_obs2"
norm = json.load(open(os.path.join(args.data, args.norm)))
OFFSET, SCALE = float(norm["mean"]), float(norm["std"])      # u = (x - mean) / std (as train_sevir.py)
tag = args.tag or tag
test_tag = args.test_tag or tag
TIN, TOUT, S = args.tin, args.tout, args.stride
SO = args.obs_stride
assert SO == 1 or S == 1, "with --obs-stride the model step is the observation interval (--stride 1)"
assert (NT - 1 - ORIGIN) % S == 0 and HORIZON % S == 0 and ORIGIN - (TIN - 1) * S >= 0
t0 = time.time()
tv = np.load(os.path.join(args.data, f"train_val_{tag}.npy"), mmap_mode="r")
assert tv.shape[1] == (NT - 1) // SO + 1, tv.shape
train_np = tv[:args.n_train] if SO > 1 else np.ascontiguousarray(tv[:args.n_train]).astype(np.int16)
val_np = np.ascontiguousarray(tv[args.n_train:args.n_train + args.n_val]).astype(np.int16)
test_np = np.load(os.path.join(args.data, f"test_{test_tag}.npy"), mmap_mode="r")[:args.n_test]
if SO == 1:
    test_np = np.ascontiguousarray(test_np).astype(np.int16)
NT_OBS, ORIGIN_OBS, HORIZON_OBS = train_np.shape[1], ORIGIN // SO, HORIZON // SO
CKP = os.path.join(out, "ckpt.pt")
CK = torch.load(CKP, map_location="cpu", weights_only=False) if (args.time_budget > 0 and os.path.exists(CKP)) else None
TRAINED = CK is not None and CK["trained"]
N = train_np.shape[-1]
print(f"data: train {train_np.shape}, val {val_np.shape}, test {test_np.shape} ({time.time() - t0:.0f} s)", flush=True)
U = None if TRAINED else torch.from_numpy(np.ascontiguousarray(train_np)).to(dev)
print(f"training data on the device: {U is not None} ({time.time() - t0:.0f} s)", flush=True)


def to_float(x):
    return (x.float() - OFFSET) / SCALE


# ---------------- model (koopmanlab koopman.compile with backbone KNO2d, autoencoder MLP) ----------------
torch.manual_seed(args.seed)
np.random.seed(args.seed)
enc = kno.encoder_mlp(TIN, args.o)
dec = kno.decoder_mlp(TIN, args.o)
model = kno.KNO2d(enc, dec, args.o, modes_x=args.m, modes_y=args.m, decompose=args.r).to(dev)
n_params = sum(q.numel() * (2 if q.is_complex() else 1) for q in model.parameters())
print(f"KNO params (real): {n_params}  (o={args.o}, m={args.m}, r={args.r}, t_in={TIN})", flush=True)
opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=int(0.8 * args.steps), gamma=0.5)
mse = torch.nn.MSELoss()


@torch.no_grad()
def rollout(m, hist, n):
    """hist (B, T_in, N, N) float -> predictions (n, B, N, N), autoregressive steps."""
    xx = hist.permute(0, 2, 3, 1)
    preds = []
    for _ in range(n):
        im, _ = m(xx)
        preds.append(im[..., -1])
        xx = torch.cat((xx[..., 1:], im[..., -1:]), dim=-1)
    return torch.stack(preds)


# ---------------- prediction and test errors ----------------
def predict(m, X, origin, n, hs=None):
    hs = S if hs is None else hs                                              # frame spacing of the history
    if m is None:                                                             # persistence
        u0 = to_float(X[:, origin])
        return u0.unsqueeze(0).expand((n,) + u0.shape)
    return rollout(m, to_float(X[:, origin - (TIN - 1) * hs:origin + 1:hs]), n)


def evaluate_obs(m, D):
    """--obs-stride protocol on the full test array: model steps of SO frames from ORIGIN (history every SO frames);
    every lead 1..HORIZON frames, the ones between model steps by linear interpolation in time."""
    n = HORIZON // SO
    se, ae, ev = np.zeros(HORIZON), np.zeros(HORIZON), []
    for i in range(0, len(D), args.eval_batch):
        X = torch.from_numpy(D[i:i + args.eval_batch]).to(dev)
        pred = predict(m, X, ORIGIN, n, hs=SO)                                # (n, B, N, N) at SO, 2 SO, ... frames
        full = torch.cat([to_float(X[:, ORIGIN]).unsqueeze(0), pred])        # index j = j*SO frames
        evb = np.zeros((X.shape[0], HORIZON))
        for Lf in range(1, HORIZON + 1):
            q, r = divmod(Lf, SO)
            p_ = full[q] if r == 0 else full[q] + (r / SO) * (full[q + 1] - full[q])
            d = p_ - to_float(X[:, ORIGIN + Lf])
            se[Lf - 1] += float((d ** 2).double().sum())
            ae[Lf - 1] += float(d.abs().double().sum())
            evb[:, Lf - 1] = (d ** 2).mean(dim=(1, 2)).cpu().numpy()
        ev.append(evb)
    ev = np.concatenate(ev)
    cnt = len(D) * N * N
    mse = se / cnt
    obs = (np.arange(1, HORIZON + 1) % SO) == 0
    return {"origin": ORIGIN, "obs_stride": SO, "anylead": {f"{5 * SO}min+interp": dict(
        lead_min=(5.0 * np.arange(1, HORIZON + 1)).tolist(), mse=mse.tolist(), mae=(ae / cnt).tolist(),
        mse_event_mean=ev.mean(0).tolist(), mse_event_se=(ev.std(0, ddof=1) / np.sqrt(len(ev))).tolist(),
        mean_all=float(mse.mean()), mean_observed_leads=float(mse[obs].mean()),
        mean_intermediate_leads=float(mse[~obs].mean()))}}


def val_error(m):
    se = 0.0
    for i in range(0, len(val_np), args.eval_batch):
        X = torch.from_numpy(val_np[i:i + args.eval_batch]).to(dev)
        pred = predict(m, X, ORIGIN_OBS, HORIZON_OBS // S)
        tgt = to_float(X[:, ORIGIN_OBS + S:ORIGIN_OBS + 1 + HORIZON_OBS:S]).transpose(0, 1)
        se += float(((pred - tgt) ** 2).double().sum())
    return se / (len(val_np) * (HORIZON_OBS // S) * N * N)


# ---------------- training (as swift_hohenberg/run_kno_sh2d.py) ----------------
history, best_val, best_it = [], float("inf"), 0
win = S * torch.arange(TIN + TOUT, device=dev)
g = torch.Generator(device=dev)
g.manual_seed(args.seed)
start_it, train_prev = 1, 0.0
if CK is not None:                                                            # resume a chained run
    model.load_state_dict(CK["model"])
    opt.load_state_dict(CK["opt"])
    sched.load_state_dict(CK["sched"])
    g.set_state(CK["gen"])
    start_it, best_val, best_it, history, train_prev = CK["it"] + 1, CK["best_val"], CK["best_it"], CK["history"], \
        CK["train_time"]
    print(f"resumed at update {start_it} (best val {best_val:.4e} at {best_it}, trained {TRAINED})", flush=True)


def save_ckpt(it, done):
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), gen=g.get_state(),
                    it=it, best_val=best_val, best_it=best_it, history=history, trained=done,
                    train_time=train_prev + time.time() - t0), CKP)


t0 = time.time()
model.train()
for it in range(start_it, (0 if TRAINED else args.steps) + 1):
    if over_budget():
        save_ckpt(it - 1, False)
        print(f"PAUSED at update {it - 1} (time budget), checkpoint saved", flush=True)
        raise SystemExit(0)
    b = torch.randint(U.shape[0], (args.batch,), device=dev, generator=g)
    t = torch.randint(NT_OBS - S * (TIN + TOUT - 1), (args.batch,), device=dev, generator=g)
    seq = to_float(U[b[:, None], t[:, None] + win]).permute(0, 2, 3, 1)       # (bs, N, N, 20), time last
    xx, yy = seq[..., :TIN], seq[..., TIN:]
    bs = xx.shape[0]
    l_recons, preds = 0.0, []
    for _ in range(TOUT):
        im, im_re = model(xx)
        l_recons = l_recons + mse(im_re.reshape(bs, -1), xx.reshape(bs, -1))
        preds.append(im[..., -1:])
        xx = torch.cat((xx[..., 1:], im[..., -1:]), dim=-1)
    pred = torch.cat(preds, dim=-1)
    l_pred = mse(pred.reshape(bs, -1), yy.reshape(bs, -1))
    loss = 5 * l_pred + 0.5 * l_recons
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    if it % args.log_every == 0 or it == 1:
        if not np.isfinite(loss.item()):
            print(f"step {it}: loss is not finite, stopping", flush=True)
            break
        print(f"step {it:6d}  loss {loss.item():.4e}  pred {l_pred.item():.4e}  ({time.time() - t0:.0f} s)", flush=True)
    if it % args.val_every == 0 or it == args.steps:
        model.eval()
        v = val_error(model)
        model.train()
        better = v < best_val
        if better:
            best_val, best_it = v, it
            torch.save(model.state_dict(), os.path.join(out, "model_best.pt"))
        history.append(dict(step=it, loss=loss.item(), pred=l_pred.item(), val=v))
        print(f"  val {v:.4e}{'  *best*' if better else ''}  (best {best_val:.4e} at {best_it})", flush=True)
train_time = train_prev + (0.0 if TRAINED else time.time() - t0)
if not TRAINED:
    torch.save(model.state_dict(), os.path.join(out, "model_final.pt"))
    json.dump(history, open(os.path.join(out, "history.json"), "w"), indent=1)
    print(f"training done: {train_time / 60:.1f} min, best val {best_val:.4e} at update {best_it}", flush=True)
    if args.time_budget > 0:
        train_prev, t0 = train_time, time.time()
        save_ckpt(args.steps, True)
        if over_budget(0.5):
            print("PAUSED after training (test in the next job)", flush=True)
            raise SystemExit(0)
U = None
torch.cuda.empty_cache()

# ---------------- test ----------------
final_sd = {k: v.clone() for k, v in model.state_dict().items()}
best_model = kno.KNO2d(kno.encoder_mlp(TIN, args.o), kno.decoder_mlp(TIN, args.o), args.o, modes_x=args.m,
                       modes_y=args.m, decompose=args.r).to(dev)
best_model.load_state_dict(torch.load(os.path.join(out, "model_best.pt"), map_location=dev))
model.load_state_dict(final_sd)
model.eval()
best_model.eval()
summary = dict(name=args.name, params=int(n_params), train_time_min=round(train_time / 60, 2), best_val=best_val,
               best_update=best_it)
with torch.no_grad():
    for lab, m in (("persistence", None), ("best", best_model), ("final", model)):
        fn = os.path.join(out, f"test_{lab}.json")
        if args.time_budget > 0 and os.path.exists(fn):                  # done in an earlier job
            r = json.load(open(fn))
        else:
            if over_budget(0.6):
                print(f"PAUSED before test [{lab}] (time budget)", flush=True)
                raise SystemExit(0)
            r = evaluate_obs(m, test_np)
            json.dump(r, open(fn, "w"), indent=1)
        summary[lab] = {k: dict(mse=[round(x, 6) for x in v["mse"]], mean_all=v["mean_all"],
                                mean_observed_leads=v["mean_observed_leads"],
                                mean_intermediate_leads=v["mean_intermediate_leads"])
                        for k, v in r["anylead"].items()}
        for k, v in r["anylead"].items():
            print(f"test [{lab}] {k}: mean MSE all {v['mean_all']:.4e} | observed leads "
                  f"{v['mean_observed_leads']:.4e} | intermediate {v['mean_intermediate_leads']:.4e} | "
                  + " ".join(f"{L_:g}:{x:.3e}" for L_, x in zip(v["lead_min"], v["mse"])), flush=True)
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
print("saved", out, flush=True)
