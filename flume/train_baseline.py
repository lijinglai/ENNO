"""Baselines (OSG-FNO, KNO, TI-DeepONet, NOMAD) on the wave-flume solitons, with the settings of the KdV example
(supplement, KdV table of architectures and training) and the protocol of flume/train_soliton.py (start frames, masking,
E_mw; ENNO: --taus 2,4 --rollout 20 --horizon 10 --K 100).

Data and embedding (soliton_data.py = train_soliton.py): 150 observed points (dx 2.34 mm), periodic box of N = 300
points (L = 70.3 cm) = observed window + cosine bridge. Every model works on the 300-point box. The box is built once
per start frame (embed); rollouts evolve the whole box, nothing is re-embedded. Time: the observation interval /
training step is TAU = 2 frames (0.04 s); KdV's Delta t -> 2 frames.
Main-wave protocol: A = robust amplitude of the run; INSIDE_t = main wave in view at frame t. Starts: crest x <= 25.9 cm
and INSIDE at the start; training starts need their 20-frame training window inside the record, val/test starts need
INSIDE for every frame t..t+10. ALL LOSS TERMS use the 150 observed points only AND only target frames with INSIDE
(masked mean, normalised by the number of unmasked frames). Model selection: E_mw (RMSE over |x - x_c| <= 2 lambda
around the true crest, / A) averaged over leads 2, 4, ..., 10 frames from the val starts.

Methods (KdV recipe -> here; sizes as on KdV, only grid-dependent sizes change):
  osgfno      OSG_FNO_1d of the KdV example (baselines/osg_fno_1d.py): 4 Fourier layers, width 22,
              24 modes, GELU, input (u, tau), output u + tau * FNO(u, tau); u normalised per grid point to [-1, 1]
              (min / max over the embedded frames of all pairs), tau in s normalised over [TAU, 10 TAU].
              Pairs: every training start s with jumps k TAU, k = 1..10 (scheme A). MSE in the normalised variable,
              masked by INSIDE of the target frame, + semigroup loss (weight 1; D uniform in [2 TAU, 10 TAU], D1 uniform
              in [TAU, D - TAU], one split per pair), masked by INSIDE of the frame nearest to s + D.
              Adam 1e-3, CosineAnnealingLR(T_max = 300 epochs) per epoch, batch 512, grad-norm clip 1, <= 300 epochs of
              1586 updates (KdV's updates per epoch), early stopping patience 15 on the validation error of the direct
              jumps (KdV logic) to leads 2..10 frames from the val starts, E_mw.
  kno         KNO1d of KoopmanLab (third_party/koopmanlab), MLP encoder/decoder, o = 40,
              32 modes, r = 8, 10-frame input. Windows: t0 = every training start (with 18 frames of history);
              input frames t0 - 18, ..., t0 (spacing TAU, each embedded), targets t0 + 2, ..., t0 + 20.
              koopman.train(): 10-step rollout, loss 5 MSE(pred) + 0.5 sum_steps MSE(reconstruction of the current
              input window); prediction masked by INSIDE of the target frames, reconstruction by INSIDE of the frames
              the input channels stand for. KoopmanLab Adam (lr 1e-3, weight decay 1e-4), StepLR x0.9 every 20 epochs,
              batch 20, <= 2000 epochs of 100 updates (KdV), early stopping patience 15 on the validation rollout
              (5 steps of TAU), E_mw.
  tideeponet  TI-DeepONet (as kdv/train_tideeponet.py): branch N -> 2 x 160 -> 128 (tanh, linear output),
              trunk x -> 2 x 128 -> 128 (tanh, also on the output), p = 128, u_t = branch(u) . trunk(x), Glorot-normal,
              zero biases; RK4 one-step loss over TAU (0.04 s); pairs (t, t + TAU), t in [s, s + 18] for a training start
              s, kept only if the target frame is INSIDE; Adam 1e-3 cosine to 0 over 2e5 updates, batch 2048 pairs (all
              pairs when fewer), no clipping; validation after every update (RK4 rollout of 5 steps of TAU, E_mw), best
              kept. Trunk input: box coordinate 10 x / L (KdV: raw x on [0, 10)).
  nomad       NOMAD (as kdv/train_nomad.py): branch N -> 5 x 93 (GELU) -> n = 64, decoder on
              [tile((t, x), n/2), beta] -> 5 x 93 (GELU) -> 1; Glorot-normal, zero biases; functions = training starts s
              (branch = embedded frame s), targets frames s, s + 2, ..., s + 20 (11 frames) at the observed points,
              coordinates (k / 11, j / N), masked by INSIDE of the target frame; MSE; Adam 1e-3 cosine to 0 over 2e5
              updates; batch 100 functions; validation every 100 updates (protocol A: direct queries to leads 2..10
              frames, E_mw), best kept.

Test (67 test starts, horizon 10 frames), observed points, summary.json["main_wave"] as train_soliton.py:
  E_mw, crest-position error (cm), crest-height error / A per lead and their means; step1 = leads 1..10 frames (1 frame
  = unseen half step), step2 = leads 2..10. Also the whole-window E = RMSE / A and relative L2 ("whole_window").
  osgfno      auto (primary): chained jumps of 1 / 2 frames (tau is an input; KdV: t_1/2 = one jump of dt/2).
              Variant 'direct': one jump of n frames.
  kno         fixed step 2 frames; odd leads = linear interpolation of the two neighbouring predicted frames (lead 0 =
              the start frame).
  tideeponet  RK4 steps of 1 / 2 frames (KdV: t_1/2 = one RK4 step of dt/2). Variant 'abam' (notebook's predictor-corrector).
  nomad       protocol A (primary): direct queries at elapsed n / 2 observation intervals (KdV: t_k and t_1/2 are
              direct queries). Variant 'autoregressive': chained queries of 1 / 2 frames.
Persistence is scored as well.

    python flume/train_baseline.py --method osgfno --seed 0 --name mw_osgfno_s0
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
from soliton_data import SolitonData  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--method", choices=["osgfno", "kno", "tideeponet", "nomad"], required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--name", required=True)
p.add_argument("--data", default=os.path.join(ROOT, "data", "flume", "Processed_mat.zip"))
p.add_argument("--out-root", default=os.path.join(ROOT, "results", "flume"))
p.add_argument("--smoke", action="store_true",
               help="short run: osgfno/kno 3 epochs of 100 updates; tideeponet/nomad 500 updates")
# update-based recipes (tideeponet, nomad)
p.add_argument("--updates", type=int, default=200_000, help="tideeponet / nomad: Adam updates (cosine length)")
p.add_argument("--val-every", type=int, default=100, help="nomad: validation interval (updates)")
# epoch-based recipes (osgfno, kno)
p.add_argument("--epochs", type=int, default=None, help="osgfno / kno: epoch cap (osgfno 300 = cosine length, kno 2000)")
p.add_argument("--max-epochs-run", type=int, default=0, help="osgfno / kno: stop after this many epochs (0 = off)")
p.add_argument("--epoch-updates", type=int, default=None,
               help="osgfno / kno: updates per epoch. Default = the KdV number (osgfno 1586 = 812,000 pairs / 512, "
                    "kno 100 = 2,000 windows / 20), drawn from reshuffled passes over our pairs / windows; "
                    "0 = one pass over our data per epoch")
p.add_argument("--patience", type=int, default=15)
# protocol (train_soliton.py --selection main)
p.add_argument("--entry-max", type=float, default=25.9)
p.add_argument("--lam", type=float, default=7.0)
p.add_argument("--horizon", type=int, default=10, help="val/test horizon (frames)")
p.add_argument("--rollout", type=int, default=20, help="training window (frames)")
# sizes (KdV defaults)
p.add_argument("--osg-width", type=int, default=22)
p.add_argument("--osg-modes", type=int, default=24)
p.add_argument("--osg-depth", type=int, default=4)
p.add_argument("--sg-lambda", type=float, default=1.0)
p.add_argument("--kno-o", type=int, default=40)
p.add_argument("--kno-m", type=int, default=32)
p.add_argument("--kno-r", type=int, default=8)
p.add_argument("--load", default=None, help="osgfno / kno: model_best.pt of a finished run; skip training (use a new "
                                            "--name, the run folder of --name is written)")
p.add_argument("--dump", action="store_true", help="save the test predictions (test_predictions.npz)")
args = p.parse_args()
if args.smoke:
    if args.method in ("osgfno", "kno"):
        args.max_epochs_run = args.max_epochs_run or 3
        args.epoch_updates = 100 if args.epoch_updates is None else args.epoch_updates
    else:
        args.updates = 500
if args.epochs is None:
    args.epochs = {"osgfno": 300, "kno": 2000}.get(args.method, 0)
if args.epoch_updates is None:
    args.epoch_updates = {"osgfno": 1586, "kno": 100}.get(args.method, 0)

out = os.path.join(args.out_root, args.name)
os.makedirs(out, exist_ok=True)
json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=1)

torch.backends.cuda.matmul.allow_tf32 = False          # full fp32 on A100 (TF32 is the default for cuDNN convs)
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- data ----------------
D = SolitonData(args.data, entry_max=args.entry_max, lam=args.lam)
NO, N, L = D.n_obs, D.N, D.L
TAU, FRAME_S, KMAX = 2, 0.02, 10            # observation interval (frames), frame length (s); jumps k TAU, k <= 10
HZ_TRAIN, HZ_EVAL = args.rollout, args.horizon
NHIST = 18 if args.method == "kno" else 0  # KNO: 10 input frames t-18, ..., t
ST = {"train": D.starts("train", HZ_TRAIN, NHIST), "val": D.starts("val", HZ_EVAL, NHIST),
      "test": D.starts("test", HZ_EVAL, NHIST)}
ST0 = {"train": D.starts("train", HZ_TRAIN), "val": D.starts("val", HZ_EVAL), "test": D.starts("test", HZ_EVAL)}
_pad = {k: D.padded(k) for k in ("train", "val", "test")}
ARR = {k: torch.from_numpy(v[0]).to(dev) for k, v in _pad.items()}       # (runs, T, NO) cm
INS = {k: torch.from_numpy(v[1]).to(dev) for k, v in _pad.items()}       # (runs, T) 0/1 main wave in view
AMP = {k: torch.tensor(v, device=dev) for k, v in D.amp.items()}
W_BR = torch.from_numpy(D.w_br).to(dev)
XO = torch.from_numpy(D.xo.astype(np.float32)).to(dev)
print(f"[{args.method}] seed {args.seed} on {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}); "
      f"grid {NO} observed / box {N} points, L {L:.2f} cm; starts (main-wave protocol): " +
      ", ".join(f"{k} {len(v)}" for k, v in ST.items()) + "; without history requirement: " +
      ", ".join(f"{k} {len(v)}" for k, v in ST0.items()) + " (ENNO T_in=1: train 282, val 27, test 67)", flush=True)
if ST != ST0:
    print("WARNING: the KNO history requirement removes start frames", flush=True)


def embed(u):
    """(..., NO) -> (..., N) periodic box (train_soliton.embed)."""
    a, b = u[..., -1:], u[..., :1]
    return torch.cat([u, a + (b - a) * W_BR], -1)


def idx(split):
    s = torch.tensor(ST[split], device=dev)
    return s[:, 0], s[:, 1]


def frames(split, i, t):
    return ARR[split][i, t]


def obs_se(pred, tgt):
    """squared error averaged over the observed points (pred may be a box)."""
    return torch.mean((pred[..., :NO] - tgt[..., :NO]) ** 2, -1)


def masked(se, mk):
    """mean of se over the unmasked entries (train_soliton.loss_fn: sum(se mk) / max(sum mk, 1))."""
    return torch.sum(se * mk) / torch.clamp(torch.sum(mk), min=1.0)


def wave_metrics(pred, tgt, A):
    """train_soliton.wave_metrics: pred (..., >= NO), tgt (..., NO), A (...) -> E_mw, crest-position error (cm),
    crest-height error / A."""
    pr = pred[..., :NO]
    xc = XO[torch.argmax(tgt, -1)]
    win = (torch.abs(XO - xc[..., None]) <= 2 * args.lam).float()
    mw = torch.sqrt(torch.sum(win * (pr - tgt) ** 2, -1) / win.sum(-1)) / A
    pos = torch.abs(XO[torch.argmax(pr, -1)] - xc)
    hgt = torch.abs(pr.amax(-1) - tgt.amax(-1)) / A
    return mw, pos, hgt


def count(m):
    return int(sum(q.numel() * (2 if q.is_complex() else 1) for q in m.parameters()))


class Stream:
    """batches of indices from concatenated random permutations of range(n) (one 'epoch' may cross passes)."""
    def __init__(self, n, gen):
        self.n, self.gen, self.buf = n, gen, torch.empty(0, dtype=torch.long, device=dev)

    def take(self, b):
        while len(self.buf) < b:
            self.buf = torch.cat([self.buf, torch.randperm(self.n, device=dev, generator=self.gen)])
        o, self.buf = self.buf[:b], self.buf[b:]
        return o


def epoch_batches(stream, n, batch, gen):
    if args.epoch_updates > 0:
        return [stream.take(batch) for _ in range(args.epoch_updates)]
    return list(torch.randperm(n, device=dev, generator=gen).split(batch))          # one pass, last batch partial


VL = list(range(TAU, HZ_EVAL + 1, TAU))                                     # validation leads 2, 4, ..., 10
_vi, _vt = idx("val")
VTGT = frames("val", _vi[:, None], _vt[:, None] + torch.tensor(VL, device=dev))
VA = AMP["val"][_vi][:, None]


def val_from(pred):
    return float(wave_metrics(pred, VTGT, VA)[0].mean())


torch.manual_seed(args.seed)
np.random.seed(args.seed)
gen = torch.Generator(device=dev).manual_seed(args.seed)
info, hist = {}, []
t0 = time.time()

# =====================================================================================================================
if args.method == "osgfno":
    sys.path.insert(0, os.path.join(ROOT, "baselines"))
    from osg_fno_1d import OSG_FNO_1d  # noqa: E402
    torch.manual_seed(args.seed)
    dt = TAU * FRAME_S                                            # 0.04 s
    tmin, tmax = dt, KMAX * dt
    ti, tt = idx("train")
    allf = embed(frames("train", ti[:, None], tt[:, None] + TAU * torch.arange(KMAX + 1, device=dev)))  # (S, 11, N)
    vmin, vmax = allf.amin(dim=(0, 1)), allf.amax(dim=(0, 1))     # per box point, over the frames of all pairs
    ur, um = vmax - vmin, 0.5 * (vmax + vmin)
    n_start = len(ti)
    n_pairs = n_start * KMAX
    mk_all = INS["train"][ti[:, None], tt[:, None] + TAU * torch.arange(1, KMAX + 1, device=dev)]
    model = OSG_FNO_1d(args.osg_modes, args.osg_width, args.osg_depth, tmin, tmax).to(dev)
    n_params = count(model)
    print(f"OSG-FNO params {n_params} (modes {args.osg_modes}, width {args.osg_width}, depth {args.osg_depth}); "
          f"{n_pairs} pairs ({n_start} starts x {KMAX} jumps, {int(mk_all.sum())} with the target INSIDE), batch 512, "
          f"{args.epoch_updates or -(-n_pairs // 512)} updates/epoch, <= {args.epochs} epochs; "
          f"u range [{float(vmin.min()):.3f}, {float(vmax.max()):.3f}] cm", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def fwd(u, tau):
        """u (b, N) cm, tau (b,) s -> normalised prediction (b, N) (as train_osgfno.fwd)."""
        un = 2 * (u - um) / ur
        tn = 2 * (tau - 0.5 * (tmax + tmin)) / (tmax - tmin)
        return model(torch.stack([un, tn[:, None].expand_as(un)], -1))[..., 0]

    def phys(pn):
        return pn * 0.5 * ur + um

    def jump(u, nfr):
        return phys(fwd(u, torch.full((len(u),), nfr * FRAME_S, device=dev)))

    def predict(split, leads, mode):
        """(B, len(leads), N) from the split's starts; 'auto1' / 'auto2' chained jumps, 'direct' one jump per lead."""
        i, t = idx(split)
        w = embed(frames(split, i, t))
        if mode.startswith("auto"):
            s = int(mode[-1])
            outp, cur = [], w
            for _ in range(max(leads) // s):
                cur = jump(cur, s)
                outp.append(cur)
            return torch.stack(outp, 1)[:, [n // s - 1 for n in leads]]
        big, cur = {0: w}, w                       # chained 20-frame jumps beyond the trained range (not used at h 10)
        for q in range(1, max(leads) // (KMAX * TAU) + 1):
            cur = jump(cur, KMAX * TAU)
            big[q] = cur
        res = []
        for n in leads:
            q, r = divmod(n, KMAX * TAU)
            res.append(jump(big[q], r) if r else big[q])
        return torch.stack(res, 1)

    def val_error():
        model.eval()
        with torch.no_grad():
            v = val_from(predict("val", VL, "direct"))             # KdV logic: direct jumps k TAU
        model.train()
        return v

    stream = Stream(n_pairs, gen)
    best_val, best_ep, bad, best, nupd = np.inf, -1, 0, None, 0
    ep = -1
    if args.load:
        best = torch.load(args.load, map_location=dev)["model_state"]
    for ep in range(0 if args.load else args.epochs):
        dsum = sgsum = 0.0
        bl = epoch_batches(stream, n_pairs, 512, gen)
        for b in bl:
            si, k = b // KMAX, b % KMAX + 1
            i, t = ti[si], tt[si]
            u0 = embed(frames("train", i, t))
            pred = fwd(u0, k.float() * dt)
            tgt = 2 * (frames("train", i, t + TAU * k) - um[:NO]) / ur[:NO]
            loss = masked(obs_se(pred, tgt), INS["train"][i, t + TAU * k])
            dsum += loss.detach()
            if args.sg_lambda > 0:          # semigroup: one jump of D vs jumps D1 then D - D1 (no labels)
                big = (2 + (KMAX - 2) * torch.rand(len(b), device=dev, generator=gen)) * dt
                d1 = dt + (big - 2 * dt) * torch.rand(len(b), device=dev, generator=gen)
                mk_sg = INS["train"][i, t + torch.round(big / FRAME_S).long()]
                sg = masked(obs_se(fwd(u0, big), fwd(phys(fwd(u0, d1)), big - d1)), mk_sg)
                sgsum += sg.detach()
                loss = loss + args.sg_lambda * sg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            nupd += 1
        sched.step()
        dsum, sgsum = float(dsum), float(sgsum)
        v = val_error()
        improved = v < best_val
        if improved:
            best_val, best_ep, bad = v, ep, 0
            best = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
        else:
            bad += 1
        hist.append(dict(epoch=ep, updates=nupd, data_loss=dsum / len(bl), sg_loss=sgsum / len(bl), val_mw=v,
                         lr=sched.get_last_lr()[0], time_s=round(time.time() - t0, 1)))
        print(f"epoch {ep:3d} ({nupd} updates) | data {dsum / len(bl):.3e} sg {sgsum / len(bl):.3e} | val E_mw {v:.4f} | "
              f"{'** best **' if improved else f'no improve ({bad})'} | {time.time() - t0:.0f} s", flush=True)
        if bad >= args.patience or (args.max_epochs_run and ep + 1 >= args.max_epochs_run):
            break
    model.load_state_dict(best)
    model.eval()
    torch.save({"model_state": best, "vmin": vmin.cpu(), "vmax": vmax.cpu(), "tmin": tmin, "tmax": tmax,
                "config": vars(args)}, os.path.join(out, "model_best.pt"))
    info = dict(best_val=best_val, best_epoch=best_ep, epochs_run=ep + 1, updates_run=nupd)
    INFER = {"primary": ("auto1", "auto2"), "direct": ("direct", "direct")}
    INFER_DOC = {"primary": "auto: chained jumps of the step size (tau input)", "direct": "one jump of n frames"}

# =====================================================================================================================
elif args.method == "kno":
    sys.path.insert(0, os.path.join(ROOT, "third_party"))
    import koopmanlab as kp  # noqa: E402  (its kno.py calls torch.manual_seed(0) at import: seed again below)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    T_IN = T_OUT = 10
    km = kp.model.koopman(backbone="KNO1d", autoencoder="MLP", device=dev, t_in=T_IN, o=args.kno_o, m=args.kno_m,
                          r=args.kno_r)
    km.compile()
    km.opt_init("Adam", lr=1e-3, step_size=20, gamma=0.9)       # KoopmanLab Adam, weight decay 1e-4, StepLR
    kernel, opt, sched = km.kernel, km.optimizer, km.scheduler
    n_params = count(kernel)
    HOFF = TAU * torch.arange(-(T_IN - 1), 1, device=dev)        # -18, ..., 0
    FUT = TAU * torch.arange(1, T_OUT + 1, device=dev)           # 2, ..., 20
    ti, tt = idx("train")
    n_win = len(ti)
    print(f"KNO params {n_params} (o {args.kno_o}, modes {args.kno_m}, r {args.kno_r}, t_in {T_IN}); {n_win} windows "
          f"(t0 - 18 .. t0 -> t0 + 2 .. t0 + 20; {int(INS['train'][ti[:, None], tt[:, None] + FUT].sum())} of "
          f"{n_win * T_OUT} targets INSIDE), batch 20, {args.epoch_updates or -(-n_win // 20)} updates/epoch, "
          f"<= {args.epochs} epochs", flush=True)

    def context(split, i, t):
        """(B,) run, start frame -> (B, N, 10) embedded input frames t-18..t (layout x, t as the KdV scripts)."""
        return embed(frames(split, i[:, None], t[:, None] + HOFF)).permute(0, 2, 1)

    def rollout(xx, n):
        preds = []
        for _ in range(n):
            im, _ = kernel(xx)
            pr = im[:, :, -1]
            preds.append(pr)
            xx = torch.cat([xx[:, :, 1:], pr.unsqueeze(-1)], -1)
        return torch.stack(preds, 1)                              # (B, n, N)

    def predict(split, leads, mode):
        """fixed 2-frame step; odd leads = mean of the two neighbouring frames, lead 0 = the start frame."""
        i, t = idx(split)
        P = rollout(context(split, i, t), max(leads) // TAU + 1)
        P = torch.cat([embed(frames(split, i, t))[:, None], P], 1)
        res = []
        for n in leads:
            q, r = divmod(n, TAU)
            res.append(P[:, q] if r == 0 else 0.5 * (P[:, q] + P[:, q + 1]))
        return torch.stack(res, 1)

    def val_error():
        kernel.eval()
        with torch.no_grad():
            v = val_from(predict("val", VL, "interp"))
        kernel.train()
        return v

    stream = Stream(n_win, gen)
    best_val, best_ep, bad, best, nupd = np.inf, -1, 0, None, 0
    ep = -1
    if args.load:
        best = torch.load(args.load, map_location=dev)["model_params"]
    for ep in range(0 if args.load else args.epochs):
        kernel.train()
        lp = lr_ = 0.0
        bl = epoch_batches(stream, n_win, 20, gen)
        for b in bl:                                              # koopman.train() with masked losses
            i, t = ti[b], tt[b]
            xx = context("train", i, t)
            mk_in = INS["train"][i[:, None], t[:, None] + HOFF]                    # (B, 10) frames of the channels
            yy = frames("train", i[:, None], t[:, None] + FUT)                     # (B, 10, NO)
            mk_out = INS["train"][i[:, None], t[:, None] + FUT]                    # (B, 10)
            l_recons = 0
            preds = []
            for j in range(T_OUT):
                im, im_re = kernel(xx)
                l_recons = l_recons + masked(torch.mean((im_re[:, :NO] - xx[:, :NO]) ** 2, 1), mk_in)
                preds.append(im[:, :, -1])
                xx = torch.cat([xx[..., 1:], im[..., -1:]], -1)
                mk_in = torch.cat([mk_in[:, 1:], mk_out[:, j:j + 1]], 1)          # the appended frame is t0 + 2(j+1)
            l_pred = masked(obs_se(torch.stack(preds, 1), yy), mk_out)
            loss = 5 * l_pred + 0.5 * l_recons
            opt.zero_grad()
            loss.backward()
            opt.step()
            lp += l_pred.detach(); lr_ += l_recons.detach() / T_OUT
            nupd += 1
        sched.step()
        lp, lr_ = float(lp), float(lr_)
        v = val_error()
        improved = v < best_val
        if improved:
            best_val, best_ep, bad = v, ep, 0
            best = {kk: vv.detach().clone() for kk, vv in kernel.state_dict().items()}
        else:
            bad += 1
        hist.append(dict(epoch=ep, updates=nupd, pred_mse=lp / len(bl), recons_mse=lr_ / len(bl), val_mw=v,
                         lr=sched.get_last_lr()[0], time_s=round(time.time() - t0, 1)))
        print(f"epoch {ep:4d} ({nupd} updates) | pred {lp / len(bl):.3e} recons {lr_ / len(bl):.3e} | val E_mw {v:.4f} | "
              f"{'** best **' if improved else f'no improve ({bad})'} | {time.time() - t0:.0f} s", flush=True)
        if bad >= args.patience or (args.max_epochs_run and ep + 1 >= args.max_epochs_run):
            break
    kernel.load_state_dict(best)
    kernel.eval()
    torch.save({"model_params": best, "config": vars(args)}, os.path.join(out, "model_best.pt"))
    info = dict(best_val=best_val, best_epoch=best_ep, epochs_run=ep + 1, updates_run=nupd)
    INFER = {"primary": ("interp", "interp")}
    INFER_DOC = {"primary": "rollout with the trained 2-frame step; odd leads = mean of the two neighbouring frames"}

# =====================================================================================================================
elif args.method == "tideeponet":
    dt = TAU * FRAME_S                                            # 0.04 s

    def mlp(sizes, last_act):
        layers = []
        for k in range(len(sizes) - 1):
            lin = nn.Linear(sizes[k], sizes[k + 1])
            nn.init.xavier_normal_(lin.weight); nn.init.zeros_(lin.bias)
            layers.append(lin)
            if k < len(sizes) - 2 or last_act:
                layers.append(nn.Tanh())
        return nn.Sequential(*layers)

    coords = (10.0 * torch.arange(N, dtype=torch.float32, device=dev) / N)[:, None]   # box x mapped to [0, 10)

    class TIDeepONet(nn.Module):
        def __init__(self):
            super().__init__()
            self.branch = mlp([N] + [160] * 2 + [128], last_act=False)
            self.trunk = mlp([1] + [128] * 2 + [128], last_act=True)

        def forward(self, u):                                     # (B, N) box -> u_t (B, N), cm / s
            return self.branch(u) @ self.trunk(coords).T

    model = TIDeepONet().to(dev)
    n_params = count(model)

    def rk4(u, tau):
        k1 = model(u); k2 = model(u + 0.5 * tau * k1); k3 = model(u + 0.5 * tau * k2); k4 = model(u + tau * k3)
        return u + tau / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def abam(u, f_curr, f_prev, tau):
        u_pred = u + tau * (1.5 * f_curr - 0.5 * f_prev)
        return u + tau * (5 / 12 * model(u_pred) + 8 / 12 * f_curr - 1 / 12 * f_prev)

    def predict(split, leads, mode):
        i, t = idx(split)
        s = int(mode[-1])
        u, f_prev, outp = embed(frames(split, i, t)), None, []
        for k in range(max(leads) // s):
            if mode.startswith("abam"):
                f_curr = model(u)
                f_prev = f_curr if k == 0 else f_prev
                u, f_prev = abam(u, f_curr, f_prev, s * FRAME_S), f_curr
            else:
                u = rk4(u, s * FRAME_S)
            outp.append(u)
        return torch.stack(outp, 1)[:, [n // s - 1 for n in leads]]

    # pairs (t, t + TAU), t in [s, s + 18] of a training start s, kept if the target frame is INSIDE
    prs = sorted({(i, s + j) for i, s in ST["train"] for j in range(HZ_TRAIN - TAU + 1)})
    n_all = len(prs)
    prs = [(i, t) for i, t in prs if D.inside["train"][i][t + TAU]]
    pa = torch.tensor(prs, device=dev)
    Uc, Un = embed(frames("train", pa[:, 0], pa[:, 1])), frames("train", pa[:, 0], pa[:, 1] + TAU)
    batch = min(2048, len(Uc))
    print(f"TI-DeepONet params {n_params} (branch {N} -> 2x160 -> 128, trunk 1 -> 2x128 -> 128, p 128); "
          f"{len(Uc)} train pairs with the target INSIDE (of {n_all}), {args.updates} updates x batch {batch}, "
          f"dt {dt} s; validation after every update (RK4 rollout, E_mw)", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.updates)
    best_val, best_step, best = np.inf, -1, None
    pe = max(1, args.updates // 20)
    for step in range(args.updates):
        model.train()
        b = torch.randperm(len(Uc), device=dev, generator=gen)[:batch]
        loss = torch.mean(obs_se(rk4(Uc[b], dt), Un[b]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            vl = val_from(predict("val", VL, "rk4_2"))
        if vl < best_val:
            best_val, best_step = vl, step
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if step % pe == 0 or step == args.updates - 1:
            hist.append(dict(step=step, loss=float(loss), val_mw=vl, best_val=best_val,
                             time_s=round(time.time() - t0, 1)))
            print(f"  step {step:6d} | train {float(loss):.4e} | val E_mw {vl:.4f} | lr {opt.param_groups[0]['lr']:.2e} | "
                  f"best {best_val:.4f} (step {best_step}) | {time.time() - t0:.0f} s", flush=True)
    model.load_state_dict(best)
    model.eval()
    torch.save({"model_state": best, "config": vars(args)}, os.path.join(out, "model_best.pt"))
    info = dict(best_val=best_val, best_update=best_step, updates_run=args.updates, n_train_pairs=len(Uc), batch=batch)
    INFER = {"primary": ("rk4_1", "rk4_2"), "abam": ("abam_1", "abam_2")}
    INFER_DOC = {"primary": "RK4 steps of the step size", "abam": "Adams-Bashforth/Moulton steps (notebook)"}

# =====================================================================================================================
else:   # nomad
    NT, NB, WID, LAY = HZ_TRAIN // TAU + 1, 64, 93, 5            # 11 frames per window, n = 64, 5 x 93

    def mlp(sizes):
        layers = []
        for k in range(len(sizes) - 1):
            lin = nn.Linear(sizes[k], sizes[k + 1])
            nn.init.xavier_normal_(lin.weight); nn.init.zeros_(lin.bias)
            layers.append(lin)
            if k < len(sizes) - 2:
                layers.append(nn.GELU())
        return nn.Sequential(*layers)

    class NOMAD(nn.Module):
        def __init__(self):
            super().__init__()
            self.branch = mlp([N] + [WID] * LAY + [NB])
            self.decoder = mlp([2 * NB] + [WID] * LAY + [1])

        def forward(self, u, y):                  # u (B, N) box, y (P, 2) -> (B, P)
            b = self.branch(u)
            B_, P_ = len(u), y.shape[-2]
            yt = y.repeat(*([1] * (y.dim() - 1)), NB // 2).expand(B_, P_, NB)
            return self.decoder(torch.cat([yt, b.unsqueeze(1).expand(B_, P_, NB)], -1)).squeeze(-1)

    model = NOMAD().to(dev)
    n_params = count(model)
    xn = torch.arange(N, dtype=torch.float32, device=dev) / N

    def grid(elapsed, npts):
        """(len(elapsed) * npts, 2) queries (elapsed / NT, j / N), j < npts; elapsed in observation intervals."""
        T_, X_ = torch.meshgrid(torch.as_tensor(elapsed, dtype=torch.float32, device=dev) / NT, xn[:npts], indexing="ij")
        return torch.stack([T_.reshape(-1), X_.reshape(-1)], -1)

    YB = {}

    def query(u, e):
        """full-box prediction (B, N) at elapsed e observation intervals."""
        if e not in YB:
            YB[e] = grid([e], N)
        return model(u, YB[e])

    def predict(split, leads, mode):
        i, t = idx(split)
        w = embed(frames(split, i, t))
        if mode.startswith("ar"):                 # chained one-step queries
            s = int(mode[-1])
            outp, cur = [], w
            for _ in range(max(leads) // s):
                cur = query(cur, s / TAU)
                outp.append(cur)
            return torch.stack(outp, 1)[:, [n // s - 1 for n in leads]]
        KW = (NT - 1) * TAU                        # 20 frames: the window length (chaining not used at horizon 10)
        big, cur = {0: w}, w
        for q in range(1, max(leads) // KW + 1):
            cur = query(cur, (NT - 1))
            big[q] = cur
        res = []
        for n in leads:
            q, r = divmod(n, KW)
            res.append(query(big[q], r / TAU) if r else big[q])
        return torch.stack(res, 1)

    ti, tt = idx("train")
    U0 = embed(frames("train", ti, tt))
    KT = TAU * torch.arange(NT, device=dev)
    TGT = frames("train", ti[:, None], tt[:, None] + KT)                        # (F, 11, NO)
    MK = INS["train"][ti[:, None], tt[:, None] + KT]                            # (F, 11)
    Y_TRAIN = grid(range(NT), NO)
    print(f"NOMAD params {n_params} (branch {N} -> {LAY}x{WID} -> {NB}, decoder {2 * NB} -> {LAY}x{WID} -> 1, GELU); "
          f"{len(U0)} train functions x {NT}x{NO} queries ({int(MK.sum())} of {MK.numel()} target frames INSIDE); "
          f"{args.updates} updates x batch 100", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.updates)
    best_val, best_step, best = np.inf, -1, None
    pe = max(1, args.updates // 20)
    for step in range(args.updates):
        model.train()
        b = torch.randperm(len(U0), device=dev, generator=gen)[:100]
        pr = model(U0[b], Y_TRAIN).reshape(len(b), NT, NO)
        loss = masked(obs_se(pr, TGT[b]), MK[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        if step % args.val_every == 0 or step == args.updates - 1:
            model.eval()
            with torch.no_grad():
                ve = val_from(predict("val", VL, "direct"))
            if ve < best_val:
                best_val, best_step = ve, step
                best = {k: v.detach().clone() for k, v in model.state_dict().items()}
            hist.append(dict(step=step, loss=float(loss), val_mw=ve, time_s=round(time.time() - t0, 1)))
        if step % pe == 0 or step == args.updates - 1:
            print(f"  step {step:6d} | train {float(loss):.4e} | last val E_mw {ve:.4f} | "
                  f"lr {opt.param_groups[0]['lr']:.2e} | best {best_val:.4f} (step {best_step}) | {time.time() - t0:.0f} s",
                  flush=True)
    model.load_state_dict(best)
    model.eval()
    torch.save({"model_state": best, "config": vars(args)}, os.path.join(out, "model_best.pt"))
    info = dict(best_val=best_val, best_update=best_step, updates_run=args.updates)
    INFER = {"primary": ("direct", "direct"), "autoregressive": ("ar1", "ar2")}
    INFER_DOC = {"primary": "protocol A: direct queries at elapsed n/2 observation intervals",
                 "autoregressive": "chained queries of the step"}

train_time = time.time() - t0
print(f"training done {train_time / 60:.1f} min; {info}", flush=True)
json.dump(hist, open(os.path.join(out, "history.json"), "w"), indent=1)

# ---------------- test ----------------
ci, ct = idx("test")
A_T = AMP["test"][ci][:, None]
LEADS = {1: list(range(1, HZ_EVAL + 1)), 2: list(range(TAU, HZ_EVAL + 1, TAU))}
se_ = lambda a: (a.std(0, ddof=1) / np.sqrt(len(a))).tolist()


def tgt_of(leads):
    return frames("test", ci[:, None], ct[:, None] + torch.tensor(leads, device=dev))


def main_block(pred, leads):
    """as train_soliton.py summary['main_wave'][...]"""
    mw, pos, hgt = (a.double().cpu().numpy() for a in wave_metrics(pred, tgt_of(leads), A_T))
    return dict(lead_s=[round(FRAME_S * n, 3) for n in leads], n=len(mw), E_mw=mw.mean(0).tolist(), E_mw_se=se_(mw),
                E_mw_mean=float(mw.mean()), crest_pos_cm=pos.mean(0).tolist(), crest_pos_mean=float(pos.mean()),
                crest_height=hgt.mean(0).tolist(), crest_height_mean=float(hgt.mean()),
                finite=bool(np.isfinite(mw).all()))


def whole_block(pred, leads):
    """whole observed window: E = RMSE / A (robust A), running mean E_cum, relative L2."""
    tgt = tgt_of(leads)
    E = (torch.sqrt(obs_se(pred, tgt)) / A_T).double().cpu().numpy()
    R = (torch.linalg.norm(pred[..., :NO] - tgt, dim=-1) / torch.linalg.norm(tgt, dim=-1)).double().cpu().numpy()
    return dict(lead_s=[round(FRAME_S * n, 3) for n in leads], n=len(E), E=E.mean(0).tolist(), E_se=se_(E),
                E_cum=(np.cumsum(E, 1) / np.arange(1, len(leads) + 1)).mean(0).tolist(), rel_l2=R.mean(0).tolist(),
                rel_l2_se=se_(R))


summary = dict(method=args.method, name=args.name, seed=args.seed, params=n_params, n_test_starts=len(ci),
               n_starts={k: len(v) for k, v in ST.items()}, train_time_s=round(train_time, 1), **info,
               val_metric="E_mw over leads 2..10 frames", config=vars(args), inference=INFER_DOC)
mainw, whole = {}, {}
U0T = frames("test", ci, ct)
with torch.no_grad():
    preds = {}
    for var, modes in INFER.items():
        lab = args.method if var == "primary" else f"{args.method}_{var}"
        for tau, mode in zip((1, 2), modes):
            preds[f"{lab}_step{tau}"] = predict("test", LEADS[tau], mode)
    for tau in (1, 2):
        preds[f"persistence_step{tau}"] = U0T[:, None].expand(-1, len(LEADS[tau]), -1)
    for key, pr in preds.items():
        tau = int(key[-1])
        mainw[key] = mb = main_block(pr, LEADS[tau])
        whole[key] = whole_block(pr, LEADS[tau])
        print(f"MAIN-WAVE test step {tau} [{key[:-6]:22s}] n={mb['n']} E_mw by lead: " +
              " ".join(f"{s:.2f}s:{v:.4f}" for s, v in zip(mb["lead_s"], mb["E_mw"])) +
              f" | mean E_mw {mb['E_mw_mean']:.4f}, crest pos {mb['crest_pos_mean']:.2f} cm, "
              f"crest height {mb['crest_height_mean']:.4f}", flush=True)
summary["main_wave"] = mainw
summary["whole_window"] = whole
if args.dump:
    np.savez(os.path.join(out, "test_predictions.npz"), starts=np.array(ST["test"]),
             **{k: v[..., :NO].cpu().numpy() for k, v in preds.items() if not k.startswith("persistence")})
    print("saved test_predictions.npz", flush=True)
pm = mainw["persistence_step1"]
print(f"persistence check: step-1 mean E_mw {pm['E_mw_mean']:.4f} (ENNO 0.3949), crest pos {pm['crest_pos_mean']:.2f} cm "
      f"(ENNO 7.39), n {pm['n']} (ENNO 67)", flush=True)
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
print("saved", os.path.join(out, "summary.json"), flush=True)
