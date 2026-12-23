"""ENNO on the wave-flume solitons (NTNU shallow-water flume, doi:10.18710/MRTNPI, CC0).

Data: Processed_mat.zip, surface elevation eta(x, t) at 1200 points over 35.1 cm, 50 frames per second, 18 training and
7 test runs (split of the data set). Training runs 16-18 are used for validation.
Preprocessing: block average over 8 points -> 150 observed points (dx = 2.34 mm), eta in cm. The window is not
periodic: each input frame is embedded in a box of 300 points (70.3 cm), the other half filled by a cosine bridge
between the values at the right and left edges. Losses and errors use the observed half only.

Start frames: the main wave has entered the window (crest x <= --entry-max) and is in view (height at least half of the
run's amplitude A, crest inside the window); for validation and test it stays in view for the whole --horizon. In
training, target frames without the main wave are masked.
Error measure E_mw: root-mean-square error over |x - x_c| <= 2 lambda (lambda = 7 cm, x_c = true crest) divided by A,
averaged over the leads; also the errors of the crest position and height.

Model: identity encoder/decoder (or --latent M with --tin input frames), f = 3 x 32 SiLU with zero-initialised output
layer, features v, v_x, v_xx. Adam, peak learning rate 1e-3 (symbol 1e-2), 1000 warm-up updates, cosine decay, 20,000
updates of 64 start frames, gradient clipping at 1, the model with the lowest validation E_mw is kept. The test uses
steps of one frame (0.02 s, never used in training) and of two frames (0.04 s, the observation interval).

The commands of all reported runs are in flume/run_flume.sh; the main model is
    python flume/train_soliton.py --name mw_d4_s0 --seed 0 --rollout 20 --horizon 10 --K 100 --d 4 --M 2 --taus 2,4
"""
import argparse
import json
import os
import sys
import time
import zipfile
from io import BytesIO

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.io import loadmat
from scipy.ndimage import median_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from enno.model import ENNO, spectral_features, zero_last_layer  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(ROOT, "data", "flume", "Processed_mat.zip"))
p.add_argument("--coarsen", type=int, default=8)
p.add_argument("--k-scale", type=float, default=0.8,
               help="symbol scaling (x in cm, t in frames): KdV estimates c1 ~ -1.1 cm/frame, c3 ~ -1.9 cm^3/frame "
                    "give scaled coefficients of order 1 with t_scale = 1, k_scale = 0.8")
p.add_argument("--crest-max", type=float, default=28.0, help="valid start: main crest at x <= this (cm)")
p.add_argument("--crest-min-height", type=float, default=0.5, help="valid start: crest height >= this (cm)")
p.add_argument("--taus", default="1,2")
p.add_argument("--rollout", type=int, default=10)
p.add_argument("--d", type=int, default=3)
p.add_argument("--M", type=int, default=1, help="leading constrained even order 2M (2M <= d); KdV setting: M = 1")
p.add_argument("--rho", type=int, default=2)
p.add_argument("--tin", type=int, default=1, help="input frames (history) for the encoder; 1 = no encoder")
p.add_argument("--hist-stride", type=int, default=2, help="frame spacing of the history (2 = observation interval)")
p.add_argument("--latent", type=int, default=0, help="latent fields M of the encoder; 0 = no encoder")
p.add_argument("--enc-width", type=int, default=32)
p.add_argument("--enc-depth", type=int, default=1)
p.add_argument("--K", type=int, default=None, help="mode cutoff on the box (default: Nyquist, N // 2)")
p.add_argument("--width", type=int, default=32)
p.add_argument("--depth", type=int, default=3)
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--lr-lin", type=float, default=1e-2)
p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--val-every", type=int, default=1000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out-root", default=os.path.join(ROOT, "results", "flume"))
p.add_argument("--name", required=True)
p.add_argument("--selection", choices=["main", "old"], default="main",
               help="main: main-wave protocol (entry criterion, time-masked training loss, val/test starts whose main "
                    "wave stays in view for --horizon, moving-window metric); old: crest <= --crest-max only")
p.add_argument("--entry-max", type=float, default=25.9,
               help="main protocol: start crest x <= this (cm); 25.9 = right-edge height <= 25%% A for lambda = 7.0 cm")
p.add_argument("--lam", type=float, default=7.0, help="measured soliton width (sech^2), for the moving window")
p.add_argument("--val-metric", choices=["amp", "rel", "mw"], default="mw",
               help="mw: E_mw (default); amp: RMSE/amplitude, mean over the rollout with the smallest training step; "
                    "rel: relative L2 after --rollout frames with 1-frame steps")
p.add_argument("--plot", action="store_true", help="with --load: plot predictions for the test runs")
p.add_argument("--dump", action="store_true", help="with --load: save the test predictions to test_predictions.npz")
p.add_argument("--horizon", type=int, default=15, help="test rollout length in frames (start frames need it)")
p.add_argument("--load", default=None, help="model_best.eqx: skip training, only evaluate (writes summary_eval.json)")
args = p.parse_args()
out = os.path.join(args.out_root, args.name)
os.makedirs(out, exist_ok=True)
if not args.load:
    json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=1)
jax.config.update("jax_enable_x64", False)

# ---------------- data ----------------
zf = zipfile.ZipFile(args.data)
x = loadmat(BytesIO(zf.read("Processed_mat/x_coordinates.mat")))["x_coordinates"].ravel() * 100.0     # cm
c = args.coarsen
n_obs = len(x) // c
dx = (x[1] - x[0]) * c
L_obs = n_obs * dx
N = 2 * n_obs
L = N * dx


def load(name):
    eta = loadmat(BytesIO(zf.read(f"Processed_mat/{name}.mat")))["y_coordinates"] * 100.0                 # cm
    return eta[:, :n_obs * c].reshape(eta.shape[0], n_obs, c).mean(-1).astype(np.float32)                # (nt, n_obs)


runs = {"train": [load(f"train_{i}") for i in range(1, 16)], "val": [load(f"train_{i}") for i in range(16, 19)],
        "test": [load(f"test_{i}") for i in range(1, 8)]}
xo = (np.arange(n_obs) + 0.5) * dx


def robust_amp(eta):
    """Main-wave amplitude, robust to the isolated spikes in some records: max of the 5-frame running median of the
    per-frame window maximum."""
    return float(median_filter(eta.max(axis=1), size=5, mode="nearest").max())


AMP = {k: [robust_amp(e) for e in v] for k, v in runs.items()}
# main wave in view at frame t: its crest inside the window (not in the first cell) and height >= 0.5 A
INSIDE = {k: [(e.max(axis=1) >= 0.5 * A) & (np.argmax(e, axis=1) > 0) for e, A in zip(v, AMP[k])]
          for k, v in runs.items()}


def valid_starts(eta, horizon, split=None, i=None):
    hist_ok = np.arange(eta.shape[0]) >= args.hist_stride * (args.tin - 1)
    crest = xo[np.argmax(eta, axis=1)]
    if args.selection == "old":
        h = eta.max(axis=1)
        ok = (crest <= args.crest_max) & (h >= args.crest_min_height) & hist_ok
        return [t for t in range(eta.shape[0] - horizon) if ok[t]]
    # main-wave protocol: entered (crest <= entry_max, right-edge height <= ~25% A) and, for val/test, the main wave
    # stays in view for the whole horizon; training starts only need it in view at the start (time-masked loss)
    ins = INSIDE[split][i]
    ok = (crest <= args.entry_max) & ins & hist_ok
    need = horizon if split != "train" else 0
    return [t for t in range(eta.shape[0] - horizon) if ok[t] and ins[t:t + need + 1].all()]


R = args.rollout
starts = {k: [(i, t) for i, e in enumerate(v) for t in valid_starts(e, R if k == "train" else args.horizon, k, i)]
          for k, v in runs.items()}
print(f"grid: {n_obs} observed points, dx={dx * 10:.2f} mm, box {N} points / {L:.1f} cm; "
      f"valid start frames: " + ", ".join(f"{k} {len(v)} (runs {len(runs[k])})" for k, v in starts.items()), flush=True)

w_br = 0.5 - 0.5 * np.cos(np.pi * (np.arange(1, n_obs + 1) / (n_obs + 1)))      # 0 -> 1 across the bridge
W_BR = jnp.asarray(w_br, jnp.float32)


def embed(u):
    """(..., n_obs) observed frame -> (..., N) periodic box: observed half + cosine bridge (right edge -> left)."""
    a, b = u[..., -1:], u[..., :1]
    return jnp.concatenate([u, a + (b - a) * W_BR], axis=-1)


# normalisation from training frames (as in the other examples: feature std and std of the time derivative)
allf = np.concatenate(runs["train"])
K = N // 2 if args.K is None else args.K
feat = spectral_features(np.asarray(embed(jnp.asarray(allf))), L, args.rho, K=K)
feat_scale = feat.std(axis=(0, 2))
du = np.concatenate([np.diff(e, axis=0) for e in runs["train"]])
out_scale = float(du.std())
print("feature scales", np.round(feat_scale, 4), "output scale", f"{out_scale:.4e}", flush=True)

# ---------------- model ----------------
key = jax.random.PRNGKey(args.seed)
model = ENNO(L=L, N=N, d=args.d, M=args.M, rho=args.rho, K=K, width=args.width, depth=args.depth, activation="silu",
             feat_scale=feat_scale, out_scale=out_scale, zero_out=True, t_scale=1.0, k_scale=args.k_scale,
             key=key)


class Latent(eqx.Module):
    """Latent extension with independent latent fields: w0 = E[u_{t-(T_in-1)s}, ..., u_t] (pointwise MLP R^T_in -> R^M),
    every latent field advanced by the same ENNO step, u = R[w] (pointwise MLP R^M -> R). Both maps are residual
    with a zero-initialised output layer, so the model starts as the identity encoder/decoder on the last frame."""
    core: ENNO
    enc: eqx.nn.MLP
    dec: eqx.nn.MLP

    def encode(self, hist):                                    # (T_in, N) -> (M, N)
        z = jax.vmap(self.enc, in_axes=1, out_axes=1)(hist)
        return z.at[0].add(hist[-1])

    def decode(self, w):                                       # (M, N) -> (N,)
        return w[0] + jax.vmap(self.dec, in_axes=1)(w)

    def step(self, w, tau):
        return jax.vmap(lambda f: self.core(f[None], tau)[0])(w)


if args.latent > 0:
    k1, k2 = jax.random.split(jax.random.PRNGKey(args.seed + 1000))
    mk = lambda i, o, k: zero_last_layer(eqx.nn.MLP(i, o, args.enc_width, args.enc_depth,
                                                    activation=jax.nn.silu, key=k))
    model = Latent(model, mk(args.tin, args.latent, k1), mk(args.latent, "scalar", k2))


def core_of(m):
    return m.core if isinstance(m, Latent) else m


def zero_f(m):                                     # the purely linear part (f = 0)
    return eqx.tree_at(lambda q: core_of(q).out_scale, m, jnp.zeros(()))


def inp(e, t):
    """Model input at start frame t of record e: the frame (no encoder) or the T_in-frame history."""
    if args.latent == 0:
        return e[t]
    return e[t - args.hist_stride * (args.tin - 1):t + 1:args.hist_stride]


n_params = sum(a.size for a in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
print(f"T_in={args.tin} (stride {args.hist_stride}), latent fields={args.latent}")
print(f"ENNO params {n_params} (d={args.d}, M={args.M}, rho={args.rho}, K={K}, MLP {args.width}x{args.depth})", flush=True)
taus = [int(s) for s in args.taus.split(",")]


def sched(peak):
    return optax.warmup_cosine_decay_schedule(0.0, peak, args.warmup, args.steps)


params = eqx.filter(model, eqx.is_array)
labels = jax.tree_util.tree_map(lambda _: "net", params)
labels = eqx.tree_at(lambda m: (core_of(m).c_free, core_of(m).theta), labels, ("lin", "lin"))
opt = optax.chain(optax.clip_by_global_norm(1.0),
                  optax.multi_transform({"net": optax.adam(sched(args.lr)), "lin": optax.adam(sched(args.lr_lin))},
                                        lambda _: labels))
opt_state = opt.init(params)


def rollout(m, u0, tau, n):
    """u0 (B, n_obs) [or history (B, T_in, n_obs) with an encoder] -> (n, B, n_obs) observed-window predictions."""
    if isinstance(m, Latent):
        def lbody(w, _):
            w = jax.vmap(lambda q: m.step(q, float(tau)))(w)
            return w, jax.vmap(m.decode)(w)[:, :n_obs]
        return jax.lax.scan(lbody, jax.vmap(m.encode)(embed(u0)), None, length=n)[1]

    def body(u, _):
        u = jax.vmap(lambda v: m(v[None], float(tau))[0])(u)
        return u, u[:, :n_obs]
    return jax.lax.scan(body, embed(u0), None, length=n)[1]


def loss_fn(m, u0, targets, masks):
    """MSE on the observed points; with the main-wave protocol only the steps whose target frame still has the main
    wave in view count (masks: per path (n, B) of 0/1)."""
    tot = 0.0
    for s, tg, mk in zip(taus, targets, masks):
        se = jnp.mean((rollout(m, u0, s, R // s) - tg) ** 2, axis=-1)                 # (n, B)
        tot = tot + jnp.sum(se * mk) / jnp.maximum(jnp.sum(mk), 1.0)
    return tot


nt_max = max(e.shape[0] for e in runs["train"])
TRAIN = np.zeros((len(runs["train"]), nt_max, n_obs), np.float32)
TRMASK = np.zeros((len(runs["train"]), nt_max), np.float32)
for i, e in enumerate(runs["train"]):
    TRAIN[i, :e.shape[0]] = e
    TRMASK[i, :e.shape[0]] = INSIDE["train"][i] if args.selection == "main" else 1.0
tr_idx = np.array(starts["train"])


def batch(rng):
    sel = tr_idx[rng.integers(0, len(tr_idx), args.batch)]
    i, t = sel[:, 0], sel[:, 1]
    if args.latent == 0:
        u0 = jnp.asarray(TRAIN[i, t])
    else:
        off = args.hist_stride * np.arange(-(args.tin - 1), 1)
        u0 = jnp.asarray(TRAIN[i[:, None], t[:, None] + off[None]])          # (B, T_in, n_obs)
    tg = [jnp.asarray(np.moveaxis(TRAIN[i[:, None], t[:, None] + s * np.arange(1, R // s + 1)[None]], 1, 0))
          for s in taus]
    mk = [jnp.asarray(np.moveaxis(TRMASK[i[:, None], t[:, None] + s * np.arange(1, R // s + 1)[None]], 1, 0))
          for s in taus]
    return u0, tg, mk


@eqx.filter_jit
def update(m, st, u0, tg, mk):
    loss, g = eqx.filter_value_and_grad(loss_fn)(m, u0, tg, mk)
    upd, st = opt.update(g, st, eqx.filter(m, eqx.is_array))
    return eqx.apply_updates(m, upd), st, loss


@eqx.filter_jit
def roll_eval(m, u0, tau, n):
    return rollout(m, u0, tau, n)


def errors(m, split, tau, n, linear=False):
    """Relative L2 on the observed window at leads tau, 2 tau, ..., n tau (frames); mean over start frames."""
    if linear:
        m = zero_f(m)
    res = []
    for i, t in starts[split]:
        e = runs[split][i]
        if t + n * tau >= e.shape[0]:
            continue
        if m is None:
            pred = np.repeat(e[t][None], n, 0)
        else:
            pred = np.asarray(roll_eval(m, jnp.asarray(inp(e, t)[None]), tau, n))[:, 0]
        tgt = e[t + tau * np.arange(1, n + 1)]
        res.append(np.linalg.norm(pred - tgt, axis=1) / np.linalg.norm(tgt, axis=1))
    return np.array(res)


def amp_errors(m, split, tau, n):
    """RMSE on the observed window divided by the run's amplitude (Heinrich et al. Eq. 25) at leads tau..n tau."""
    res = []
    for i, t in starts[split]:
        e = runs[split][i]
        if t + n * tau >= e.shape[0]:
            continue
        pred = np.repeat(e[t][None], n, 0) if m is None else \
            np.asarray(roll_eval(m, jnp.asarray(inp(e, t)[None]), tau, n))[:, 0]
        tgt = e[t + tau * np.arange(1, n + 1)]
        res.append(np.sqrt(np.mean((pred - tgt) ** 2, axis=1)) / AMP[split][i])
    return np.array(res)


def wave_metrics(pred, tgt, A):
    """Main-wave metrics per frame: RMSE in a window |x - x_c| <= 2 lambda around the TRUE crest (clipped to the
    observed window) divided by A; crest-position error (cm); crest-height error / A."""
    ic = np.argmax(tgt, axis=1)
    xc = xo[ic]
    win = np.abs(xo[None] - xc[:, None]) <= 2 * args.lam
    mw = np.sqrt(np.sum(win * (pred - tgt) ** 2, axis=1) / win.sum(axis=1)) / A
    pos = np.abs(xo[np.argmax(pred, axis=1)] - xc)
    amp = np.abs(pred.max(axis=1) - tgt.max(axis=1)) / A
    return mw, pos, amp


def main_errors(m, split, tau, n):
    """(starts, n) arrays of the moving-window error, crest-position error and crest-height error."""
    out = [[], [], []]
    for i, t in starts[split]:
        e = runs[split][i]
        if t + n * tau >= e.shape[0]:
            continue
        pred = np.repeat(e[t][None], n, 0) if m is None else \
            np.asarray(roll_eval(m, jnp.asarray(inp(e, t)[None]), tau, n))[:, 0]
        for o, v in zip(out, wave_metrics(pred, e[t + tau * np.arange(1, n + 1)], AMP[split][i])):
            o.append(v)
    return [np.array(o) for o in out]


def val_error(m):
    if args.val_metric == "rel":          # earlier runs: relative L2 after R frames with 1-frame steps
        return float(np.mean(errors(m, "val", 1, R)[:, -1]))
    s = taus[0]
    if args.val_metric == "mw":           # main-wave moving-window error over the validation horizon
        return float(np.mean(main_errors(m, "val", s, args.horizon // s)[0]))
    return float(np.mean(amp_errors(m, "val", s, R // s)))   # amplitude-normalised RMSE over the training rollout


rng = np.random.default_rng(args.seed)
best, best_it, hist, t0 = np.inf, 0, [], time.time()
best_model = model
if args.load:                                   # evaluation only: no training, nothing in the run folder overwritten
    best_model = eqx.tree_deserialise_leaves(args.load, model)
    args.steps = 0
for it in range(1, args.steps + 1):
    u0, tg, mk = batch(rng)
    model, opt_state, loss = update(model, opt_state, u0, tg, mk)
    if it % 500 == 0 or it == 1:
        cf = np.asarray(core_of(model).coefficients())
        print(f"step {it:6d} loss {float(loss):.3e}  c={np.round(cf, 4)}  ({time.time() - t0:.0f} s)", flush=True)
    if it % args.val_every == 0:
        v = val_error(model)
        if v < best:
            best, best_it, best_model = v, it, model
        hist.append(dict(step=it, loss=float(loss), val=v, val_metric=args.val_metric))
        print(f"  val ({args.val_metric}) {v:.4f}{'  *best*' if best_it == it else ''}", flush=True)
if not args.load:
    json.dump(hist, open(os.path.join(out, "history.json"), "w"), indent=1)
    eqx.tree_serialise_leaves(os.path.join(out, "model_best.eqx"), best_model)
print(f"training done {(time.time() - t0) / 60:.1f} min, best val {best:.4f} at {best_it}", flush=True)
print(f"coefficients c0..c{args.d} (frames, cm):", np.round(np.asarray(core_of(best_model).coefficients()), 5), flush=True)

# ---------------- test ----------------
summary = dict(params=int(n_params), best_val=best, best_update=best_it, n_test_starts=len(starts["test"]))
for tau, n in ((1, args.horizon), (2, args.horizon // 2), (3, args.horizon // 3)):
    row = {}
    for lab, m, lin in (("enno", best_model, False), ("linear_part", best_model, True), ("persistence", None, False)):
        e = errors(m, "test", tau, n, lin)
        row[lab] = dict(lead_s=[round(0.02 * tau * (j + 1), 3) for j in range(n)], mean=e.mean(0).tolist(),
                        se=(e.std(0, ddof=1) / np.sqrt(len(e))).tolist(), n=len(e))
        print(f"test step {tau} frame(s) [{lab:11s}] rel L2 by lead: " +
              " ".join(f"{L_:.2f}s:{v:.4f}" for L_, v in zip(row[lab]["lead_s"], row[lab]["mean"])), flush=True)
    summary[f"step{tau}"] = row

# direct prediction: one single step of size n frames to lead n (n = 1..15), no rollout
NMAX = args.horizon
direct = {}
for lab, lin in (("enno", False), ("linear_part", True)):
    m = zero_f(best_model) if lin else best_model
    errs = np.full((len(starts["test"]), NMAX), np.nan)
    for k, (i, t) in enumerate(starts["test"]):
        e = runs["test"][i]
        for n in range(1, NMAX + 1):
            if t + n >= e.shape[0]:
                break
            pred = np.asarray(roll_eval(m, jnp.asarray(inp(e, t)[None]), n, 1))[0, 0]
            errs[k, n - 1] = np.linalg.norm(pred - e[t + n]) / np.linalg.norm(e[t + n])
    direct[lab] = dict(lead_s=[round(0.02 * n, 3) for n in range(1, NMAX + 1)], mean=np.nanmean(errs, 0).tolist())
    print(f"test direct (one step of n frames) [{lab:11s}] rel L2 by lead: " +
          " ".join(f"{0.02 * n:.2f}s:{v:.4f}" for n, v in zip(range(1, NMAX + 1), direct[lab]["mean"])), flush=True)
summary["direct"] = direct

# the metric of Heinrich et al. (arXiv 2511.05486, Eqs. 25-26): E(t) = ||eta - eta_model||_2 / (A sqrt(l)), i.e. the RMSE
# over the observed points divided by the soliton amplitude A (here: max of the run's record), and its running
# time average E_cum(t) = (1/t) int_0^t E. Step-1 rollout from every valid start frame of the test runs.
amp = {}
for lab, m in (("enno", best_model), ("persistence", None)):
    errs = []
    for i, t in starts["test"]:
        e = runs["test"][i]
        A = AMP["test"][i]
        pred = np.repeat(e[t][None], NMAX, 0) if m is None else \
            np.asarray(roll_eval(m, jnp.asarray(inp(e, t)[None]), 1, NMAX))[:, 0]
        tgt = e[t + 1:t + 1 + NMAX]
        errs.append(np.sqrt(np.mean((pred - tgt) ** 2, axis=1)) / A)
    errs = np.array(errs)
    cum = np.cumsum(errs, axis=1) / np.arange(1, NMAX + 1)
    amp[lab] = dict(lead_s=[round(0.02 * n, 3) for n in range(1, NMAX + 1)], E=errs.mean(0).tolist(),
                    E_cum=cum.mean(0).tolist(), E_max_over_leads=float(errs.mean(0).max()))
    print(f"test amplitude-normalised RMSE [{lab:11s}] E by lead: " +
          " ".join(f"{0.02 * n:.2f}s:{v:.4f}" for n, v in zip(range(1, NMAX + 1), amp[lab]["E"])), flush=True)
    print(f"   E_cum by lead: " + " ".join(f"{0.02 * n:.2f}s:{v:.4f}" for n, v in zip(range(1, NMAX + 1), amp[lab]["E_cum"])),
          flush=True)
summary["amplitude_normalised"] = amp
# main-wave protocol metrics (primary): every test start keeps its main wave in view for the whole horizon
mainw = {}
for tau in (1, 2):
    n = args.horizon // tau
    for lab, m in (("enno", best_model), ("persistence", None)):
        mw, pos, ampe = main_errors(m, "test", tau, n)
        mainw[f"{lab}_step{tau}"] = dict(lead_s=[round(0.02 * tau * (j + 1), 3) for j in range(n)], n=len(mw),
                                         E_mw=mw.mean(0).tolist(), E_mw_se=(mw.std(0, ddof=1) / np.sqrt(len(mw))).tolist(),
                                         E_mw_mean=float(mw.mean()), crest_pos_cm=pos.mean(0).tolist(),
                                         crest_pos_mean=float(pos.mean()), crest_height=ampe.mean(0).tolist(),
                                         crest_height_mean=float(ampe.mean()))
        print(f"MAIN-WAVE test step {tau} [{lab:11s}] n={len(mw)} E_mw by lead: " +
              " ".join(f"{0.02 * tau * (j + 1):.2f}s:{v:.4f}" for j, v in enumerate(mw.mean(0))) +
              f" | mean E_mw {mw.mean():.4f}, crest pos {pos.mean():.2f} cm, crest height {ampe.mean():.4f}", flush=True)
summary["main_wave"] = mainw
for tau in (2, 4):                         # the trained step sizes, same metric
    n = NMAX // tau
    e2 = amp_errors(best_model, "test", tau, n)
    summary[f"amplitude_normalised_step{tau}"] = dict(lead_s=[round(0.02 * tau * (j + 1), 3) for j in range(n)],
                                                       E=e2.mean(0).tolist(), n=len(e2))
    print(f"test amplitude-normalised RMSE, step {tau} frames [enno]: " +
          " ".join(f"{0.02 * tau * (j + 1):.2f}s:{v:.4f}" for j, v in enumerate(e2.mean(0))), flush=True)

if args.dump:   # predictions of every main-wave test start (1- and 2-frame steps) for the paper figure
    D = dict(x=xo, lam=args.lam)
    for k, (i, t) in enumerate(starts["test"]):
        e = runs["test"][i]
        n = args.horizon
        D[f"s{k}_meta"] = np.array([i, t, AMP["test"][i]])
        D[f"s{k}_truth"] = e[t:t + n + 1]
        D[f"s{k}_p1"] = np.asarray(roll_eval(best_model, jnp.asarray(inp(e, t)[None]), 1, n))[:, 0]
        D[f"s{k}_p2"] = np.asarray(roll_eval(best_model, jnp.asarray(inp(e, t)[None]), 2, n // 2))[:, 0]
    np.savez(os.path.join(out, "test_predictions.npz"), **D)
    print("saved test_predictions.npz", flush=True)

if args.plot:   # prediction vs data from the first valid start frame of every test run
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first = {}
    for i, t in starts["test"]:
        first.setdefault(i, t)
    leads = [0, 5, 10, 15, 20, 25]
    fig, axes = plt.subplots(len(first), len(leads), figsize=(2.6 * len(leads), 1.7 * len(first)), sharex=True)
    for r, (i, t) in enumerate(sorted(first.items())):
        e = runs["test"][i]
        n = min(max(leads), e.shape[0] - 1 - t)
        pred = np.asarray(roll_eval(best_model, jnp.asarray(inp(e, t)[None]), 1, n))[:, 0]
        for c_, L_ in enumerate(leads):
            ax = axes[r, c_]
            if L_ > n:
                ax.axis("off")
                continue
            ax.plot(xo, e[t + L_] * 10, "k", lw=1.2, label="data")
            ax.plot(xo, (e[t] if L_ == 0 else pred[L_ - 1]) * 10, "r--", lw=1.2, label="ENNO")
            ax.set_ylim(-1, 20)
            if r == 0:
                ax.set_title(f"t0 + {0.02 * L_:.2f} s", fontsize=9)
            if c_ == 0:
                ax.set_ylabel(f"test_{i + 1}\nmm", fontsize=8)
            if r == len(first) - 1:
                ax.set_xlabel("x (cm)", fontsize=8)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"ENNO d={args.d} (no encoder, IVP): rollout with 0.02 s steps from the first valid start frame")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"pred_h{args.horizon}.png"), dpi=110)
    print("saved figure", flush=True)
json.dump(summary, open(os.path.join(out, (f"summary_eval_h{args.horizon}.json" if args.horizon != 15 else "summary_eval.json") if args.load
                                       else "summary.json"), "w"), indent=1)
print("saved", out, flush=True)
