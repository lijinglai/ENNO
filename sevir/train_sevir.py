"""ENNO on SEVIR IR069 (6.9 um water vapour, 192 x 192, 384 km x 384 km, treated as periodic; space in km, time in
minutes, u = (x - mean) / std of the training data).

Model: enno/model_nd.py with the settings of the Swift-Hohenberg example (d = 4, M = 2, rho = 2, K = N // 3, f = 3 x 29
SiLU). --latent M --tin T: encoder from the last T observed frames to M latent fields and decoder, both pointwise MLPs;
without --latent the state is the last frame. --couple: the latent fields are coupled through f (enno/coupled_nd.py);
without it they evolve independently.
Training: from random start frames, each step size s*dt in --taus runs over --rollout frames; the loss is the sum over the
step sizes of the MSE over the path (plus --recon times the MSE of the decoded initial state); Adam, learning rate 1e-3
(symbol 1e-2), 1000 warm-up updates, cosine decay over the last 20%, batch 32. The model with the lowest validation
error is kept (model_best.eqx, test_best.json); the final one is tested too (test_final.json).

Protocol: the training and validation arrays hold the frames 0, 2, ..., 48 only (10 min apart); training steps (--taus, in
5-min frames), rollout and history use these observed frames, and validation scores the observed frames 38, 40, ..., 48.
The test array holds all 49 frames: from origin 36 every lead 5, 10, ..., 60 min is scored; the odd ones (5, 15, ..., 55
min) are times never observed in training.
Test: for each step e in --eval-steps (5-min frames), lead L is reached by floor(L / e) steps of e and one step of the
remainder; pooled MSE per lead ("anylead" in test_*.json).

The commands of all reported runs are in sevir/run_sevir.sh. The main model (ten input frames, four coupled latent
fields):
    python sevir/train_sevir.py --name ir069f_encrec_couple_s0 --seed 0 --obs-stride 2 --taus 2,4 --rollout 12 --phi1 \\
        --steps 50000 --val-every 1000 --eval-steps 1,2,3,4,6,12 --tin 10 --latent 4 --recon 1 --couple
"""
import argparse
import json
import os
import sys
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from enno import CoupledENNOnd, ENNOnd, spectral_features_nd  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(ROOT, "data", "sevir"))
p.add_argument("--dataset", choices=["ir069"], default="ir069")
p.add_argument("--tag", default=None, help="train/val file train_val_<tag>.npy")
p.add_argument("--test-tag", default="192_ir069_full", help="test file test_<tag>.npy")
p.add_argument("--norm", default="ir069_full_norm.json", help="normalisation file in --data")
p.add_argument("--obs-stride", type=int, default=2,
               help="observation interval in 5-min frames; 2 = the train/val arrays hold frames 0, 2, ..., 48 only")
p.add_argument("--n-train", type=int, default=10340)
p.add_argument("--n-val", type=int, default=500)
p.add_argument("--n-test", type=int, default=2439)
p.add_argument("--L", type=float, default=384.0, help="domain size in km")
p.add_argument("--dt", type=float, default=5.0, help="frame interval in minutes")
p.add_argument("--taus", default="1,2", help="training step sizes as multiples of dt (multiples of --obs-stride)")
p.add_argument("--pos-enc", action="store_true",
               help="f also gets the periodic position code (sin, cos)(2 pi x/L), (sin, cos)(2 pi y/L)")
p.add_argument("--d", type=int, default=4)
p.add_argument("--M", type=int, default=2)
p.add_argument("--rho", type=int, default=2)
p.add_argument("--K", type=int, default=None, help="mode cutoff; default N//3")
p.add_argument("--width", type=int, default=29)
p.add_argument("--depth", type=int, default=3)
p.add_argument("--act", default="silu")
p.add_argument("--phi1", action="store_true")
p.add_argument("--zero-out", action="store_true")
p.add_argument("--tin", type=int, default=1, help="input frames (history) fed to the encoder")
p.add_argument("--latent", type=int, default=0,
               help="number of latent fields M; 0 = no encoder-decoder (the state is the last input frame)")
p.add_argument("--couple", action="store_true",
               help="f reads the features of all latent fields and returns one value per field; "
                    "default: the same scalar f for every field")
p.add_argument("--recon", type=float, default=0.0,
               help="weight of the lead-0 reconstruction term ||R[E(history)] - u_0||^2 in the training loss")
p.add_argument("--enc-width", type=int, default=64)
p.add_argument("--enc-depth", type=int, default=2)
p.add_argument("--steps", type=int, default=10000)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--rollout", type=int, default=10, help="training rollout length in frames of dt")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--lr-lin", type=float, default=1e-2)
p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--sched", choices=["cosine", "wsd"], default="wsd")
p.add_argument("--decay-frac", type=float, default=0.2)
p.add_argument("--val-every", type=int, default=500)
p.add_argument("--patience", type=int, default=20000, help="updates without validation improvement before stopping")
p.add_argument("--log-every", type=int, default=100)
p.add_argument("--eval-steps", default="1,2,3,4", help="test step sizes as multiples of dt (must divide the horizon)")
p.add_argument("--eval-batch", type=int, default=25)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out-root", default=os.path.join(ROOT, "results", "sevir"))
p.add_argument("--name", default="run")
p.add_argument("--load", default=None, help="model .eqx: no training, only the test evaluation")
p.add_argument("--time-budget", type=float, default=0.0,
               help="seconds per job (0 = off): checkpoint (results/sevir/<name>/ckpt.*) and exit 0 when "
                    "exceeded; the next job resumes training or the test (chains of short jobs)")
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
print("devices:", jax.devices(), " matmul precision:", jax.config.jax_default_matmul_precision, flush=True)

# ---------------- data ----------------
NT, ORIGIN, HORIZON = 49, 36, 12
# IR069: 192x192, int16 = brightness temperature in 0.01 deg C; u = (x - mean) / std of the training data
tag = "192_ir069_full_obs2"
norm = json.load(open(os.path.join(args.data, args.norm)))
OFFSET, SCALE = float(norm["mean"]), float(norm["std"])
tag = args.tag or tag
test_tag = args.test_tag or tag
SO = args.obs_stride                                      # observation interval in frames of dt
t0 = time.time()
tv = np.load(os.path.join(args.data, f"train_val_{tag}.npy"), mmap_mode="r")
assert tv.shape[0] >= args.n_train + args.n_val, tv.shape
assert tv.shape[1] == (NT - 1) // SO + 1, f"train/val arrays must hold every {SO}-th frame: {tv.shape}"
train_np = tv[:args.n_train] if SO > 1 else np.ascontiguousarray(tv[:args.n_train])   # SO > 1: loaded for training
val_np = np.ascontiguousarray(tv[args.n_train:args.n_train + args.n_val])
test_np = np.load(os.path.join(args.data, f"test_{test_tag}.npy"), mmap_mode="r")[:args.n_test]
if SO == 1:
    test_np = np.ascontiguousarray(test_np)
assert test_np.shape[1] == NT
N = int(train_np.shape[-1])
L, dt = args.L, args.dt
NT_OBS = train_np.shape[1]                                # frames in the train/val arrays
print(f"data {tag} / test {test_tag}: train {train_np.shape}, val {val_np.shape}, test {test_np.shape}, N={N}, "
      f"dx={L / N:g} km, dt={dt:g} min, observation interval {SO * dt:g} min ({time.time() - t0:.0f} s)", flush=True)


def to_float(x):
    return (x.astype(jnp.float32) - OFFSET) / SCALE


# fixed normalisation from training data: feature std and std of the finite-difference time derivative
rng = np.random.default_rng(0)
n_snap = 256 if N <= 160 else 64
snaps = (train_np[rng.integers(0, args.n_train, n_snap), rng.integers(0, NT_OBS, n_snap)].astype(np.float32) - OFFSET) / SCALE
feat = spectral_features_nd(snaps, L, args.rho, args.K)
feat_scale = feat.std(axis=(0, 2, 3))
del feat
s1 = s2 = cnt = 0.0
for e in rng.choice(args.n_train, min(100, args.n_train), replace=False):
    du = np.diff(train_np[e].astype(np.float64) / SCALE, axis=0) / (SO * dt)
    s1, s2, cnt = s1 + du.sum(), s2 + (du**2).sum(), cnt + du.size
out_scale = float(np.sqrt(s2 / cnt - (s1 / cnt) ** 2))
print("feature scales:", np.round(feat_scale, 5), " output scale:", f"{out_scale:.4e}", flush=True)

# ---------------- model / optimiser ----------------
key = jax.random.PRNGKey(args.seed)
key, mk = jax.random.split(key)
core_args = dict(n_dims=2, L=L, N=N, d=args.d, M=args.M, rho=args.rho, K=args.K, width=args.width, depth=args.depth,
                 activation=args.act, phi1=args.phi1, feat_scale=feat_scale, out_scale=out_scale,
                 zero_out=args.zero_out, pos_enc=args.pos_enc, key=mk)
assert not args.couple or args.latent > 0, "--couple needs latent fields (--latent)"
core = CoupledENNOnd(n_fields=args.latent, **core_args) if args.couple else ENNOnd(**core_args)


class LatentENNO(eqx.Module):
    """Latent rollout: w_0 = E[u_{-T_in+1..0}] (pointwise MLP R^T_in -> R^M), one ENNO step for all latent fields together
    (coupled) or for each of them separately, u_j = R[w_j] (pointwise MLP R^M -> R). latent = 0: E = last frame,
    R = identity."""
    core: ENNOnd
    enc: eqx.nn.MLP | None
    dec: eqx.nn.MLP | None

    def encode(self, hist):                                   # (T_in, N, N) -> (M, N, N)
        if self.enc is None:
            return hist[-1:]
        flat = hist.reshape(hist.shape[0], -1)
        return jax.vmap(self.enc, in_axes=1, out_axes=1)(flat).reshape((-1,) + hist.shape[1:])

    def step(self, w, tau):                                   # (M, N, N) -> (M, N, N)
        if isinstance(self.core, CoupledENNOnd):
            return self.core(w, tau)
        return jax.vmap(lambda f: self.core(f[None], tau)[0])(w)

    def decode(self, w):                                      # (M, N, N) -> (N, N)
        if self.dec is None:
            return w[0]
        return jax.vmap(self.dec, in_axes=1)(w.reshape(w.shape[0], -1)).reshape(w.shape[1:])


if args.latent > 0:
    key, ke, kd = jax.random.split(key, 3)
    enc = eqx.nn.MLP(args.tin, args.latent, args.enc_width, args.enc_depth, activation=jax.nn.silu, key=ke)
    dec = eqx.nn.MLP(args.latent, "scalar", args.enc_width, args.enc_depth, activation=jax.nn.silu, key=kd)
else:
    assert args.tin == 1, "without an encoder only the last frame is used: --tin 1"
    enc = dec = None
model = LatentENNO(core, enc, dec)
TIN = args.tin
lin_fields = lambda m: (m.core.p_free, m.core.theta, m.core.q)
n_params = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
n_core = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(core, eqx.is_array)))
print(f"params: {n_params} (ENNO core {n_core}: MLP {args.width}x{args.depth} {args.act}, d={args.d}, "
      f"2M={2 * args.M}, rho={args.rho}, K={core.K}, phi1={args.phi1}; T_in={TIN}, latent fields={args.latent}"
      f"{f', encoder/decoder {args.enc_depth}x{args.enc_width}' if args.latent else ''}"
      f"{', coupled through f' if args.couple else ''})", flush=True)

steps = [int(s) for s in args.taus.split(",")]
taus = [s * dt for s in steps]
R = args.rollout
assert all(s <= R for s in steps) and NT > R
assert all(s % SO == 0 for s in steps) and R % SO == 0, "training steps and rollout must be multiples of --obs-stride"
STEPS_OBS, R_OBS = [s // SO for s in steps], R // SO       # in frames of the train/val arrays
ORIGIN_OBS, HORIZON_OBS = ORIGIN // SO, HORIZON // SO
assert ORIGIN % SO == 0 and HORIZON % SO == 0
warm = min(args.warmup, args.steps // 10)


def make_sched(peak):
    if args.sched == "cosine":
        return optax.warmup_cosine_decay_schedule(0.0, peak, warm, args.steps)
    n_decay = max(1, int(args.decay_frac * args.steps))
    return optax.join_schedules([optax.linear_schedule(0.0, peak, warm), optax.constant_schedule(peak),
                                 optax.cosine_decay_schedule(peak, n_decay)],
                                boundaries=[warm, args.steps - n_decay])


params = eqx.filter(model, eqx.is_array)
labels = jax.tree_util.tree_map(lambda _: "net", params)
labels = eqx.tree_at(lin_fields, labels, ("lin",) * len(lin_fields(labels)))
opt = optax.multi_transform({"net": optax.adam(make_sched(args.lr)), "lin": optax.adam(make_sched(args.lr_lin))},
                            lambda _: labels)
opt_state = opt.init(params)


def path(model, hist, tau, n):
    """hist (B, T_in, N, N) -> decoded predictions (n, B, N, N); each step rematerialised in the backward pass."""
    @jax.checkpoint
    def body(w, _):
        w = jax.vmap(model.step, in_axes=(0, None))(w, tau)
        return w, jax.vmap(model.decode)(w)
    return jax.lax.scan(body, jax.vmap(model.encode)(hist), None, length=n)[1]


def loss_rollout(model, hist, targets):
    parts = [jnp.mean((path(model, hist, tau, R_OBS // so) - tg) ** 2) for so, tau, tg in zip(STEPS_OBS, taus, targets)]
    if args.recon > 0:                       # lead 0: the decoded initial state must match the last input frame
        rec = jax.vmap(lambda h: model.decode(model.encode(h)))(hist)
        parts.append(args.recon * jnp.mean((rec - hist[:, -1]) ** 2))
    parts = jnp.stack(parts)
    return parts.sum(), parts


@eqx.filter_jit
def update(model, opt_state, key, U):
    kb, kt = jax.random.split(key)
    b = jax.random.randint(kb, (args.batch,), 0, U.shape[0])
    t = jax.random.randint(kt, (args.batch,), TIN - 1, U.shape[1] - R_OBS)
    hist = to_float(U[b[:, None], t[:, None] + jnp.arange(1 - TIN, 1)[None]])         # (B, T_in, N, N)
    targets = [jnp.moveaxis(to_float(U[b[:, None], t[:, None] + so * jnp.arange(1, R_OBS // so + 1)[None]]), 1, 0)
               for so in STEPS_OBS]                                          # each (n, B, N, N)
    (loss, parts), grads = eqx.filter_value_and_grad(loss_rollout, has_aux=True)(model, hist, targets)
    updates, opt_state = opt.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    return eqx.apply_updates(model, updates), opt_state, loss, parts


@eqx.filter_jit
def update_host(model, opt_state, hist_i, targets_i):
    """as update, with the batch gathered on the host (integer frames): for data that do not fit on the GPU."""
    hist = to_float(hist_i)
    targets = [jnp.moveaxis(to_float(tg), 1, 0) for tg in targets_i]
    (loss, parts), grads = eqx.filter_value_and_grad(loss_rollout, has_aux=True)(model, hist, targets)
    updates, opt_state = opt.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    return eqx.apply_updates(model, updates), opt_state, loss, parts


def host_batch(rng_b):
    b = rng_b.integers(0, train_np.shape[0], args.batch)
    t = rng_b.integers(TIN - 1, NT_OBS - R_OBS, args.batch)
    hist = train_np[b[:, None], t[:, None] + np.arange(1 - TIN, 1)[None]]
    targets = [train_np[b[:, None], t[:, None] + so * np.arange(1, R_OBS // so + 1)[None]] for so in STEPS_OBS]
    return jnp.asarray(hist), [jnp.asarray(x) for x in targets]


@eqx.filter_jit
def rollout_eval(model, hist, tau, n):
    def body(w, _):
        w = jax.vmap(model.step, in_axes=(0, None))(w, tau)
        return w, jax.vmap(model.decode)(w)
    return jax.lax.scan(body, jax.vmap(model.encode)(hist), None, length=n)[1]     # (n, B, N, N)


# ---------------- prediction and test errors ----------------
def predict(model, X, origin, s, n, hs=1):
    """X (B, T, N, N) integer frames; forecast from frame `origin` with steps of s*dt (history origin-hs*(T_in-1),
    ..., origin in steps of hs frames) -> (n, B, N, N). hs = 1 for arrays that hold the observed frames only."""
    if model is None:                                                         # persistence
        u0 = to_float(X[:, origin])
        return jnp.broadcast_to(u0, (n,) + u0.shape)
    return rollout_eval(model, to_float(X[:, origin - hs * (TIN - 1):origin + 1:hs]), s * dt, n)


@eqx.filter_jit
def enc_states(model, hist):
    return jax.vmap(model.encode)(hist)


@eqx.filter_jit
def step_states(model, w, tau):
    return jax.vmap(model.step, in_axes=(0, None))(w, tau)


@eqx.filter_jit
def dec_states(model, w):
    return jax.vmap(model.decode)(w)


def evaluate_any(model, D, eval_steps):
    """Full-frame test array D (E, 49, N, N); origin ORIGIN, history every SO frames. For every test step e (frames)
    and every lead L = 1..HORIZON frames: floor(L/e) steps of e*dt and one step of the remainder (if any).
    model None: persistence (one entry). Per lead: pooled MSE / MAE and the event-mean MSE with its SE."""
    res = {"origin": ORIGIN, "obs_stride": SO, "anylead": {}}
    for e in ([1] if model is None else eval_steps):
        se, ae, ev = np.zeros(HORIZON), np.zeros(HORIZON), []
        for i in range(0, len(D), args.eval_batch):
            X = jnp.asarray(D[i:i + args.eval_batch])
            evb = np.zeros((X.shape[0], HORIZON))
            if model is not None:
                chain = [enc_states(model, to_float(X[:, ORIGIN - SO * (TIN - 1):ORIGIN + 1:SO]))]
                for _ in range(HORIZON // e):
                    chain.append(step_states(model, chain[-1], float(e * dt)))
            for Lf in range(1, HORIZON + 1):
                if model is None:
                    pred = to_float(X[:, ORIGIN])
                else:
                    q, r = divmod(Lf, e)
                    w = chain[q] if r == 0 else step_states(model, chain[q], float(r * dt))
                    pred = dec_states(model, w)
                d = pred - to_float(X[:, ORIGIN + Lf])
                se[Lf - 1] += float(jnp.sum(d ** 2))
                ae[Lf - 1] += float(jnp.sum(jnp.abs(d)))
                evb[:, Lf - 1] = np.asarray(jnp.mean(d ** 2, axis=(1, 2)))
            ev.append(evb)
        ev = np.concatenate(ev)
        cnt = len(D) * N * N
        mse = se / cnt
        lead = dt * np.arange(1, HORIZON + 1)
        obs = (np.arange(1, HORIZON + 1) % SO) == 0                          # leads on the observation grid
        res["anylead"][f"{e * dt:g}min"] = dict(
            lead_min=lead.tolist(), mse=mse.tolist(), mae=(ae / cnt).tolist(), mse_event_mean=ev.mean(0).tolist(),
            mse_event_se=(ev.std(0, ddof=1) / np.sqrt(len(ev))).tolist(), mean_all=float(mse.mean()),
            mean_observed_leads=float(mse[obs].mean()),
            mean_intermediate_leads=float(mse[~obs].mean()) if (~obs).any() else None)
    return res


def val_error(model):
    """val arrays hold the observed frames only (every SO-th); steps of s*dt = so observed frames."""
    se, cnt = 0.0, 0
    for s, so in zip(steps, STEPS_OBS):
        n = HORIZON_OBS // so
        part = 0.0
        for i in range(0, len(val_np), args.eval_batch):
            X = jnp.asarray(val_np[i:i + args.eval_batch])
            pred = predict(model, X, ORIGIN_OBS, s, n)
            tgt = to_float(X[:, ORIGIN_OBS + so * jnp.arange(1, n + 1)])         # (B, n, N, N)
            part += float(jnp.sum((pred - jnp.moveaxis(tgt, 1, 0)) ** 2))
        se += part / (len(val_np) * n * N * N)
        cnt += 1
    return se / cnt


def coef_str(m):
    c = m.core.coefficients()
    return " ".join(f"{k}:{c[k]:.3g}" for k in ("00", "10", "01", "20", "11", "02", "40", "04") if k in c)


# ---------------- training ----------------
history, train_time = [], 0.0
best_model, best_val, best_it = model, float("inf"), 0
if args.load:
    model = eqx.tree_deserialise_leaves(args.load, model)
    best_model = model
    print(f"loaded {args.load}; no training", flush=True)
else:
    HOST = SO > 1                                    # full data: batches gathered on the host
    rng_b = np.random.default_rng(args.seed + 7)
    CK, CKJ = os.path.join(out, "ckpt.eqx"), os.path.join(out, "ckpt.json")
    start_it, trained, train_prev = 1, False, 0.0
    if args.time_budget > 0 and os.path.exists(CKJ):                          # resume a chained run
        model, opt_state, best_model = eqx.tree_deserialise_leaves(CK, (model, opt_state, model))
        ck = json.load(open(CKJ))
        start_it, best_val, best_it, history = ck["it"] + 1, ck["best_val"], ck["best_it"], ck["history"]
        trained, train_prev = ck["trained"], ck["train_time"]
        rng_b.bit_generator.state = ck["rng_b"]
        key = jnp.asarray(np.array(ck["key"], np.uint32))
        print(f"resumed at update {start_it} (best val {best_val:.4e} at {best_it}, trained {trained})", flush=True)

    def save_ckpt(it, done):
        eqx.tree_serialise_leaves(CK, (model, opt_state, best_model))
        json.dump(dict(it=it, best_val=best_val, best_it=best_it, history=history, trained=done,
                       train_time=train_prev + time.time() - t0, rng_b=rng_b.bit_generator.state,
                       key=np.asarray(key).tolist()), open(CKJ, "w"))

    t0 = time.time()
    if not trained:
        if HOST:
            t1 = time.time()
            train_np = np.array(train_np)            # real copy into RAM (ascontiguousarray kept the memmap)
            print(f"training data loaded ({time.time() - t1:.0f} s)", flush=True)
        U = None if HOST else jnp.asarray(train_np)
        print(f"training: R={R}, paths {[(s, R_OBS // so) for s, so in zip(steps, STEPS_OBS)]} (step multiple, "
              f"n steps), batch {args.batch}, {args.steps} updates, schedule {args.sched}, host batches {HOST}",
              flush=True)
    for it in range(start_it, (0 if trained else args.steps) + 1):
        if over_budget():
            save_ckpt(it - 1, False)
            print(f"PAUSED at update {it - 1} (time budget), checkpoint saved", flush=True)
            raise SystemExit(0)
        if HOST:
            hist_i, tg_i = host_batch(rng_b)
            model, opt_state, loss, parts = update_host(model, opt_state, hist_i, tg_i)
        else:
            key, sk = jax.random.split(key)
            model, opt_state, loss, parts = update(model, opt_state, sk, U)
        if it % args.log_every == 0 or it == 1:
            if not np.isfinite(float(loss)):
                print(f"step {it}: loss is not finite, stopping", flush=True)
                break
            print(f"step {it:6d}  loss {float(loss):.4e}  per-tau {' '.join(f'{float(v):.3e}' for v in parts)}  "
                  f"c[{coef_str(model)}]  ({time.time() - t0:.0f} s)", flush=True)
        if it % args.val_every == 0 or it == args.steps:
            v = val_error(model)
            better = v < best_val
            if better:
                best_model, best_val, best_it = model, v, it
                eqx.tree_serialise_leaves(os.path.join(out, "model_best.eqx"), model)
            history.append(dict(step=it, loss=float(loss), parts=[float(x) for x in parts], val=v))
            print(f"  val {v:.4e}{'  *best*' if better else ''}  (best {best_val:.4e} at {best_it})", flush=True)
            if it - best_it >= args.patience:
                print(f"early stop: no validation improvement for {it - best_it} updates", flush=True)
                break
    train_time = train_prev + (0.0 if trained else time.time() - t0)
    if not trained:
        eqx.tree_serialise_leaves(os.path.join(out, "model_final.eqx"), model)
        json.dump(history, open(os.path.join(out, "history.json"), "w"), indent=1)
        print(f"training done: {train_time / 60:.1f} min, best val {best_val:.4e} at update {best_it}", flush=True)
        if args.time_budget > 0:
            train_prev, t0 = train_time, time.time()
            save_ckpt(args.steps, True)
            if over_budget(0.5):
                print("PAUSED after training (test in the next job)", flush=True)
                raise SystemExit(0)
    train_np = None

# ---------------- test ----------------
eval_steps = [int(s) for s in args.eval_steps.split(",")]
summary = dict(name=args.name, params=int(n_params), train_time_min=round(train_time / 60, 2), best_val=best_val,
               best_update=best_it, learned_c_best=best_model.core.coefficients(),
               learned_c_final=model.core.coefficients())
evals = [("persistence", None), ("best", best_model)] + ([] if args.load else [("final", model)])
for lab, m in evals:
    t1 = time.time()
    fn = os.path.join(out, f"test_{lab}.json")
    r = json.load(open(fn)) if (args.time_budget > 0 and os.path.exists(fn)) else None
    for e in ([1] if m is None else eval_steps):                         # one step size at a time (resumable)
        if r is not None and f"{e * dt:g}min" in r["anylead"]:
            continue
        if over_budget(0.6):
            print(f"PAUSED before test [{lab}] step {e} (time budget)", flush=True)
            raise SystemExit(0)
        re_ = evaluate_any(m, test_np, [e])
        if r is None:
            r = re_
        else:
            r["anylead"].update(re_["anylead"])
        json.dump(r, open(fn, "w"), indent=1)
    summary[lab] = {k: dict(mse=[round(x, 6) for x in v["mse"]], mean_all=v["mean_all"],
                            mean_observed_leads=v["mean_observed_leads"],
                            mean_intermediate_leads=v["mean_intermediate_leads"]) for k, v in r["anylead"].items()}
    for k, v in r["anylead"].items():
        print(f"test [{lab}] step {k:>6} ({time.time() - t1:.0f} s): mean MSE all {v['mean_all']:.4e} | "
              f"observed leads {v['mean_observed_leads']:.4e} | intermediate {v['mean_intermediate_leads']:.4e} | "
              + " ".join(f"{L_:g}:{x:.3e}" for L_, x in zip(v["lead_min"], v["mse"])), flush=True)
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
print("saved", out, flush=True)
