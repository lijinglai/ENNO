"""Train ENNO on an APEBench scenario with several step sizes and evaluate rollouts with APEBench metrics.

    source env_jax.sh && python train_enno.py --name ks_cons_base                       # 1D, defaults: phy_ks_cons
    python train_enno.py --scenario phy_sh --dims 2 --taus 1,2 --name sh_base         # 2D (ENNOnd)

Data: APEBench train/test trajectories of the scenario (its own seeds), so any other method can be trained
and scored on exactly the same data. Step sizes tau_s = s * dt for s in --taus.
Loss: sum_s mean_{pairs, grid} |S_{tau_s}[u(t)] - u(t + tau_s)|^2   (optionally weighted by 1/tau_s^2).
Evaluation: autoregressive rollout with tau = dt from the test initial states, metrics from
scene.perform_tests_on_rollout (same code APEBench uses for its own networks).
1D uses enno.model.ENNO; 2D/3D (or --nd) uses enno.model_nd.ENNOnd.
Output: results/enno/<name>/ : config.json, summary.json, metrics.npz, model.eqx, rollout.png
"""
import argparse
import json
import os
import time

import apebench
import equinox as eqx
import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import optax

from enno import ENNO, ENNOnd, spectral_features, spectral_features_nd
from enno.plotting import plot_rollout

p = argparse.ArgumentParser()
p.add_argument("--name", default="run")
p.add_argument("--scenario", default="phy_ks_cons")
p.add_argument("--dims", type=int, default=None, help="num_spatial_dims; default: scenario default")
p.add_argument("--train-samples", type=int, default=None, help="default: APEBench scenario default")
p.add_argument("--train-horizon", type=int, default=None)
p.add_argument("--test-samples", type=int, default=None)
p.add_argument("--test-horizon", type=int, default=None)
p.add_argument("--dt", type=float, default=None, help="data time step; default: scenario default")
p.add_argument("--ic-warmup", type=int, default=None,
               help="APEBench num_warmup_steps (steps of size dt before data are recorded); default: scenario")
p.add_argument("--taus", default="1,2,3", help="step sizes as multiples of dt")
p.add_argument("--tau-weight", choices=["none", "inv2"], default="none", help="inv2: weight L_s by 1/tau_s^2")
p.add_argument("--d", type=int, default=4, help="max derivative order in g")
p.add_argument("--M", type=int, default=2, help="leading even order 2M is forced dissipative; 0 = none")
p.add_argument("--rho", type=int, default=2, help="jet order of the Nemytskii features")
p.add_argument("--K", type=int, default=None, help="mode cutoff (Euclidean on integer indices); default N//3")
p.add_argument("--width", type=int, default=64)
p.add_argument("--depth", type=int, default=3)
p.add_argument("--act", default="silu")
p.add_argument("--zero-out", action="store_true", help="zero-initialise the output layer of f (paper)")
p.add_argument("--scale-symbol", action="store_true",
               help="train dimensionless symbol coefficients chat_n = c_n * dt * k_ref^n, k_ref = 2 pi K / L")
p.add_argument("--phi1", action="store_true", help="use tau*phi1(tau g) instead of tau for the correction")
p.add_argument("--no-sos", action="store_true", help="nD only: leading even part isotropic only")
p.add_argument("--nd", action="store_true", help="use ENNOnd also in 1D")
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--batch", type=int, default=64, help="pairs per step size per update")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--lr-lin", type=float, default=None, help="learning rate of the symbol coefficients; default --lr")
p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--sched", choices=["cosine", "wsd"], default="cosine",
               help="cosine: warm-up then cosine decay to 0 over all steps; wsd: warm-up, constant, and a cosine "
                    "decay to 0 over the last --decay-frac of the steps")
p.add_argument("--decay-frac", type=float, default=0.2)
p.add_argument("--rollout", type=int, default=1,
               help="R > 1: multi-step loss as kdv/train_enno_kdv.py --rollout: from a shared start frame t, "
                    "each step size s runs R // s steps of s dt against the frames t + s, t + 2s, ...; MSE averaged "
                    "along each path, paths summed; --batch start frames per update")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--log-every", type=int, default=500)
p.add_argument("--out-root", default="results/enno")
p.add_argument("--eval-start", type=int, default=None,
               help="common protocol (enno/scoring.py): roll out from this test frame instead of frame 0")
p.add_argument("--half-ref", default=None, help="npy with reference states dt/2 after the start frame")
p.add_argument("--t32-ref", default=None,
               help="npy with reference states 3 dt/2 after the start frame; prediction = one dt step, then dt/2")
p.add_argument("--noise", type=float, default=0.0,
               help="relative noise on the training trajectories, generated exactly as in "
                    "swift_hohenberg/run_ewsindy_sh2d.py (default_rng(1234), i.i.d. Gaussian with noise * each trajectory's "
                    "std, trajectories in order); test data stay clean")
p.add_argument("--no-remat", action="store_true",
               help="rollout loss without gradient checkpointing (faster, more memory)")
p.add_argument("--norm-noise", type=float, default=None,
               help="diagnostic: compute the fixed normalisation constants (feature and output scales) from the "
                    "training data with this noise level instead of --noise (same noise realisation)")
p.add_argument("--init", default=None,
               help="model.eqx of a run with the same data/model arguments: start training from it (continuation; "
                    "the optimiser state and the learning-rate schedule start afresh)")
p.add_argument("--load", default=None,
               help="model.eqx of a run with the same data/model arguments: no training, only the evaluation "
                    "(with --eval-start: the common test protocol, also when --holdout was used for training)")
p.add_argument("--holdout", type=int, default=0,
               help="validation mode: train on all but the last H training trajectories, then roll out from frame "
                    "--eval-start (default 9) on the held-out ones and report the error; the test set is not used")
args = p.parse_args()

out = os.path.join(args.out_root, args.name)
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "config.json"), "w") as fh:
    json.dump(vars(args), fh, indent=1)
print("devices:", jax.devices(), flush=True)

# ---------------- data ----------------
overrides = {k: v for k, v in dict(num_spatial_dims=args.dims, num_train_samples=args.train_samples,
                                   train_temporal_horizon=args.train_horizon, num_test_samples=args.test_samples,
                                   test_temporal_horizon=args.test_horizon, dt=args.dt,
                                   num_warmup_steps=args.ic_warmup).items() if v is not None}
scene = apebench.scenarios.scenario_dict[args.scenario](**overrides)
assert scene.num_channels == 1, "single-channel scenarios only"
n_dims = int(scene.num_spatial_dims)
L, N, dt = float(scene.domain_extent), int(scene.num_points), float(scene.dt)
t0 = time.time()
train = np.asarray(scene.get_train_data())          # (S, T+1, 1, N[, N])
test = np.asarray(scene.get_test_data())            # (S_test, H+1, 1, N[, N])
print(f"{args.scenario} ({n_dims}D): L={L:.4f} N={N} dt={dt}; train {train.shape}, test {test.shape} "
      f"({time.time() - t0:.1f} s); test checksum {float(np.abs(test).sum()):.6e}", flush=True)

def add_noise(clean, level):                        # identical noise realisation to the E-SINDy runs
    rng_noise = np.random.default_rng(1234)
    noisy = clean.copy()
    for i in range(noisy.shape[0]):
        noisy[i] += (rng_noise.standard_normal(noisy[i].shape) * level * noisy[i].std()).astype(noisy.dtype)
    return noisy


train_clean = train
if args.noise > 0:
    train = add_noise(train_clean, args.noise)
    print(f"training data: {args.noise:g} relative Gaussian noise added (seed 1234)", flush=True)
# data from which the fixed normalisation constants are computed (diagnostic: --norm-noise)
train_norm = train if args.norm_noise is None else add_noise(train_clean, args.norm_noise)

if args.holdout > 0:                                 # validation split taken from the training trajectories
    val = train[-args.holdout:]
    train = train[:-args.holdout]
    train_norm = train_norm[:-args.holdout]
    print(f"validation mode: training on {train.shape[0]} trajectories, validating on {val.shape[0]}", flush=True)

steps = [int(s) for s in args.taus.split(",")]
taus = [s * dt for s in steps]
state_shape = train.shape[2:]
pairs = [(jnp.asarray(train[:, :-s].reshape(-1, *state_shape)), jnp.asarray(train[:, s:].reshape(-1, *state_shape)))
         for s in steps]
print("step sizes:", taus, " pairs per step size:", [int(x.shape[0]) for x, _ in pairs], flush=True)

# normalisation (fixed, from training data): feature std and std of the finite-difference time derivative
snaps = train_norm[:, :, 0].reshape(-1, *train_norm.shape[3:])
snaps = snaps[np.random.default_rng(0).permutation(len(snaps))[:256]]
use_nd = n_dims > 1 or args.nd
feat = spectral_features_nd(snaps, L, args.rho, args.K) if use_nd else spectral_features(snaps, L, args.rho, args.K)
feat_scale = feat.std(axis=tuple(i for i in range(feat.ndim) if i != 1))
out_scale = float(((train_norm[:, 1:] - train_norm[:, :-1]) / dt).std())
print("feature scales:", np.round(feat_scale, 3), " output scale:", round(out_scale, 3),
      "" if args.norm_noise is None else f"(computed from data with {args.norm_noise:g} noise)", flush=True)

# ---------------- model / training ----------------
key = jax.random.PRNGKey(args.seed)
key, mk = jax.random.split(key)
common = dict(L=L, N=N, d=args.d, M=args.M, rho=args.rho, K=args.K, width=args.width, depth=args.depth,
              activation=args.act, phi1=args.phi1, feat_scale=feat_scale, out_scale=out_scale,
              zero_out=args.zero_out, key=mk)
if args.scale_symbol:
    K_eff = N // 3 if args.K is None else args.K
    common.update(t_scale=dt, k_scale=2 * np.pi * K_eff / L)
    print(f"symbol scaling: t_scale={dt}, k_scale={2 * np.pi * K_eff / L:.4f}", flush=True)
if use_nd:
    model = ENNOnd(n_dims=n_dims, sos=not args.no_sos, **common)
    lin_fields = lambda m: (m.p_free, m.theta, m.q)
else:
    model = ENNO(**common)
    lin_fields = lambda m: (m.c_free, m.theta)
if args.init:                                        # continuation: start from a trained model
    model = eqx.tree_deserialise_leaves(args.init, model)
    print(f"initialised from {args.init}", flush=True)
n_params = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
print(f"ENNO{'nd' if use_nd else ''} params: {n_params} (MLP {args.width}x{args.depth}, d={args.d}, 2M={2 * args.M}, "
      f"rho={args.rho}, K={model.K}, phi1={args.phi1})", flush=True)


def coef_dict(m):
    if use_nd:
        return m.coefficients()
    return {str(n): float(c) for n, c in enumerate(np.asarray(m.coefficients()))}


# true linear coefficients in the (ik)^n convention, where the scenario defines them
true_c = {}
if hasattr(scene, "a_coefs") and n_dims == 1:
    true_c = {str(n): float(a) for n, a in enumerate(scene.a_coefs)}
if args.scenario == "phy_sh" and n_dims == 2:
    r, kc = float(scene.reactivity), float(scene.critical_number)
    true_c = {"00": r - kc**2, "20": -2 * kc, "02": -2 * kc, "40": -1.0, "22": -2.0, "04": -1.0}
if args.scenario == "phy_ks" and n_dims == 2:             # u_t = a2 Lap u + a4 Lap^2 u - (1/2)|grad u|^2 (exponax)
    a2, a4 = float(scene.a_coefs[2]), float(scene.a_coefs[4])
    true_c = {"00": 0.0, "20": a2, "02": a2, "40": a4, "22": 2 * a4, "04": a4}
print("true c:", true_c, flush=True)

weights = [1.0 / t**2 if args.tau_weight == "inv2" else 1.0 for t in taus]
warm = min(args.warmup, args.steps // 10)


def make_sched(peak):
    if args.sched == "cosine":
        return optax.warmup_cosine_decay_schedule(0.0, peak, warm, args.steps)
    n_decay = max(1, int(args.decay_frac * args.steps))
    return optax.join_schedules([optax.linear_schedule(0.0, peak, warm), optax.constant_schedule(peak),
                                 optax.cosine_decay_schedule(peak, n_decay)],
                                boundaries=[warm, args.steps - n_decay])


sched = make_sched(args.lr)
sched_lin = make_sched(args.lr_lin or args.lr)
R = args.rollout
if R > 1:
    assert all(s <= R for s in steps) and train.shape[1] > R, (R, steps, train.shape)
    U = jnp.asarray(train)                                    # (S, T+1, 1, N[, N]) trajectories
    print(f"rollout loss: R = {R}, paths {[(s, R // s) for s in steps]} (step size, n steps), start frames "
          f"0..{train.shape[1] - R - 1}, {args.batch} start frames per update; schedule {args.sched}", flush=True)
params = eqx.filter(model, eqx.is_array)
labels = jax.tree_util.tree_map(lambda _: "net", params)
labels = eqx.tree_at(lin_fields, labels, ("lin",) * len(lin_fields(labels)))   # linear-symbol coefficients
# labels is itself a (callable) ENNO module, so wrap it: optax would otherwise call it as a label function
opt = optax.multi_transform({"net": optax.adam(sched), "lin": optax.adam(sched_lin)}, lambda _: labels)
opt_state = opt.init(params)


def loss_fn(model, batches):
    total, parts = 0.0, []
    for (x, y), tau, w in zip(batches, taus, weights):
        pred = jax.vmap(model, in_axes=(0, None))(x, tau)
        l = jnp.mean((pred - y) ** 2)
        parts.append(l)
        total = total + w * l
    return total, jnp.stack(parts)


def path(model, u0, tau, n):
    """n steps of size tau from u0 (B, 1, N[, N]) -> (n, B, 1, N[, N]).  Each step is rematerialised in the backward
    pass (jax.checkpoint, unless --no-remat), so only the n states are stored, not the activations of f at
    every step."""
    def body(u, _):
        u = jax.vmap(model, in_axes=(0, None))(u, tau)
        return u, u
    if not args.no_remat:
        body = jax.checkpoint(body)
    return jax.lax.scan(body, u0, None, length=n)[1]


def loss_rollout(model, u0, targets):
    parts = jnp.stack([jnp.mean((path(model, u0, tau, R // s) - tg) ** 2)
                       for s, tau, tg in zip(steps, taus, targets)])
    return parts.sum(), parts


@eqx.filter_jit
def update(model, opt_state, key, pairs):
    # pairs (or U for the rollout loss) is passed as an argument so the data are not baked into the compiled program
    if R > 1:
        kb, kt = jax.random.split(key)
        b = jax.random.randint(kb, (args.batch,), 0, pairs.shape[0])
        t = jax.random.randint(kt, (args.batch,), 0, pairs.shape[1] - R)
        u0 = pairs[b, t]
        targets = [jnp.moveaxis(pairs[b[:, None], t[:, None] + s * jnp.arange(1, R // s + 1)[None]], 1, 0)
                   for s in steps]                                          # each (n, B, 1, N[, N])
        (loss, parts), grads = eqx.filter_value_and_grad(loss_rollout, has_aux=True)(model, u0, targets)
    else:
        keys = jax.random.split(key, len(pairs))
        batches = []
        for (x, y), k in zip(pairs, keys):
            idx = jax.random.randint(k, (args.batch,), 0, x.shape[0])
            batches.append((x[idx], y[idx]))
        (loss, parts), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model, batches)
    updates, opt_state = opt.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    return eqx.apply_updates(model, updates), opt_state, loss, parts


def fmt_c(c):
    keys = list(true_c) if true_c else list(c)[:6]
    return " ".join(f"{k}:{c.get(k, float('nan')):.3f}" for k in keys)


history = []
t0 = time.time()
if args.load:                                        # evaluation only: reuse a trained model
    model = eqx.tree_deserialise_leaves(args.load, model)
    history.append(dict(step=0, loss=float("nan"), parts=[], c=coef_dict(model)))
    print(f"loaded {args.load}; no training", flush=True)
for it in range(1, 0 if args.load else args.steps + 1):
    key, sk = jax.random.split(key)
    model, opt_state, loss, parts = update(model, opt_state, sk, U if R > 1 else pairs)
    if it % args.log_every == 0 or it == 1:
        c = coef_dict(model)
        history.append(dict(step=it, loss=float(loss), parts=[float(v) for v in parts], c=c))
        print(f"step {it:6d}  loss {float(loss):.3e}  per-tau {' '.join(f'{float(v):.2e}' for v in parts)}  "
              f"c[{fmt_c(c)}]  ({time.time() - t0:.0f} s)", flush=True)
    if not np.isfinite(float(loss)):
        print("loss is not finite, stopping", flush=True)
        break
train_time = time.time() - t0
eqx.tree_serialise_leaves(os.path.join(out, "model.eqx"), model)

# ---------------- validation mode (held-out training trajectories; no test data) ----------------
if args.holdout > 0 and not args.load:
    import sys

    s0 = 9 if args.eval_start is None else args.eval_start
    Hv = val.shape[1] - 1 - s0
    roll = eqx.filter_jit(jax.vmap(ex.rollout(lambda u: model(u, dt), Hv, include_init=False)))
    pv = np.asarray(roll(jnp.asarray(val[:, s0])))                                  # (H, Hv, 1, ...)
    rv = val[:, s0 + 1:]
    err = np.linalg.norm((pv - rv).reshape(*pv.shape[:2], -1), axis=-1) / \
        np.linalg.norm(rv.reshape(*rv.shape[:2], -1), axis=-1)                      # (H, Hv) relative L2
    res = dict(name=args.name, seed=args.seed, val_steps=int(Hv), val_rel_l2_mean=float(err.mean()),
               val_rel_l2_step1=float(err[:, 0].mean()), val_rel_l2_last=float(err[:, -1].mean()),
               finite=bool(np.isfinite(pv).all()), learned_c=coef_dict(model), true_c=true_c,
               train_time_s=round(train_time, 1), config=vars(args))
    json.dump(res, open(os.path.join(out, "val.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=1), flush=True)
    sys.exit(0)

# ---------------- common protocol (all methods scored by enno/scoring.py) ----------------
if args.eval_start is not None:
    import sys

    from enno.scoring import score_rollout

    s0 = args.eval_start
    Hs = test.shape[1] - 1 - s0
    roll = eqx.filter_jit(jax.vmap(ex.rollout(lambda u: model(u, dt), Hs, include_init=False)))
    pred = np.concatenate([np.asarray(roll(jnp.asarray(test[i:i + 5, s0]))) for i in range(0, len(test), 5)])
    half_step = eqx.filter_jit(jax.vmap(lambda u: model(u, 0.5 * dt)))
    half = np.asarray(half_step(jnp.asarray(test[:, s0])))[:, 0]
    half_ref = np.load(args.half_ref) if args.half_ref else None
    t32_ref = np.load(args.t32_ref) if args.t32_ref else None
    full_step = eqx.filter_jit(jax.vmap(lambda u: model(u, dt)))
    t32 = np.asarray(half_step(full_step(jnp.asarray(test[:, s0]))))[:, 0] if t32_ref is not None else None
    extra = dict(method="enno_phi1" if args.phi1 else "enno", name=args.name, seed=args.seed, params=int(n_params),
                 train_time_s=round(train_time, 1), final_loss=history[-1]["loss"],
                 learned_c=coef_dict(model), true_c=true_c)
    s = score_rollout(scene, pred, test, s0, dt, out, half_pred=half if half_ref is not None else None,
                      half_ref=half_ref, extra=extra, t32_pred=t32, t32_ref=t32_ref)
    print(json.dumps(s, indent=1), flush=True)
    sys.exit(0)

# ---------------- evaluation ----------------
H = test.shape[1] - 1
stepper = lambda u: model(u, dt)
rollout = eqx.filter_jit(jax.vmap(ex.rollout(stepper, H, include_init=False)))
pred = np.concatenate([np.asarray(rollout(jnp.asarray(test[i:i + 10, 0]))) for i in range(0, len(test), 10)])
metrics = {k: np.asarray(v)[0] for k, v in scene.perform_tests_on_rollout(pred, test[:, 1:]).items()}
np.savez(os.path.join(out, "metrics.npz"), **metrics)

summary = dict(name=args.name, scenario=args.scenario, dims=n_dims, params=int(n_params),
               train_time_s=round(train_time, 1), final_loss=history[-1]["loss"], dt=dt,
               learned_c=coef_dict(model), true_c=true_c, finite_rollout=bool(np.isfinite(pred).all()))
report_t = sorted({dt, 0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0})
for name, v in metrics.items():
    summary[name] = {f"t={t:g}": float(v[int(round(t / dt)) - 1]) for t in report_t if int(round(t / dt)) <= v.size}
    summary[name + "_mean"] = float(np.nanmean(v))
if "mean_correlation" in metrics:
    below = np.nonzero(~(metrics["mean_correlation"] >= 0.8))[0]
    summary["steps_corr_ge_0.8"] = int(below[0]) if below.size else int(H)
    summary["time_corr_ge_0.8"] = round(summary["steps_corr_ge_0.8"] * dt, 4)

# how close is the learned f to the true nonlinearity?
u_s = jnp.asarray(train[:, ::5].reshape(-1, *state_shape)[:64])
f_vals = np.asarray(jax.vmap(model.nonlinear)(u_s)).reshape(-1)
if hasattr(scene, "convection_coef") and n_dims == 1:
    raw = spectral_features(np.asarray(u_s[:, 0]), L, 1, int(model.K))
    basis = np.stack([raw[:, 0], raw[:, 0] * raw[:, 1]], -1).reshape(-1, 2)      # [u, u u_x]
    summary["f_true_on_[u, u*u_x]"] = [0.0, float(scene.convection_coef)]          # exponax: -b u u_x
    fit_name = "[u, u*u_x]"
elif hasattr(scene, "b_coefs") and n_dims == 1:
    # exponax general nonlinear (checked on KdV, apebench_1d/kdv_oracle.py): b0 u^2 + b1 u u_x + b2 (1/2) u_x^2
    raw = spectral_features(np.asarray(u_s[:, 0]), L, 1, int(model.K))
    uu, ux = raw[:, 0], raw[:, 1]
    basis = np.stack([uu, uu**2, uu * ux, ux**2], -1).reshape(-1, 4)
    b = [float(v) for v in scene.b_coefs]
    summary["f_true_on_[u, u^2, u*u_x, u_x^2]"] = [0.0, b[0], b[1], 0.5 * b[2]]
    fit_name = "[u, u^2, u*u_x, u_x^2]"
elif hasattr(scene, "polynomial_coefficients") or hasattr(scene, "poly_coefs"):
    uu = np.asarray(u_s[:, 0]).reshape(-1)
    basis = np.stack([uu**i for i in range(4)], -1)                               # [1, u, u^2, u^3]
    pc = list(getattr(scene, "polynomial_coefficients", None) or scene.poly_coefs)
    summary["f_true_on_[1, u, u^2, u^3]"] = [float(c) for c in (pc + [0.0] * 4)[:4]]
    fit_name = "[1, u, u^2, u^3]"
else:
    basis = None
if basis is not None:
    coef, *_ = np.linalg.lstsq(basis, f_vals, rcond=None)
    resid = f_vals - basis @ coef
    summary[f"f_fit_on_{fit_name}"] = coef.tolist()
    summary["f_fit_R2"] = float(1 - resid.var() / f_vals.var())
json.dump(dict(summary=summary, history=history), open(os.path.join(out, "summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1), flush=True)

plot_rollout(test, pred, metrics, dt, L, f"ENNO ({args.name})", os.path.join(out, "rollout.png"))
print("saved", out, flush=True)
