"""ENNO on the KdV data (kdv/common.py): identity encoder/decoder (or --latent M), symbol degree --d with the leading
even order 2M constrained dissipative, c_0 trained, rho = 2 (f takes v, v_x, v_xx), K = 64 (Nyquist), f an MLP with
zero-initialised output layer, training step sizes --taus in units of dt = 1e-3. Training: Adam, warm-up + cosine
decay, a fixed budget of --steps updates with --batch starts per step size; the checkpoint is selected on the noisy
validation trajectories (10-step rollout from frame 9, relative L2 against the noisy frames) every --val-every steps.
--rollout R trains on R-step rollouts from noisy start frames, --nt-train NT uses the first NT frames only.

The settings of the reported runs are in kdv/run_kdv.sh (the defaults below are different), e.g.
    source env_jax.sh && python kdv/train_enno_kdv.py --seed 0 --rollout 10 --clip 1 --taus 1,2 --nt-train 50 \
        --width 32 --depth 3 --act silu --method-name enno_roll10_t12_nt50_w32d3_silu
"""
import argparse
import os
import sys
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from enno import ENNO, spectral_features  # noqa: E402
from kdv import latent  # noqa: E402
from kdv.common import H, S0, load, load_clean, score  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--d", type=int, default=3)
p.add_argument("--M", type=int, default=1)
p.add_argument("--rho", type=int, default=2)
p.add_argument("--K", type=int, default=64)
p.add_argument("--width", type=int, default=128)
p.add_argument("--depth", type=int, default=4)
p.add_argument("--act", default="tanh")
p.add_argument("--phi1", action="store_true")
p.add_argument("--even-param", choices=["exp", "softplus"], default="exp",
               help="leading even coefficient -exp(theta) or -softplus(theta)")
p.add_argument("--theta0", type=float, default=float(np.log(1e-3)), help="initial raw theta")
p.add_argument("--freeze-theta", action="store_true", help="do not train theta (theta0 -30: c_2 fixed at ~0)")
p.add_argument("--taus", default="1,2", help="training step sizes in units of dt")
p.add_argument("--fix", default="", help="symbol coefficients held fixed, e.g. '3=-1,2=0' (physical c_n)")
p.add_argument("--rollout", type=int, default=1,
               help="R > 1: multi-step loss. From a shared start frame t, each step size s in "
                    "--taus runs R // s steps of s dt against the frames t + s, t + 2 s, ..., MSE averaged over "
                    "the steps of each path, paths added with equal weight")
p.add_argument("--nt-train", type=int, default=0, help="use only the first NT frames of each training trajectory "
                                                        "0 = all")
p.add_argument("--clip", type=float, default=0.0, help="global gradient-norm clipping; 0 = none")
p.add_argument("--clean", action="store_true",
               help="train and validate on the noise-free trajectories (data/kdv/{train,val}_clean_dt1e-3.npy); "
                    "test data unchanged")
p.add_argument("--latent", type=int, default=0,
               help="M > 0: learnable pointwise encoder/decoder with M latent fields (kdv/latent.py); "
                    "0 = identity (the main configuration)")
p.add_argument("--lat-width", type=int, default=32)
p.add_argument("--lat-depth", type=int, default=1)
p.add_argument("--val-every", type=int, default=1000)
p.add_argument("--method-name", default=None)
p.add_argument("--score-direct", action="store_true",
               help="also score single jumps of k dt (k = 1..10) from frame 9, saved as <method>_direct")
a = p.parse_args()
method = a.method_name or ("enno_phi1" if a.phi1 else "enno")

meta, train, val, test, half_ref = load()
if a.clean:
    train, val = load_clean()
L, N = meta["L"], meta["N"]
dt = meta["out_dt"]["train"]
print(f"train {train.shape} val {val.shape} test {test.shape}", flush=True)

snaps = train[:, ::50].reshape(-1, N)
snaps = snaps[np.random.default_rng(0).permutation(len(snaps))[:256]]
feat_scale = spectral_features(snaps, L, a.rho, a.K).std(axis=(0, 2))
out_scale = float(((train[:, 10:] - train[:, :-10]) / (10 * dt)).std())      # lag 10: less noise-dominated
print("feature scales", np.round(feat_scale, 3), "output scale", round(out_scale, 3), flush=True)

key = jax.random.PRNGKey(a.seed)
key, mk = jax.random.split(key)
model = ENNO(L=L, N=N, d=a.d, M=a.M, rho=a.rho, K=a.K, width=a.width, depth=a.depth, activation=a.act,
             phi1=a.phi1, feat_scale=feat_scale, out_scale=out_scale, zero_out=True, even_param=a.even_param,
             theta0=a.theta0, freeze_theta=a.freeze_theta,
             fixed={int(s.split("=")[0]): float(s.split("=")[1]) for s in a.fix.split(",") if s}, key=mk)
key, lk = jax.random.split(key)
model = latent.wrap(model, vars(a), lk)                 # LatentENNO if --latent > 0
n_params = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
print(f"ENNO params {n_params}", flush=True)

steps = tuple(int(s) for s in a.taus.split(","))
taus = [s * dt for s in steps]
U = jnp.asarray(train[:, :a.nt_train] if a.nt_train else train)        # (B, T, N), ~1 GB for all frames
sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, a.warmup, a.steps)
opt = optax.chain(optax.clip_by_global_norm(a.clip), optax.adam(sched)) if a.clip > 0 else optax.adam(sched)
opt_state = opt.init(eqx.filter(model, eqx.is_array))
R = a.rollout
if R > 1:
    # a step size s that does not divide R runs floor(R / s) steps (e.g. R = 10, s = 3: 3 steps to frame t + 9)
    assert all(s <= R for s in steps) and U.shape[1] > R, (R, steps, U.shape)
    print(f"rollout loss: R = {R}, paths {[(s, R // s) for s in steps]} (step size, n steps), start frames "
          f"0..{U.shape[1] - R - 1}", flush=True)


def _path(m, u0, tau, n):
    return latent.rollout(m, u0, tau, n)                                       # (batch, n, N)


@eqx.filter_jit
def update(model, opt_state, key, U):
    def loss_rollout(m):
        kb, kt = jax.random.split(key)
        b = jax.random.randint(kb, (a.batch,), 0, U.shape[0])
        t = jax.random.randint(kt, (a.batch,), 0, U.shape[1] - R)
        u0 = U[b, t]
        parts = []
        for s, tau in zip(steps, taus):
            n = R // s
            tgt = U[b[:, None], t[:, None] + s * jnp.arange(1, n + 1)[None]]       # (batch, n, N)
            parts.append(jnp.mean((_path(m, u0, tau, n) - tgt) ** 2))
        parts = jnp.stack(parts)
        return parts.sum(), parts

    def loss_fn(m):
        if R > 1:
            return loss_rollout(m)
        tot, parts = 0.0, []
        for s, tau, k in zip(steps, taus, jax.random.split(key, len(steps))):
            kb, kt = jax.random.split(k)
            b = jax.random.randint(kb, (a.batch,), 0, U.shape[0])
            t = jax.random.randint(kt, (a.batch,), 0, U.shape[1] - s)
            pred = jax.vmap(m, in_axes=(0, None))(U[b, t][:, None], tau)[:, 0]
            l = jnp.mean((pred - U[b, t + s]) ** 2)
            parts.append(l)
            tot = tot + l
        return tot, jnp.stack(parts)
    (loss, parts), g = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
    upd, opt_state = opt.update(g, opt_state, eqx.filter(model, eqx.is_array))
    return eqx.apply_updates(model, upd), opt_state, loss, parts


@eqx.filter_jit
def rollout(model, u0, n, tau):
    return latent.rollout(model, u0, tau, n)


def val_error(m):
    pv = np.asarray(rollout(m, jnp.asarray(val[:, S0]), H, dt))
    ref = val[:, S0 + 1:S0 + 1 + H]
    return float(np.mean(np.linalg.norm(pv - ref, axis=-1) / np.linalg.norm(ref, axis=-1)))


best, best_val, best_step = model, np.inf, 0
t0 = time.time()
for it in range(1, a.steps + 1):
    key, sk = jax.random.split(key)
    model, opt_state, loss, parts = update(model, opt_state, sk, U)
    if it % a.val_every == 0 or it == a.steps:
        v = val_error(model)
        if v < best_val:
            best, best_val, best_step = model, v, it
        c = np.asarray(model.coefficients())
        print(f"step {it:6d} loss {float(loss):.3e} per-tau {' '.join(f'{float(x):.2e}' for x in parts)} "
              f"val {v:.4e} c {np.round(c, 4).tolist()} ({time.time() - t0:.0f} s)", flush=True)
train_time = time.time() - t0
model = best
c = np.asarray(model.coefficients())
print(f"selected step {best_step} (val {best_val:.4e}); learned c (g = sum c_n (ik)^n) {c.tolist()}; "
      f"true c_3 = -1, others 0", flush=True)

pred = np.asarray(rollout(model, jnp.asarray(test[:, S0]), H, dt))
half = np.asarray(jax.vmap(model, in_axes=(0, None))(jnp.asarray(test[:, S0])[:, None], 0.5 * dt))[:, 0]

# nonlinear part on clean test states: least squares on [u, u^2, u u_x, u_x^2, u_xx]; true f = -6 u u_x
us = test[:20, ::50].reshape(-1, N)
fv = np.asarray(jax.vmap(model.nonlinear)(jnp.asarray(us)[:, None])).reshape(-1)
raw = spectral_features(us, L, 2, a.K)
uu, ux, uxx = raw[:, 0].reshape(-1), raw[:, 1].reshape(-1), raw[:, 2].reshape(-1)
B = np.stack([np.ones_like(uu), uu, uu**2, uu * ux, ux**2, uxx], -1)
fc, *_ = np.linalg.lstsq(B, fv, rcond=None)
r2 = float(1 - (fv - B @ fc).var() / fv.var())
fit = dict(zip(["1", "u", "u^2", "u*u_x", "u_x^2", "u_xx"], [float(x) for x in fc]))
print("f fit:", {k: round(v, 4) for k, v in fit.items()}, "R2", round(r2, 5), "(true: u*u_x -6)", flush=True)

d = score(method, a.seed, pred, half, test, half_ref,
          dict(params=int(n_params), train_time_s=round(train_time, 1), selected_step=best_step, val=best_val,
               learned_c=c.tolist(), f_fit=fit, f_fit_R2=r2, config=vars(a)))
eqx.tree_serialise_leaves(os.path.join(d, "model.eqx"), model)

if a.score_direct:      # one jump of k dt from frame 9 for k = 1..10 (as OSG-FNO "direct") -> <method>_direct_s<seed>
    u0 = jnp.asarray(test[:, S0])
    direct = np.stack([np.asarray(jax.vmap(model, in_axes=(0, None))(u0[:, None], k * dt))[:, 0]
                       for k in range(1, H + 1)], 1)
    score(method + "_direct", a.seed, direct, half, test, half_ref,
          dict(params=int(n_params), selected_step=best_step, val=best_val, inference="direct", config=vars(a)))
