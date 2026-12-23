"""KdV: prediction error of ENNO against the horizon T = 0.1 tau, 0.2 tau, ..., 10 tau, in two ways:
  direct   one step of length T;
  rollout  floor(T / tau) steps of length tau, then one step of the remainder.
Models trained on {tau} and on {tau, 2 tau}, five seeds each. The reference frames (every 1e-4) come from the solver,
nothing is interpolated.

Input : data/kdv/test_t0.009_dt1e-4.npy, (200, 101, 128), clean test trajectories at t = 0.009, 0.0091, ..., 0.019
        results/kdv/enno_roll10_{t1,t12}_nt50_w32d3_silu_s*/
Output: results/analysis/step_sweep_kdv.npz: ratio (T / tau), horizon (T),
        error_percent (protocol, training steps, seed, horizon, trajectory), per_seed_mean_percent (mean over
        trajectories). Protocols: direct, rollout; training steps: {tau}, {tau, 2 tau}.

    source env_jax.sh && python analysis/step_sweep_kdv.py
"""
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from models import KDV_RUN, OUT, ROOT, load_kdv

raw = np.load(os.path.join(ROOT, "data", "kdv", "test_t0.009_dt1e-4.npy"))
assert raw.shape == (200, 101, 128), raw.shape
ratios = np.arange(1, 101) / 10
horizons = np.arange(1, 101) * 1e-4
u0 = jnp.asarray(raw[:, 0], jnp.float32)
ref = np.transpose(raw[:, 1:], (1, 0, 2)).astype(np.float64)
refnorm = np.linalg.norm(ref, axis=-1)


@eqx.filter_jit
def advance(model, u, dt):
    return jax.vmap(model, in_axes=(0, None))(u[:, None, :], dt)[:, 0, :]


def error(pred, j):
    return 100 * np.linalg.norm(np.asarray(pred).astype(np.float64) - ref[j], axis=-1) / refnorm[j]


errors = np.empty((2, 2, 5, 100, 200))
for group, steps in enumerate(("t1", "t12")):
    for seed in range(5):
        model, _ = load_kdv(KDV_RUN.format(steps=steps, seed=seed))
        for j in range(100):
            errors[0, group, seed, j] = error(advance(model, u0, jnp.asarray((j + 1) * 1e-4, jnp.float32)), j)
        state = u0
        for whole in range(10):
            for tenth in range(1, 11):                       # every fraction starts from the same full-step state
                pred = advance(model, state, jnp.asarray(tenth * 1e-4, jnp.float32))
                errors[1, group, seed, 10 * whole + tenth - 1] = error(pred, 10 * whole + tenth - 1)
            state = pred
        print(steps, "seed", seed, "T/tau = 0.5, 1, 1.5, 10: direct",
              errors[0, group, seed][[4, 9, 14, 99]].mean(-1).round(3), "rollout",
              errors[1, group, seed][[4, 9, 14, 99]].mean(-1).round(3), flush=True)
os.makedirs(OUT, exist_ok=True)
np.savez_compressed(os.path.join(OUT, "step_sweep_kdv.npz"), ratio=ratios, horizon=horizons, error_percent=errors,
                    per_seed_mean_percent=errors.mean(-1))
