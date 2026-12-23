"""Swift-Hohenberg: prediction error of ENNO against the horizon T = 0.1 tau, ..., 10 tau (tau = 0.1), as
step_sweep_kdv.py: one direct step of length T, or full steps of length tau and one step of the remainder. Models
trained at 5% noise on {tau} (results/sh2d_ablation/enno_t1_s*) and on {tau, 2 tau} (results/sh2d_main/enno_noise5_s*).

The reference is computed here with the APEBench solver from the clean test states at frame 9 (output step 0.01, 5
substeps each); the same run with 10 substeps shows its accuracy.

Output: results/analysis/step_sweep_sh.npz (arrays as in step_sweep_kdv.npz; 30 test trajectories).

    source env_jax.sh && python analysis/step_sweep_sh.py
"""
import json
import os

import apebench
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from models import OUT, ROOT, load_sh

meta = json.load(open(os.path.join(ROOT, "data", "sh2d", "meta.json")))
L, N, TAU = meta["domain_extent"], meta["num_points"], meta["dt"]
u0 = np.array(np.load(os.path.join(ROOT, "data", "sh2d", "test.npy"), mmap_mode="r")[:, 9], dtype=np.float32)


def rel_percent(pred, ref):
    p, r = np.asarray(pred, np.float64).reshape(len(ref), -1), np.asarray(ref, np.float64).reshape(len(ref), -1)
    return 100 * np.linalg.norm(p - r, axis=1) / np.linalg.norm(r, axis=1)


def reference(substeps):
    scene = apebench.scenarios.scenario_dict["phy_sh"](
        num_spatial_dims=2, num_points=N, domain_extent=L, reactivity=meta["reactivity"],
        critical_number=meta["critical_number"], polynomial_coefficients=tuple(meta["polynomial_coefficients"]),
        dt=0.01, num_substeps=substeps)
    step = jax.jit(jax.vmap(scene.get_ref_stepper()))
    u, path = jnp.asarray(u0[:, None]), np.empty((100, len(u0), N, N), np.float32)
    for j in range(100):
        u = step(u)
        path[j] = np.asarray(u[:, 0])
    assert np.isfinite(path).all()
    return path


ref = reference(5)
fine = reference(10)
print("largest difference between the references with 5 and 10 substeps (%):",
      max(rel_percent(ref[j], fine[j]).max() for j in range(100)), flush=True)
del fine


@eqx.filter_jit
def infer(model, states, step):
    return jax.vmap(model, in_axes=(0, None))(states, step)


errors = np.empty((2, 2, 5, 100, len(u0)))
for group, run in enumerate(("sh2d_ablation/enno_t1_s{}", "sh2d_main/enno_noise5_s{}")):
    for seed in range(5):
        model, _ = load_sh(os.path.join(ROOT, "results", run.format(seed)), L, N)
        states = [jnp.asarray(u0[:, None])]
        for _ in range(10):
            states.append(infer(model, states[-1], jnp.asarray(TAU, jnp.float32)))
        for j in range(1, 101):
            n, r = divmod(j, 10)
            direct = infer(model, states[0], jnp.asarray(j * 0.01, jnp.float32))
            rollout = states[n] if r == 0 else infer(model, states[n], jnp.asarray(r * 0.01, jnp.float32))
            errors[0, group, seed, j - 1] = rel_percent(direct[:, 0], ref[j - 1])
            errors[1, group, seed, j - 1] = rel_percent(rollout[:, 0], ref[j - 1])
        print(run.format(seed), "T/tau = 0.5, 1, 1.5, 10: direct", errors[0, group, seed][[4, 9, 14, 99]].mean(-1).round(3),
              "rollout", errors[1, group, seed][[4, 9, 14, 99]].mean(-1).round(3), flush=True)
os.makedirs(OUT, exist_ok=True)
np.savez_compressed(os.path.join(OUT, "step_sweep_sh.npz"), ratio=np.arange(1, 101) / 10, horizon=np.arange(1, 101) * 0.01,
                    error_percent=errors, per_seed_mean_percent=errors.mean(-1))
