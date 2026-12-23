"""Reference solutions on fine grids for the spatial-resolution test (float64).

The initial state of every test trajectory (frame 0 on the training grid) is interpolated trigonometrically to the
fine grid and solved again there:
  kdv  512 points, u_t + 6 u u_x + u_xxx = 0, integrating-factor RK4, 2/3 de-aliasing; checked with half the step
  sh   320 x 320, APEBench's reference stepper of phy_sh with num_points = 320, otherwise its default settings
Saved: context = frames 0..9, targets = frames 10, 19, 109. Printed checks: difference to the stored test data on the
training grid, and the energy above the Nyquist index of the coarsest and of the training grid.

    source env_jax.sh && python resolution/make_ref.py --case kdv
"""
import argparse
import json
import os
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resolution.grids import CASES, REF, ROOT, S0, TARGETS, rel_l2, sample, upsample  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--case", choices=["kdv", "sh"], required=True)
a = p.parse_args()
c = CASES[a.case]
nd, N, n = c["nd"], c["native"], c["fine"]
frames = list(range(S0 + 1)) + [S0 + t for t in TARGETS]
last = frames[-1]


def kdv_solve(u0, dt_out, nsub):
    L = 10.0
    m = jnp.arange(n // 2 + 1)
    k = 2 * jnp.pi * m / L
    keep = m <= n // 3
    h = dt_out / nsub
    E, E2 = jnp.exp(1j * k**3 * h / 2), jnp.exp(1j * k**3 * h)
    f = lambda vh: -3j * k * jnp.fft.rfft(jnp.fft.irfft(vh * keep, n=n) ** 2) * keep

    def step(v, _):
        k1 = f(v)
        k2 = f(E * (v + 0.5 * h * k1))
        k3 = f(E * v + 0.5 * h * k2)
        k4 = f(E2 * v + h * E * k3)
        return E2 * v + h / 6 * (E2 * k1 + 2 * E * (k2 + k3) + k4), None

    def frame(v, _):
        v = jax.lax.scan(step, v, None, length=nsub)[0]
        return v, jnp.fft.irfft(v, n=n)

    v0 = jnp.fft.rfft(u0)
    out = jax.jit(lambda v: jax.lax.scan(frame, v, None, length=last)[1])(v0)
    return np.concatenate([np.asarray(u0)[None], np.asarray(out)]).transpose(1, 0, 2)


info = {}
if a.case == "kdv":
    test = np.load(os.path.join(ROOT, "data", "kdv", "test_dt5e-4.npy"), mmap_mode="r")
    stored = np.asarray(test[:, [2 * f for f in frames]], np.float64)                 # frames every 1e-3
    u0 = jnp.asarray(upsample(stored[:, 0], n, nd))
    sol = kdv_solve(u0, 1e-3, 40)
    half = kdv_solve(u0, 1e-3, 80)
    info["step_halving_rel_l2_percent_t100"] = rel_l2(sol[:, last], half[:, last], nd)
    ref = half[:, frames]
else:
    import apebench
    test = np.load(os.path.join(ROOT, "data", "sh2d", "test.npy"), mmap_mode="r")
    stored = np.asarray(test[:, frames], np.float64)
    scene = apebench.scenarios.scenario_dict["phy_sh"](num_spatial_dims=2, num_points=n)
    step = jax.jit(jax.vmap(scene.get_ref_stepper()))
    u = jnp.asarray(upsample(stored[:, 0], n, nd))[:, None]
    keep = {0: np.asarray(u[:, 0])}
    for f in range(1, last + 1):
        u = step(u)
        if f in frames:
            keep[f] = np.asarray(u[:, 0])
    ref = np.stack([keep[f] for f in frames], 1)
assert np.isfinite(ref).all() and ref.dtype == np.float64, ref.dtype

for name, f in (("t0", S0), ("t1", S0 + 1), ("t10", S0 + 10), ("t100", S0 + 100)):
    i = frames.index(f)
    info[f"vs_stored_percent_{name}"] = rel_l2(sample(ref[:, i], N, nd), stored[:, i], nd)
axes = tuple(range(-nd, 0))
m = np.abs(np.fft.fftfreq(n, 1 / n))
big = m if nd == 1 else np.maximum(m[:, None], m[None, :])
sp = np.abs(np.fft.fftn(ref[:, S0:], axes=axes)) ** 2
for g in (c["grids"][0], N):
    frac = np.sqrt((sp * (big >= g // 2)).sum(axes) / sp.sum(axes))
    info[f"max_rel_norm_above_nyquist_of_{g}"] = float(frac.max())
os.makedirs(REF, exist_ok=True)
np.savez(os.path.join(REF, f"{a.case}_ref.npz"), context=ref[:, :S0 + 1], targets=ref[:, S0 + 1:])
json.dump(info, open(os.path.join(REF, f"{a.case}_ref.json"), "w"), indent=1)
print(a.case, ref.shape, json.dumps(info, indent=1), flush=True)
