"""Effective linear coefficients of the KdV ENNO models: the symbol coefficients c_n of g plus the linear part of f.

For each seed, f is evaluated where the model uses it, on the linearly propagated states v = exp(tau g) u
(tau = dt, u = clean test frames 9, 19, ..., 109 of all 200 test trajectories), and fitted by least squares on
    [1, v, v_x, v_xx, v^2, v v_x, v_x^2, v v_xx].
In the convention g(k) = sum c_n (ik)^n (c_n multiplies d^n/dx^n), a term a_n d^n v in f adds to c_n, so
    c_0^eff = c_0 + a_v,  c_1^eff = c_1 + a_vx,  c_2^eff = c_2 + a_vxx,  c_3^eff = c_3,
and the coefficient of v v_x is compared with the true -6 (u_t = -6 u u_x - u_xxx).

    source env_jax.sh && python kdv/effective_coefs.py [--method M] [--seeds 0,1,2,3,4]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kdv.common import RESULTS, S0, load  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--method", default="enno_roll10_t12_nt50_w32d3_silu")
p.add_argument("--seeds", default="0,1,2,3,4")
a = p.parse_args()

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from enno import ENNO, spectral_features  # noqa: E402

meta, train, _, test, _ = load()
L, N, dt = meta["L"], meta["N"], meta["out_dt"]["train"]
U = test[:, S0:S0 + 101:10].reshape(-1, N).astype(np.float32)          # clean test states
NAMES = ["1", "v", "v_x", "v_xx", "v^2", "v v_x", "v_x^2", "v v_xx"]


def build(s):                                     # as kdv/eval_t32.py enno_fns
    d = os.path.join(RESULTS, f"{a.method}_s{s}")
    c = json.load(open(os.path.join(d, "summary.json")))["config"]
    snaps = train[:, ::50].reshape(-1, N)
    snaps = snaps[np.random.default_rng(0).permutation(len(snaps))[:256]]
    feat_scale = spectral_features(snaps, L, c["rho"], c["K"]).std(axis=(0, 2))
    out_scale = float(((train[:, 10:] - train[:, :-10]) / (10 * dt)).std())
    sk = ENNO(L=L, N=N, d=c["d"], M=c["M"], rho=c["rho"], K=c["K"], width=c["width"], depth=c["depth"],
              activation=c["act"], phi1=c["phi1"], feat_scale=feat_scale, out_scale=out_scale, zero_out=True,
              even_param=c["even_param"], theta0=c["theta0"], freeze_theta=c["freeze_theta"],
              fixed={int(x.split("=")[0]): float(x.split("=")[1]) for x in c["fix"].split(",") if x},
              key=jax.random.PRNGKey(0))
    return eqx.tree_deserialise_leaves(os.path.join(d, "model.eqx"), sk)


rows = []
for s in [int(x) for x in a.seeds.split(",")]:
    model = build(s)
    k, mask = model.wavenumbers()
    g = model.symbol(k)
    v = np.asarray(jax.vmap(lambda u: jnp.fft.irfft(jnp.exp(dt * g) * jnp.fft.rfft(u) * mask, n=N))(jnp.asarray(U)))
    fv = np.asarray(jax.vmap(model.nonlinear)(jnp.asarray(v)[:, None])).reshape(-1)
    raw = spectral_features(v, L, 2, model.K)                               # (n, 3, N): v, v_x, v_xx
    vv, vx, vxx = (raw[:, j].reshape(-1) for j in range(3))
    B = np.stack([np.ones_like(vv), vv, vx, vxx, vv**2, vv * vx, vx**2, vv * vxx], -1)
    coef, *_ = np.linalg.lstsq(B, fv, rcond=None)
    r2 = float(1 - (fv - B @ coef).var() / fv.var())
    cond = float(np.linalg.cond(B / B.std(0).clip(1e-12)))
    c = np.asarray(model.coefficients(), float)
    fit = dict(zip(NAMES, coef.tolist()))
    eff = [c[0] + fit["v"], c[1] + fit["v_x"], c[2] + fit["v_xx"], c[3]]
    rows.append(dict(seed=s, c=c.tolist(), fit=fit, r2=r2, cond=cond, eff=eff))
    print(f"seed {s}: g c = {np.round(c, 4).tolist()}  f fit {({k_: round(v_, 4) for k_, v_ in fit.items()})}  "
          f"R2 {r2:.4f}  cond {cond:.1f}", flush=True)
    print(f"        effective c = {np.round(eff, 4).tolist()}   (true [0, 0, 0, -1]),  v v_x {fit['v v_x']:.4f} "
          f"(true -6)", flush=True)


def ms(x):
    x = np.asarray(x, float)
    return f"{x.mean():+.4f} +- {x.std(ddof=1) if len(x) > 1 else 0:.4f}"


print("\nMEAN over seeds")
for n in range(4):
    print(f"  c_{n}: g {ms([r['c'][n] for r in rows])}   effective {ms([r['eff'][n] for r in rows])}")
for nm in NAMES:
    print(f"  f[{nm}]: {ms([r['fit'][nm] for r in rows])}")
print(f"  R2 {ms([r['r2'] for r in rows])}")
json.dump(dict(method=a.method, rows=rows), open(os.path.join(RESULTS, f"effective_coefs_{a.method}.json"), "w"),
          indent=1)
