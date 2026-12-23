"""KdV: right-hand side recovered from the trained ENNO models (supplement, "Model reconstruction").

f is evaluated on the linearly propagated states v = exp(tau A) u, u = clean test frames 9, 19, ..., 109 of the 200 test
trajectories (2200 states), and fitted by least squares on [1, v, v_x, v_xx, v^2, v v_x, v_x^2, v v_xx]. The linear part
of the fit is added to the symbol coefficients (effective coefficients). Vector fields are compared with
-6 u u_x - u_xxx on the states u themselves. The transport term (a + b u) u_x is also written as
alpha u_x + beta (u - u*) u_x with u* = <u u_x^2> / <u_x^2>, so that the two terms are orthogonal.
Models trained on {tau}, {tau, 2 tau}, {tau, 5 tau}, {tau, 2 tau, 5 tau}; E-WSINDy: its identified equation.

Output: results/analysis/reconstruction_kdv.json: records (one per model), summary (mean and sample standard deviation
over the seeds), ewsindy, ewsindy_summary. Relative errors in percent.

    source env_jax.sh && python analysis/reconstruction_kdv.py
"""
import json
import os
import re

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from models import KDV_RUN, OUT, ROOT, load_kdv
from enno import spectral_features

NAMES = ["1", "u", "u_x", "u_xx", "u^2", "u u_x", "u_x^2", "u u_xx"]
TAU, N = 1e-3, 128


def rel(a, b):
    return 100 * float(np.mean(np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)))


def globrel(a, b):
    return 100 * float(np.linalg.norm(a - b) / np.linalg.norm(b))


def library(v, K=64):
    vv, vx, vxx = (spectral_features(v, 10.0, 2, K)[:, j].reshape(-1) for j in range(3))
    return np.stack([np.ones_like(vv), vv, vx, vxx, vv**2, vv * vx, vx**2, vv * vxx], -1)


@eqx.filter_jit
def eval_f(model, x):
    return jax.vmap(model.nonlinear)(x[:, None])


@eqx.filter_jit
def propagate(model, u):
    k, mask = model.wavenumbers()
    return jnp.fft.irfft(jnp.exp(TAU * model.symbol(k)) * jnp.fft.rfft(u) * mask, n=N)


def stats(rows):
    a = np.asarray(rows, float)
    return dict(mean=a.mean(0).tolist(), sample_std=a.std(0, ddof=1).tolist())


fine = np.load(os.path.join(ROOT, "data", "kdv", "test_dt5e-4.npy"), mmap_mode="r")
U = np.asarray(fine[:, 18:219:20], np.float64).reshape(-1, N)
U32 = jnp.asarray(U, jnp.float32)
k = 2 * np.pi * np.fft.rfftfreq(N, d=10 / N)
D = lambda v, n: np.fft.irfft((1j * k) ** n * np.fft.rfft(v, axis=-1), n=N, axis=-1)
ux = D(U, 1)
transport_true = -6 * U * ux
rhs_true = transport_true - D(U, 3)
BU = library(U)
ustar = float((U * ux**2).sum() / (ux**2).sum())

records = []
for group, part in (("1", "t1"), ("1,2", "t12"), ("1,5", "t15"), ("1,2,5", "t125")):
    for seed in range(5):
        m, summary = load_kdv(KDV_RUN.format(steps=part, seed=seed))
        assert summary["config"]["taus"] == group
        c = np.asarray(m.coefficients(), float)
        V = np.asarray(propagate(m, U32))
        B, fv = library(V, m.K), np.asarray(eval_f(m, jnp.asarray(V))).reshape(-1).astype(float)
        b = np.linalg.lstsq(B, fv, rcond=None)[0]
        eff = c.copy()
        eff[:3] += b[1:4]
        fU = np.asarray(eval_f(m, U32)).astype(float).reshape(U.shape)
        kk, mask = m.wavenumbers()
        linear = np.fft.irfft(np.asarray(m.symbol(kk)) * np.fft.rfft(U, axis=-1) * np.asarray(mask), n=N, axis=-1)
        metrics = dict(
            f_fit_relative_l2=globrel(B @ b, fv), f_fit_r2=float(1 - (fv - B @ b).var() / fv.var()),
            rhs_error=rel(linear + fU, rhs_true), polynomial_rhs_error=rel((BU @ b).reshape(U.shape) + linear, rhs_true),
            transport_error=rel((eff[1] + b[5] * U) * ux, transport_true),
            nonlinear_after_affine_removal_error=rel(fU - (BU[:, :4] @ b[:4]).reshape(U.shape), transport_true),
            fitted_nonlinear_error=rel((BU[:, 4:] @ b[4:]).reshape(U.shape), transport_true))
        records.append(dict(training_steps=group, seed=seed, raw_g=c.tolist(), fit_f=dict(zip(NAMES, b.tolist())),
                            effective_g=eff.tolist(), alpha=float(eff[1] + b[5] * ustar), beta=float(b[5]),
                            metrics=metrics))
        print(group, seed, "effective", np.round(eff, 4), "beta", round(b[5], 4), "rhs %", round(metrics["rhs_error"], 3),
              flush=True)

ewsindy = []
for seed in range(5):
    f = os.path.join(ROOT, "results", "kdv", f"ewsindy_nt50_traj2030_nodealias_s{seed}", "summary.json")
    terms, rhs = json.load(open(f))["identified"], np.zeros_like(U)
    for name, c in terms.items():
        if name == "1":
            rhs += c
            continue
        mt = re.fullmatch(r"(?:D_x(?:\^(\d+))?\()?u(?:\^(\d+))?\)?", name)
        n = int(mt.group(1) or 1) if name.startswith("D_x") else 0
        rhs += c * D(U ** int(mt.group(2) or 1), n)
    a, b = terms.get("D_x(u)", 0.0), 2 * terms.get("D_x(u^2)", 0.0)
    ewsindy.append(dict(seed=seed, identified=terms, a=a, beta=b, alpha=a + b * ustar, rhs_error=rel(rhs, rhs_true),
                        transport_error=rel((a + b * U) * ux, transport_true)))

summary = {}
for group in ("1", "1,2", "1,5", "1,2,5"):
    rs = [r for r in records if r["training_steps"] == group]
    summary[group] = {key: stats([r[key] for r in rs]) for key in ("raw_g", "effective_g", "alpha", "beta")}
    summary[group]["fit_f"] = {n: stats([r["fit_f"][n] for r in rs]) for n in NAMES}
    summary[group]["metrics"] = {n: stats([r["metrics"][n] for r in rs]) for n in records[0]["metrics"]}
os.makedirs(OUT, exist_ok=True)
json.dump(dict(ustar=ustar, library=NAMES, records=records, summary=summary, ewsindy=ewsindy,
               ewsindy_summary={n: stats([r[n] for r in ewsindy]) for n in
                                ("a", "alpha", "beta", "rhs_error", "transport_error")}),
          open(os.path.join(OUT, "reconstruction_kdv.json"), "w"), indent=1)
