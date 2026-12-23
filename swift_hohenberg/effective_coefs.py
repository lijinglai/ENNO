"""SH-2d: effective coefficients of the ENNO models (as kdv/effective_coefs.py for KdV), on the CPU.

For each noise level and seed, the model results/sh2d_main/enno_<tag>_s<seed>/model.eqx is rebuilt exactly as in
train_enno.py (same noisy training data -> same feature/output scales). f is evaluated where the model uses it, on the
linearly propagated states v = exp(dt g) u (u = clean test frames 9, 19, ..., 109), and fitted by least squares on
    [1, v, v_x, v_y, v_xx, v_yy, v_xy, v^2, v^3, v Lap v, |grad v|^2]       (x = array axis 0, y = axis 1).
In the convention g = sum c_n (ik)^n (c_n multiplies the derivative of multi-index n), a term a_n d^n v in f adds to
c_n, so the effective linear coefficients are c_00 + a_v, c_20 + a_vxx, c_02 + a_vyy, c_11 + a_vxy, c_10 + a_vx,
c_01 + a_vy; the quartic coefficients come from g alone (f only sees derivatives up to order 2).
Truth: u_t = (r - 1) u - 2 Lap u - Lap^2 u + u^2 - u^3, r = 0.7: c_00 = -0.3, c_20 = c_02 = -2, c_40 = c_04 = -1,
c_22 = -2, u^2: +1, u^3: -1.
Also: relative L2 error of the model's vector field F^-1[g F u] + f(Phi[u]) against the true right-hand side.
E-WSINDy: its identified coefficients from results/sh2d_main/ewsindy_<tag>_s<seed>/summary.json.

    export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu; source env_jax.sh && python swift_hohenberg/effective_coefs.py
Output: printed tables and results/sh2d_main/effective_coefs.json
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import equinox as eqx  # noqa: E402
import jax
import jax.numpy as jnp
import numpy as np

from enno import ENNOnd
from enno.model_nd import spectral_features_nd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "sh2d_main")
meta = json.load(open(os.path.join(ROOT, "data", "sh2d", "meta.json")))
L, N, dt, r = meta["domain_extent"], meta["num_points"], meta["dt"], meta["reactivity"]
train_clean = np.load(os.path.join(ROOT, "data", "sh2d", "train.npy"))           # (50, 51, N, N)
test = np.load(os.path.join(ROOT, "data", "sh2d", "test.npy"), mmap_mode="r")
U = np.asarray(test[:, 9:110:10]).reshape(-1, N, N).astype(np.float32)            # 330 clean states
SEEDS = [0, 1, 2, 3, 4]
NAMES = ["1", "v", "v_x", "v_y", "v_xx", "v_yy", "v_xy", "v^2", "v^3", "v Lap v", "|grad v|^2"]
TRUE = {"c_00": r - 1.0, "c_20": -2.0, "c_02": -2.0, "c_11": 0.0, "c_10": 0.0, "c_01": 0.0, "c_40": -1.0,
        "c_04": -1.0, "c_22": -2.0, "v^2": 1.0, "v^3": -1.0}

kx = 2 * np.pi * np.fft.fftfreq(N, d=L / N)[:, None]
ky = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)[None, :]
lap = -(kx**2 + ky**2)


def spec(a, mult):
    return np.fft.irfft2(mult * np.fft.rfft2(a), s=(N, N))


def true_rhs(u):
    lin = spec(u, (r - 1.0) - 2.0 * lap - lap**2)
    return lin + u**2 - u**3


def add_noise(clean, level):                      # as train_enno.py (default_rng(1234), x each trajectory's std)
    rng = np.random.default_rng(1234)
    noisy = clean.copy()
    for i in range(noisy.shape[0]):
        noisy[i] += (rng.standard_normal(noisy[i].shape) * level * noisy[i].std()).astype(noisy.dtype)
    return noisy


def build(noise, seed):
    train = add_noise(train_clean, noise)
    snaps = train.reshape(-1, N, N)
    snaps = snaps[np.random.default_rng(0).permutation(len(snaps))[:256]]
    feat = spectral_features_nd(snaps, L, 2, None)
    feat_scale = feat.std(axis=(0, 2, 3))
    out_scale = float(((train[:, 1:] - train[:, :-1]) / dt).std())
    sk = ENNOnd(L=L, N=N, n_dims=2, d=4, M=2, rho=2, K=None, width=29, depth=3, activation="silu", phi1=True,
                sos=True, feat_scale=feat_scale, out_scale=out_scale, zero_out=False, key=jax.random.PRNGKey(0))
    tag = f"noise{100 * noise:g}"
    return eqx.tree_deserialise_leaves(os.path.join(RES, f"enno_{tag}_s{seed}", "model.eqx"), sk)


def rel(a, b):
    return float(np.mean(np.linalg.norm((a - b).reshape(len(a), -1), axis=1) / np.linalg.norm(b.reshape(len(b), -1), axis=1)))


rhs_true = np.stack([true_rhs(u) for u in U.astype(np.float64)])
out = {}
for noise in [0.05, 0.2]:
    tag = f"noise{100 * noise:g}"
    rows = []
    for seed in SEEDS:
        model = build(noise, seed)
        ks, mask = model.grids()
        g = np.asarray(model.symbol(ks))
        maskn = np.asarray(mask)
        uh = np.fft.rfft2(U) * maskn
        v = np.fft.irfft2(np.exp(dt * g) * uh, s=(N, N)).astype(np.float32)
        nonlin = eqx.filter_jit(jax.vmap(model.nonlinear))
        fv = np.concatenate([np.asarray(nonlin(jnp.asarray(v[i:i + 30])[:, None])) for i in range(0, len(v), 30)])
        raw = spectral_features_nd(v.astype(np.float64), L, 2, None)        # v, v_y, v_x, v_yy, v_xy, v_xx
        vv, vy, vx, vyy, vxy, vxx = (raw[:, j] for j in range(6))
        cols = [np.ones_like(vv), vv, vx, vy, vxx, vyy, vxy, vv**2, vv**3, vv * (vxx + vyy), vx**2 + vy**2]
        pick = np.random.default_rng(0).choice(vv.size, 400_000, replace=False)
        B = np.stack([c.reshape(-1)[pick] for c in cols], 1)
        y = fv.reshape(-1)[pick]
        coef, *_ = np.linalg.lstsq(B, y, rcond=None)
        r2 = float(1 - (y - B @ coef).var() / y.var())
        Bs = B[:, 1:] / B[:, 1:].std(0)
        corr = np.corrcoef(Bs.T)
        cond = float(np.linalg.cond(np.c_[np.ones(len(Bs)), Bs]))
        fit = dict(zip(NAMES, coef.tolist()))
        c = model.coefficients()
        eff = {"c_00": c["00"] + fit["v"], "c_20": c["20"] + fit["v_xx"], "c_02": c["02"] + fit["v_yy"],
               "c_11": c["11"] + fit["v_xy"], "c_10": c["10"] + fit["v_x"], "c_01": c["01"] + fit["v_y"],
               "c_40": c["40"], "c_04": c["04"], "c_22": c["22"], "v^2": fit["v^2"], "v^3": fit["v^3"]}
        # model vector field (tau -> 0 of the one-step map) on the clean states
        # both restricted to the retained modes |m| <= K (the true -Lap^2 u amplifies the unresolved high modes)
        lin = np.fft.irfft2(g * np.fft.rfft2(U) * maskn, s=(N, N))
        fu = np.concatenate([np.asarray(nonlin(jnp.asarray(U[i:i + 30])[:, None])) for i in range(0, len(U), 30)])
        rhs_model = lin + np.fft.irfft2(np.fft.rfft2(fu) * maskn, s=(N, N))
        rhs_true_k = np.fft.irfft2(np.fft.rfft2(rhs_true) * maskn, s=(N, N))
        rows.append(dict(seed=seed, g={k: c[k] for k in ["00", "20", "02", "11", "40", "22", "04"]}, fit=fit, r2=r2,
                         cond=cond, eff=eff, rhs_rel=rel(rhs_model, rhs_true_k),
                         rhs_rel_lin=rel(lin, np.fft.irfft2(np.fft.rfft2(U) * maskn * ((r - 1.0) - 2.0 * lap - lap**2),
                                                            s=(N, N))),
                         corr_v_v2=float(corr[0, 6]), corr_v_v3=float(corr[0, 7]), corr_v2_v3=float(corr[6, 7])))
        print(f"{tag} seed {seed}: R2 {r2:.4f} cond {cond:.1f} corr(v,v^3) {corr[0, 7]:.3f} "
              f"RHS rel err {100 * rows[-1]['rhs_rel']:.2f}%", flush=True)
    out[tag] = rows
    ms = lambda xs: f"{statistics.mean(xs):+.4f} +- {statistics.stdev(xs):.4f}"
    print(f"\n=== ENNO {tag}: g only / g + linear part of f (effective) / truth")
    for k in ["c_00", "c_20", "c_02", "c_11", "c_10", "c_01", "c_40", "c_04", "c_22", "v^2", "v^3"]:
        gk = k[2:] if k.startswith("c_") else None
        gonly = ms([rw["g"][gk] for rw in rows]) if gk in rows[0]["g"] else "        -        "
        print(f"  {k:5s} g {gonly:>18s}   eff {ms([rw['eff'][k] for rw in rows]):>18s}   truth {TRUE[k]:+.2f}")
    print(f"  other f terms: " + ", ".join(f"{nm} {ms([rw['fit'][nm] for rw in rows])}"
                                         for nm in ["1", "v Lap v", "|grad v|^2"]))
    print(f"  R2 {ms([rw['r2'] for rw in rows])}  RHS rel err % (|m|<=K) {ms([100 * rw['rhs_rel'] for rw in rows])}"
          f"  g-only vs true linear part % {ms([100 * rw['rhs_rel_lin'] for rw in rows])}")

    # E-WSINDy (identified PDE)
    ews = []
    for seed in SEEDS:
        d = json.load(open(os.path.join(RES, f"ewsindy_{tag}_s{seed}", "summary.json")))
        d = d.get("summary", d)
        ews.append(d["identified"])
    get = lambda nm: [e.get(nm, 0.0) for e in ews]
    print(f"=== E-WSINDy {tag}")
    for k, nm in [("c_00", "u"), ("c_20", "D_x^2(u)"), ("c_02", "D_y^2(u)"), ("c_40", "D_x^4(u)"),
                  ("c_04", "D_y^4(u)"), ("c_22", "D_x^2D_y^2(u)"), ("v^2", "u^2"), ("v^3", "u^3")]:
        print(f"  {k:5s} {ms(get(nm)):>18s}   truth {TRUE[k]:+.2f}")
    out[f"ewsindy_{tag}"] = ews
json.dump(out, open(os.path.join(RES, "effective_coefs.json"), "w"), indent=1)
