"""Swift-Hohenberg: right-hand side recovered from the trained ENNO models (supplement, "Model reconstruction").

f is evaluated on v = exp(dt A) P_K u, u = clean test frames 9, 19, ..., 109 of the 30 test trajectories (330 states), and
fitted by least squares at 400,000 random grid points on
    [1, v, v_x, v_y, v_xx, v_yy, v_xy, v^2, v^3, v Lap v, |grad v|^2]        (x = array axis 0, y = array axis 1);
400,000 other points are held out. The linear part of the fit is added to the symbol coefficients. Vector fields are
compared with -0.3 w - 2 Lap w - Lap^2 w + w^2 - w^3 on w = P_K u, projected on the retained modes.
Models: 5% and 20% noise trained on {tau, 2 tau}, and 5% noise trained on {tau}.

Output: results/analysis/reconstruction_sh.json, one row per model. Relative errors as fractions.

    source env_jax.sh && python analysis/reconstruction_sh.py
"""
import json
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from models import OUT, ROOT, load_sh
from enno.model_nd import spectral_features_nd

meta = json.load(open(os.path.join(ROOT, "data", "sh2d", "meta.json")))
L, N, dt, r = meta["domain_extent"], meta["num_points"], meta["dt"], meta["reactivity"]
test = np.load(os.path.join(ROOT, "data", "sh2d", "test.npy"), mmap_mode="r")
U = np.asarray(test[:, 9:110:10]).reshape(-1, N, N).astype(np.float32)
NAMES = ["1", "v", "v_x", "v_y", "v_xx", "v_yy", "v_xy", "v^2", "v^3", "v Lap v", "|grad v|^2"]
LINEAR = {"00": "v", "10": "v_x", "01": "v_y", "20": "v_xx", "02": "v_yy", "11": "v_xy"}
kx = 2 * np.pi * np.fft.fftfreq(N, d=L / N)[:, None]
ky = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)[None, :]
lap = -(kx * kx + ky * ky)
gtrue = (r - 1) - 2 * lap - lap * lap
pick = np.random.default_rng(0).choice(U.size, 400_000, replace=False)
held = np.random.default_rng(1).choice(U.size, 500_000, replace=False)
held = held[~np.isin(held, pick)][:400_000]


def spec(x, mult):
    return np.fft.irfft2(np.fft.rfft2(x) * mult, s=(N, N))


def rel2(x, y):
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def mean_rel(x, y):
    return float(np.mean(np.linalg.norm((x - y).reshape(len(y), -1), axis=1) / np.linalg.norm(y.reshape(len(y), -1), axis=1)))


@eqx.filter_jit
def evaluate(model, x):
    return jax.vmap(model.nonlinear)(x[:, None])


def eval_f(model, x):
    return np.concatenate([np.asarray(evaluate(model, jnp.asarray(x[i:i + 10]))) for i in range(0, len(x), 10)]
                          ).reshape(len(x), N, N)


def library(raw, idx=slice(None)):
    vv, vy, vx, vyy, vxy, vxx = [raw[:, j].reshape(-1)[idx] for j in range(6)]
    return np.stack([np.ones_like(vv), vv, vx, vy, vxx, vyy, vxy, vv**2, vv**3, vv * (vxx + vyy), vx * vx + vy * vy], 1)


rows = []
for group, run in (("noise5", "sh2d_main/enno_noise5_s{}"), ("noise20", "sh2d_main/enno_noise20_s{}"),
                   ("noise5_single_step", "sh2d_ablation/enno_t1_s{}")):
    for seed in range(5):
        model, _ = load_sh(os.path.join(ROOT, "results", run.format(seed)), L, N)
        ks, mask = model.grids()
        mask, g = np.asarray(mask), np.asarray(model.symbol(ks))
        v = spec(U, np.exp(dt * g) * mask).astype(np.float32)
        fv = eval_f(model, v).reshape(-1).astype(np.float64)
        raw = spectral_features_nd(v.astype(np.float64), L, 2, None)
        coef = np.linalg.lstsq(library(raw, pick), fv[pick], rcond=None)[0]
        fit = dict(zip(NAMES, coef.tolist()))
        c = model.coefficients()
        metrics = {}
        for label, idx in (("fit", pick), ("held_out", held)):
            B, y = library(raw, idx), fv[idx]
            metrics[label] = dict(
                f_fit_relative_l2=rel2(B @ coef, y), f_fit_r2=float(1 - (y - B @ coef).var() / y.var()),
                nonlinear_after_linear_removal=rel2(y - B[:, 1:7] @ coef[1:7], B[:, 7] - B[:, 8]))
        # vector fields on the original states w = P_K u
        w = spec(U, mask).astype(np.float32)
        fw = eval_f(model, w).astype(np.float64)
        true_nl = w.astype(np.float64) ** 2 - w.astype(np.float64) ** 3
        rhs = spec(w, g) + spec(fw, mask)
        rhs_true = spec(w, gtrue) + spec(true_nl, mask)
        B = library(spectral_features_nd(w.astype(np.float64), L, 2, None))
        affine_removed = fw - (B[:, :7] @ coef[:7]).reshape(w.shape)
        metrics["original_states"] = dict(
            rhs_relative_l2=rel2(rhs, rhs_true), rhs_mean_state_relative_l2=mean_rel(rhs, rhs_true),
            nonlinear_after_affine_removal=rel2(affine_removed, true_nl),
            nonlinear_after_affine_removal_mean_state=mean_rel(affine_removed, true_nl))
        rows.append(dict(group=group, seed=seed, raw_g=c, fit_f=fit,
                         effective_linear={k: c[k] + fit.get(LINEAR.get(k, ""), 0.0) for k in c}, metrics=metrics))
        print(group, seed, "held-out fit", round(metrics["held_out"]["f_fit_relative_l2"], 4),
              {k: round(x, 4) for k, x in metrics["original_states"].items()}, flush=True)
os.makedirs(OUT, exist_ok=True)
json.dump(dict(library=NAMES, rows=rows), open(os.path.join(OUT, "reconstruction_sh.json"), "w"), indent=1)
