"""E-WSINDy on the KdV data. Library, test functions, STRidge and the bootstrap ensemble: baselines/weak_sindy_1d.py
(library_term_names, bump_kernel_and_derivs, ensemble_sindy). Terms D_x^q(u^p), p = 1..3, q = 0..3, plus a constant;
bump test functions (1 - s^2)^6 with Mx = 8 grid points, Mt = 4 frames; query strides x 2, t 1; 100 bootstrap STRidge
fits (lambda 1.0, ridge 1e-5), median, inclusion threshold 0.6. The weak-form columns are built here by
cross-correlation with the test functions.
Prediction: the identified PDE integrated with Lawson (integrating-factor) RK4 in Fourier space, 10 substeps per
dt, de-aliasing 2/3 (1/2 if a cubic term is selected) or none (--dealias); t_{1/2} with 5 substeps.

    source env_torch.sh && python kdv/run_ewsindy_kdv.py --seed 0 --dealias both --nt-train 50 --n-traj 2030 \
        --method-name ewsindy_nt50_traj2030       (reported: ewsindy_nt50_traj2030_nodealias)
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "baselines"))
from weak_sindy_1d import bump_kernel_and_derivs, ensemble_sindy, library_term_names  # noqa: E402

from kdv.common import H, S0, load, score  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n-traj", type=int, default=50)
p.add_argument("--poly", type=int, default=3)
p.add_argument("--maxq", type=int, default=3)
p.add_argument("--mx", type=int, default=8)
p.add_argument("--mt", type=int, default=4)
p.add_argument("--lam", type=float, default=1.0)
p.add_argument("--tol", type=float, default=0.6)
p.add_argument("--substeps", type=int, default=10)
p.add_argument("--dealias", choices=["dealias", "nodealias", "both"], default="dealias",
               help="prediction: 2/3 (1/2 with cubic terms) de-aliasing, none, or both "
                    "(the no-de-aliasing run is saved as <method-name>_nodealias)")
p.add_argument("--method-name", default="ewsindy")
p.add_argument("--nt-train", type=int, default=0,
               help="use only the first NT frames of each training trajectory (as ENNO / OSG-FNO: 50); 0 = all")
a = p.parse_args()

meta, train, val, test, half_ref = load()
L, N, dt = meta["L"], meta["N"], meta["out_dt"]["train"]
dx = L / N
t0 = time.time()


def corr_x(arr, ker):
    """periodic cross-correlation along the last axis: out[i] = sum_m ker[m] arr[i - c + m]."""
    c = len(ker) // 2
    return sum(w * np.roll(arr, c - m, axis=-1) for m, w in enumerate(ker))


def corr_t(arr, ker):
    """'valid' cross-correlation along axis 1."""
    n = arr.shape[1] - len(ker) + 1
    return sum(w * arr[:, m:m + n] for m, w in enumerate(ker))


u = train[:a.n_traj, :a.nt_train or train.shape[1]].astype(np.float64)
print(f"training data {u.shape} (trajectories, frames, N)", flush=True)
fx = bump_kernel_and_derivs(a.mx, 6, a.maxq)
ft = bump_kernel_and_derivs(a.mt, 6, 1)
cols = [corr_t(corr_x(np.ones_like(u), fx[0]), ft[0])]
for pp in range(1, a.poly + 1):
    up = u ** pp
    for q in range(a.maxq + 1):
        # int phi D^q(u^p) = (-1)^q int (D^q phi) u^p
        cols.append((-1.0) ** q * corr_t(corr_x(up, fx[q] / (a.mx * dx) ** q), ft[0]))
b = -corr_t(corr_x(u, fx[0]), ft[1] / (a.mt * dt))                        # int phi u_t = -int phi_t u
A = np.stack([c_[:, :, ::2] for c_ in cols], -1).reshape(-1, len(cols))
b = b[:, :, ::2].reshape(-1)
names = library_term_names(a.poly, a.maxq)
print(f"library {A.shape} ({time.time() - t0:.0f} s)", flush=True)
coef, incl, _ = ensemble_sindy(A, b, n_models=100, lam_threshold=a.lam, inclusion_tol=a.tol, agg="median",
                               seed=a.seed)
fit_time = time.time() - t0
identified = {n: float(c_) for n, c_ in zip(names, coef) if c_ != 0}
print("identified: u_t =", " ".join(f"{c_:+.4f}*{n}" for n, c_ in identified.items()),
      "  (true: -3*D_x(u^2) -1*D_x^3(u))", flush=True)

# ---- integrate the identified PDE ----
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
k = 2 * np.pi * np.fft.rfftfreq(N, d=dx)
m = np.arange(N // 2 + 1)
lin = np.zeros(N // 2 + 1, complex)
nl = {}
const = 0.0
for j, c_ in enumerate(coef):
    if c_ == 0:
        continue
    if j == 0:
        const = c_
        continue
    pp, q = (j - 1) // (a.maxq + 1) + 1, (j - 1) % (a.maxq + 1)
    if pp == 1:
        lin = lin + c_ * (1j * k) ** q
    else:
        nl[pp] = nl.get(pp, 0) + c_ * (1j * k) ** q
T = lambda x_: torch.as_tensor(x_, device=dev)
lin_t = T(lin)
nl_t = {pp: T(np.asarray(s_, complex) * np.ones(N // 2 + 1)) for pp, s_ in nl.items()}
variants = {"dealias": (m <= (N // 4 if 3 in nl else N // 3)).astype(float), "nodealias": np.ones(N // 2 + 1)}
if a.dealias != "both":
    variants = {a.dealias: variants[a.dealias]}
de_t = None


def nonlin(vh):
    w = torch.fft.irfft(vh * de_t, n=N)
    out = torch.zeros_like(vh)
    for pp, s_ in nl_t.items():
        out = out + s_ * torch.fft.rfft(w ** pp)
    out = out * de_t
    if const:
        out[..., 0] += const * N
    return out


def advance(u_, tau, nsub):
    h = tau / nsub
    E, E2 = torch.exp(lin_t * h / 2), torch.exp(lin_t * h)
    v = torch.fft.rfft(u_)
    for _ in range(nsub):
        k1 = nonlin(v)
        k2 = nonlin(E * (v + 0.5 * h * k1))
        k3 = nonlin(E * v + 0.5 * h * k2)
        k4 = nonlin(E2 * v + h * E * k3)
        v = E2 * v + h / 6 * (E2 * k1 + 2 * E * (k2 + k3) + k4)
    return torch.fft.irfft(v, n=N)


for vname, mask in variants.items():
    de_t = T(mask)
    with torch.no_grad():
        u0 = T(test[:, S0].astype(np.float64))
        half = advance(u0, 0.5 * dt, a.substeps // 2).cpu().numpy()
        preds, w = [], u0
        for _ in range(H):
            w = advance(w, dt, a.substeps)
            preds.append(w.cpu().numpy())
    pred = np.stack(preds, 1)
    score(a.method_name + ("" if vname == "dealias" else "_" + vname), a.seed, pred, half, test, half_ref,
          dict(params=int(np.count_nonzero(coef)), library_terms=len(names), train_time_s=round(fit_time, 1),
               identified=identified, inclusion_prob={n: float(v) for n, v in zip(names, incl)},
               dealias=vname, config=vars(a)))
