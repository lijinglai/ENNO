"""E-WSINDy (weak form, functions of baselines/weak_sindy_2d.py) on APEBench SH 2D.

Library: terms D_x^qx D_y^qy (u^p) for p = 1..3 and qx + qy <= 4, plus a constant (46 terms). Weak form with bump test
functions (Pbump = 6) of half-widths --mx and --mt, query strides 8/8/2; ensemble of 100 bootstrap STRidge fits
(lambda = 0.5, ridge 1e-5), median aggregation, inclusion threshold 0.5. The seed sets the bootstrap draws.
Prediction: the identified PDE is integrated with a Lawson (integrating-factor) RK4 scheme in Fourier space,
10 substeps per dt, 1/2-rule de-aliasing of the nonlinear terms (cubic nonlinearity). Half step: 5 substeps.

    source env_torch.sh && CASE2D=sh2d RESULTS2D=sh2d_main python swift_hohenberg/run_ewsindy_sh2d.py --seed 0 \
        --n-traj 50 --mx 16 --mt 4 --noise 0.05 --method-name ewsindy_noise5
"""
import argparse
import os
import sys

import numpy as np

from sh2d_common import DATA, Timer, add_path, load_data, save_prediction

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n-traj", type=int, default=10)
p.add_argument("--substeps", type=int, default=10)
p.add_argument("--mx", type=int, default=6, help="test-function half-width in grid points (x and y)")
p.add_argument("--mt", type=int, default=4, help="test-function half-width in frames")
p.add_argument("--method-name", default="ewsindy")
p.add_argument("--noise", type=float, default=0.0,
               help="relative noise on the training trajectories used in the fit (0.05 = i.i.d. Gaussian "
                    "with 5%% of each trajectory's own std, fixed noise seed); test data stay clean")
p.add_argument("--val", action="store_true",
               help="hyper-parameter selection: roll out 20 steps from frame 9 on training trajectories 40-49 "
                    "(not used in the fit) and report the mean relative L2 error; no test data are touched")
a = p.parse_args()

add_path("baselines")
from weak_sindy_2d import build_weak_library_2d, ensemble_sindy, library_term_names_2d  # noqa: E402

POLY, MAXQ = 3, 4
meta, train, test = load_data()
dt, N, L, s0 = meta["dt"], meta["num_points"], meta["domain_extent"], meta["protocol"]["eval_start_frame"]
dx = L / N
timer = Timer()

if a.noise > 0:                                   # same convention as for KdV
    rng_noise = np.random.default_rng(1234)
    train = train.copy()
    for i in range(train.shape[0]):
        train[i] += (rng_noise.standard_normal(train[i].shape) * a.noise * train[i].std()).astype(train.dtype)
suffix = ("" if (a.mx, a.mt) == (6, 4) else f"_mx{a.mx}_mt{a.mt}") + (f"_noise{a.noise:g}" if a.noise > 0 else "")
cache = os.path.join(DATA, f"ewsindy_library_p{POLY}_q{MAXQ}_n{a.n_traj}{suffix}.npz")
if os.path.exists(cache):
    z = np.load(cache)
    A, b = z["A"], z["b"]
else:                                          # one trajectory at a time (the full stack would need ~4 GB)
    As, bs = [], []
    for i in range(a.n_traj):
        Ai, bi, _ = build_weak_library_2d(train[i:i + 1].astype(np.float64), dx, dx, dt, poly_order=POLY,
                                          max_q=MAXQ, Mx=a.mx, My=a.mx, Mt=a.mt, Pbump=6,
                                          stride_x=8, stride_y=8, stride_t=2)
        As.append(Ai)
        bs.append(bi)
        print(f"library: trajectory {i + 1}/{a.n_traj} ({timer()} s)", flush=True)
    A, b = np.concatenate(As), np.concatenate(bs)
    np.savez(cache, A=A, b=b)
names = library_term_names_2d(POLY, MAXQ)
print(f"weak-form library: {A.shape[1]} terms x {A.shape[0]} query points", flush=True)

coef, incl, _ = ensemble_sindy(A, b, n_models=100, lam_threshold=0.5, inclusion_tol=0.5, agg="median", seed=a.seed)
fit_time = timer()
identified = {n: float(c) for n, c in zip(names, coef) if abs(c) > 1e-10}
print("identified PDE: u_t =", " ".join(f"{c:+.4f}*{n}" for n, c in identified.items()), flush=True)

# ---- integrate the identified PDE (Lawson RK4, integrating factor for the linear p = 1 terms) ----
# All terms with the same power p share one FFT of u^p: their derivative symbols are summed first.
# Computed with torch in float64 (on the GPU if one is visible).
import torch  # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
k1d = 2 * np.pi * np.fft.fftfreq(N, d=dx)
kx, ky = k1d[:, None], (2 * np.pi * np.fft.rfftfreq(N, d=dx))[None, :]
m1d = np.abs(np.fft.fftfreq(N, d=1.0 / N))
dealias = (m1d[:, None] <= N / 4) & (np.fft.rfftfreq(N, d=1.0 / N)[None, :] <= N / 4)     # 1/2 rule (cubic)
Lsym = np.zeros((N, N // 2 + 1), complex)
nl_sym, c_const = {}, 0.0
for (name, c) in zip(names, coef):
    if c == 0:
        continue
    if name == "1":
        c_const = c
        continue
    j = names.index(name)
    # recover (p, qx, qy) from the library ordering
    rest = j - 1
    p_ = rest // ((MAXQ + 1) * (MAXQ + 2) // 2) + 1
    r = rest % ((MAXQ + 1) * (MAXQ + 2) // 2)
    qt = 0
    while r >= qt + 1:
        r -= qt + 1
        qt += 1
    qx = qt - r
    qy = qt - qx
    sym = (1j * kx) ** qx * (1j * ky) ** qy
    if p_ == 1:
        Lsym = Lsym + c * sym
    else:
        nl_sym[p_] = nl_sym.get(p_, 0) + c * sym

T = lambda x: torch.as_tensor(x, device=dev)
Lsym_t, dealias_t = T(Lsym), T(dealias.astype(np.float64))
nl_t = {p_: T(np.asarray(s, complex) * np.ones_like(Lsym)) for p_, s in nl_sym.items()}


def nonlin(vh):
    u = torch.fft.irfft2(vh * dealias_t, s=(N, N))
    out = torch.zeros_like(vh)
    for p_, csym in nl_t.items():
        out = out + csym * torch.fft.rfft2(u ** p_)
    out = out * dealias_t
    if c_const:
        out[..., 0, 0] += c_const * N * N
    return out


def advance(u, T_, nsub):
    h = T_ / nsub
    E, E2 = torch.exp(Lsym_t * h / 2), torch.exp(Lsym_t * h)
    v = torch.fft.rfft2(u)
    for _ in range(nsub):
        k1 = nonlin(v)
        k2 = nonlin(E * (v + 0.5 * h * k1))
        k3 = nonlin(E * v + 0.5 * h * k2)
        k4 = nonlin(E2 * v + h * E * k3)
        v = E2 * v + h / 6 * (E2 * k1 + 2 * E * (k2 + k3) + k4)
    return torch.fft.irfft2(v, s=(N, N))


if a.val:
    import json

    val = train[40:50]
    with torch.no_grad():
        u = T(val[:, s0].astype(np.float64))
        errs = []
        for k in range(1, 21):
            u = advance(u, dt, a.substeps)
            pk = u.cpu().numpy().reshape(len(val), -1)
            rk = val[:, s0 + k].reshape(len(val), -1)
            errs.append(float(np.mean(np.linalg.norm(pk - rk, axis=1) / np.linalg.norm(rk, axis=1))))
    res = dict(mx=a.mx, mt=a.mt, val_mean_rel_l2_20=float(np.mean(errs)), val_rel_l2_steps=errs,
               identified=identified)
    os.makedirs(os.path.join(DATA, "..", "..", "results", "sh2d_ewsindy_scan"), exist_ok=True)
    json.dump(res, open(os.path.join(DATA, "..", "..", "results", "sh2d_ewsindy_scan", f"mx{a.mx}_mt{a.mt}.json"),
                        "w"), indent=1)
    print(f"VAL mx={a.mx} mt={a.mt}: mean rel L2 over 20 steps = {np.mean(errs):.4f}", flush=True)
    sys.exit(0)

with torch.no_grad():
    u = T(test[:, s0].astype(np.float64))
    half = advance(u, 0.5 * dt, a.substeps // 2).cpu().numpy()
    t32 = advance(u, 1.5 * dt, 3 * a.substeps // 2).cpu().numpy()          # same substep size as the rollout
    preds = []
    for _ in range(test.shape[1] - 1 - s0):
        u = advance(u, dt, a.substeps)
        preds.append(u.float().cpu().numpy())
pred = np.stack(preds, axis=1)
print(f"rollout done ({timer()} s), finite: {bool(np.isfinite(pred).all())}", flush=True)
save_prediction(a.method_name, a.seed, pred, half,
                dict(params=int(np.count_nonzero(coef)), library_terms=len(names), train_time_s=fit_time,
                     identified=identified, inclusion_prob={n: float(q) for n, q in zip(names, incl)},
                     config=dict(poly_order=POLY, max_q=MAXQ, Mx=a.mx, Mt=a.mt, Pbump=6, strides=[8, 8, 2],
                                 lam=0.5, n_models=100, inclusion_tol=0.5, n_traj=a.n_traj, substeps=a.substeps,
                                 train_noise=a.noise)), t32=t32)
