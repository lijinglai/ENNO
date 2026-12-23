"""E-WSINDy on the wave-flume solitons, with the protocol of flume/train_soliton.py.

KdV settings (library D_x^q(u^p), p = 1..3, q = 0..3, plus a constant;
test functions (1 - s^2)^6, Mx = 8 points, Mt = 4 frames of the 2-frame-spaced data; query strides x 2, t 1; 100
bootstrap STRidge fits, ridge 1e-5, median, inclusion tolerance 0.6; seed = bootstrap seed; Lawson RK4 with 10
substeps per 2 frames, no de-aliasing), except that the STRidge threshold is selected on validation.

Protocol (as train_soliton.py):
  - A = robust_amp (max of the 5-frame running median of the per-frame window maximum);
    INSIDE[t] = (window max >= 0.5 A) & (crest index > 0).
  - Fit frames: frames t..t+20 of every training start (crest x <= 25.9 cm and INSIDE[t], t + 20 inside the record),
    restricted to INSIDE frames (mirrors ENNO's time-masked loss). Contiguous INSIDE blocks are split into their two
    interleaved 2-frame subsequences; weak-form test functions lie inside one block (every frame of a space-time
    patch has the main wave in view) and inside the observed window.
  - Val/test starts: crest x <= 25.9 cm and INSIDE for every frame t..t+10 (val 27, test 67 expected).
  - Threshold: grid; per seed, the threshold with the smallest validation E_mw (moving-window RMSE, |x - x_c| <= 2 * 7
    cm around the true crest, / A), mean over a 10-frame rollout with 2-frame steps, among thresholds whose
    validation rollouts are all finite.
  - Test: 67 starts, horizon 10 frames, steps 1 and 2: E_mw, crest-position error (cm), crest-height error (/ A).

    python flume/run_ewsindy_mw.py --seed 0
"""
import argparse
import json
import os
import time
import zipfile
from io import BytesIO

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import median_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(ROOT, "data", "flume", "Processed_mat.zip"))
p.add_argument("--seed", type=int, default=0)
p.add_argument("--dt", type=int, default=2, help="training data interval (frames)")
p.add_argument("--poly", type=int, default=3)
p.add_argument("--maxq", type=int, default=3)
p.add_argument("--mx", type=int, default=8)
p.add_argument("--mt", type=int, default=4)
p.add_argument("--lam-grid", default="1,2,3,5,8,13,20,32,50,80,130,200")
p.add_argument("--tol", type=float, default=0.6)
p.add_argument("--substeps", type=int, default=10, help="Lawson RK4 substeps per --dt")
p.add_argument("--coarsen", type=int, default=8)
p.add_argument("--entry-max", type=float, default=25.9)
p.add_argument("--width", type=float, default=7.0, help="soliton width lambda (cm); moving window |x - x_c| <= 2 lambda")
p.add_argument("--rollout", type=int, default=20, help="ENNO training rollout (frames)")
p.add_argument("--horizon", type=int, default=10)
p.add_argument("--out-root", default=os.path.join(ROOT, "results", "flume"))
p.add_argument("--name", default=None)
a = p.parse_args()
name = a.name or f"mw_ewsindy_s{a.seed}"
out = os.path.join(a.out_root, name)
os.makedirs(out, exist_ok=True)
t_start = time.time()

# ---------------- data and protocol (as train_soliton.py) ----------------
zf = zipfile.ZipFile(a.data)
x = loadmat(BytesIO(zf.read("Processed_mat/x_coordinates.mat")))["x_coordinates"].ravel() * 100.0     # cm
c = a.coarsen
n_obs = len(x) // c
dx = (x[1] - x[0]) * c
N = 2 * n_obs
L = N * dx


def load(nm):
    eta = loadmat(BytesIO(zf.read(f"Processed_mat/{nm}.mat")))["y_coordinates"] * 100.0                   # cm
    return eta[:, :n_obs * c].reshape(eta.shape[0], n_obs, c).mean(-1).astype(np.float32)


runs = {"train": [load(f"train_{i}") for i in range(1, 16)], "val": [load(f"train_{i}") for i in range(16, 19)],
        "test": [load(f"test_{i}") for i in range(1, 8)]}
xo = (np.arange(n_obs) + 0.5) * dx


def robust_amp(eta):
    return float(median_filter(eta.max(axis=1), size=5, mode="nearest").max())


AMP = {k: [robust_amp(e) for e in v] for k, v in runs.items()}
INSIDE = {k: [(e.max(axis=1) >= 0.5 * A) & (np.argmax(e, axis=1) > 0) for e, A in zip(v, AMP[k])]
          for k, v in runs.items()}


def valid_starts(eta, horizon, split, i):
    crest = xo[np.argmax(eta, axis=1)]
    ins = INSIDE[split][i]
    ok = (crest <= a.entry_max) & ins
    need = horizon if split != "train" else 0
    return [t for t in range(eta.shape[0] - horizon) if ok[t] and ins[t:t + need + 1].all()]


starts = {k: [(i, t) for i, e in enumerate(v) for t in valid_starts(e, a.rollout if k == "train" else a.horizon, k, i)]
          for k, v in runs.items()}
print(f"grid: {n_obs} observed points, dx = {dx * 10:.3f} mm, box {N} points / {L:.2f} cm; starts: " +
      ", ".join(f"{k} {len(v)}" for k, v in starts.items()), flush=True)
w_br = 0.5 - 0.5 * np.cos(np.pi * (np.arange(1, n_obs + 1) / (n_obs + 1)))


def embed(u):
    ra, lb = u[..., -1:], u[..., :1]
    return np.concatenate([u, ra + (lb - ra) * w_br], axis=-1)


# ---------------- weak-form functions (as baselines/weak_sindy_1d.py) ----------------
def bump_kernel_and_derivs(half_width, Pbump, max_deriv):
    base = np.poly1d([-1.0, 0.0, 1.0])  # represents (1 - s^2)
    phi = base ** Pbump
    s = np.linspace(-1.0, 1.0, 2 * half_width + 1)
    kernels = []
    for q in range(max_deriv + 1):
        d = phi.deriv(q) if q <= phi.order else np.poly1d([0.0])
        kernels.append(np.polyval(d, s))
    return kernels  # kernels[q] has shape (2*half_width+1,)


def library_term_names(poly_order, max_q):
    names = ["1"]
    for p in range(1, poly_order + 1):
        base = "u" if p == 1 else f"u^{p}"
        for q in range(0, max_q + 1):
            if q == 0:
                names.append(base)
            elif q == 1:
                names.append(f"D_x({base})")
            else:
                names.append(f"D_x^{q}({base})")
    return names


def strridge(Theta, Ut, lam_threshold=1.0, ridge_lambda=1e-5, max_iter=25, normalize=True):
    n, d = Theta.shape
    if normalize:
        norms = np.linalg.norm(Theta, axis=0)
        norms[norms == 0] = 1.0
        Tn = Theta / norms
    else:
        Tn, norms = Theta, np.ones(d)

    Xi = np.linalg.solve(Tn.T @ Tn + ridge_lambda * np.eye(d), Tn.T @ Ut)
    for _ in range(max_iter):
        small = np.abs(Xi) < lam_threshold
        Xi[small] = 0.0
        big = ~small
        if not big.any():
            break
        A = Tn[:, big]
        Xi[big] = np.linalg.solve(A.T @ A + ridge_lambda * np.eye(big.sum()), A.T @ Ut)
    if normalize:
        Xi = Xi / norms
    return Xi


def ensemble_sindy(Theta, Ut, n_models=100, lam_threshold=1.0, ridge_lambda=1e-5,
                   bootstrap_frac=1.0, inclusion_tol=0.6, agg="median", seed=0):
    rng = np.random.default_rng(seed)
    N, D = Theta.shape
    n_sub = max(1, int(round(N * bootstrap_frac)))
    coefs = np.zeros((n_models, D))
    for i in range(n_models):
        idx = rng.integers(0, N, size=n_sub)
        coefs[i] = strridge(Theta[idx], Ut[idx], lam_threshold, ridge_lambda)
    inclusion_prob = (np.abs(coefs) > 0).mean(axis=0)
    agg_coef = np.median(coefs, axis=0) if agg == "median" else np.mean(coefs, axis=0)
    final_coef = agg_coef * (inclusion_prob >= inclusion_tol)
    return final_coef, inclusion_prob, coefs


# ---------------- weak-form system on main-wave frames ----------------
trajs = []
for i, e in enumerate(runs["train"]):
    used = np.zeros(e.shape[0], bool)
    for ii, t in starts["train"]:
        if ii == i:
            used[t:t + a.rollout + 1] = True
    used &= INSIDE["train"][i]
    t = 0
    while t < len(used):                       # contiguous blocks of used frames
        if not used[t]:
            t += 1
            continue
        t1 = t
        while t1 < len(used) and used[t1]:
            t1 += 1
        for off in range(a.dt):
            seg = e[t + off:t1:a.dt].astype(np.float64)
            if seg.shape[0] >= 2 * a.mt + 1:
                trajs.append(seg)
        t = t1
print(f"fit data: {len(trajs)} subsequences at spacing {a.dt} frames, lengths {sorted(s.shape[0] for s in trajs)}",
      flush=True)


def corr_x(arr, ker):
    n = arr.shape[-1] - len(ker) + 1
    return sum(w * arr[..., m:m + n] for m, w in enumerate(ker))


def corr_t(arr, ker):
    n = arr.shape[0] - len(ker) + 1
    return sum(w * arr[m:m + n] for m, w in enumerate(ker))


fx = bump_kernel_and_derivs(a.mx, 6, a.maxq)
ft = bump_kernel_and_derivs(a.mt, 6, 1)
As, bs = [], []
for u in trajs:
    cols = [corr_t(corr_x(np.ones_like(u), fx[0]), ft[0])]
    for pp in range(1, a.poly + 1):
        up = u ** pp
        for q in range(a.maxq + 1):
            cols.append((-1.0) ** q * corr_t(corr_x(up, fx[q] / (a.mx * dx) ** q), ft[0]))
    b = -corr_t(corr_x(u, fx[0]), ft[1] / (a.mt * a.dt))
    As.append(np.stack([c_[:, ::2] for c_ in cols], -1).reshape(-1, len(cols)))
    bs.append(b[:, ::2].reshape(-1))
A, b = np.concatenate(As), np.concatenate(bs)
names = library_term_names(a.poly, a.maxq)
colnorm = np.linalg.norm(A, axis=0)
print(f"weak-form library {A.shape}, ||b|| = {np.linalg.norm(b):.3g} ({time.time() - t_start:.1f} s)", flush=True)

# ---------------- integrator (Lawson RK4 as KdV, no de-aliasing) ----------------
k = 2 * np.pi * np.fft.rfftfreq(N, d=dx)


def symbols(cf):
    lin = np.zeros(N // 2 + 1, complex)
    nl, const = {}, 0.0
    for j, c_ in enumerate(cf):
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
    return lin, {pp: np.asarray(s_, complex) * np.ones(N // 2 + 1) for pp, s_ in nl.items()}, const


def make_advance(lin, nl, const):
    def nonlin(vh):
        w = np.fft.irfft(vh, n=N)
        o = np.zeros_like(vh)
        for pp, s_ in nl.items():
            o = o + s_ * np.fft.rfft(w ** pp)
        if const:
            o[..., 0] += const * N
        return o

    def advance(u_, tau, nsub):
        h = tau / nsub
        E, E2 = np.exp(lin * h / 2), np.exp(lin * h)
        v = np.fft.rfft(u_)
        with np.errstate(all="ignore"):
            for _ in range(nsub):
                k1 = nonlin(v)
                k2 = nonlin(E * (v + 0.5 * h * k1))
                k3 = nonlin(E * v + 0.5 * h * k2)
                k4 = nonlin(E2 * v + h * E * k3)
                v = E2 * v + h / 6 * (E2 * k1 + 2 * E * (k2 + k3) + k4)
        return np.fft.irfft(v, n=N)
    return advance


sub1 = a.substeps // a.dt                       # substeps per frame (0.2-frame substep)


def predict(cf, split, step, n):
    """(S, n, n_obs) predictions from every start of split at leads step..n step; None coef = persistence."""
    U0 = np.stack([runs[split][i][t] for i, t in starts[split]]).astype(np.float64)
    if cf is None:
        return np.repeat(U0[:, None], n, 1)
    adv = make_advance(*symbols(cf))
    w, pr = embed(U0), []
    for _ in range(n):
        w = adv(w, float(step), step * sub1)
        pr.append(w[:, :n_obs])
    return np.stack(pr, 1)


def wave_metrics(pred, split, step):
    """per (start, lead): moving-window E_mw, crest-position error (cm), crest-height error / A."""
    n = pred.shape[1]
    tgt = np.stack([runs[split][i][t + step * np.arange(1, n + 1)] for i, t in starts[split]]).astype(np.float64)
    Av = np.array([AMP[split][i] for i, _ in starts[split]])[:, None]
    xc = xo[np.argmax(tgt, axis=2)]                                          # (S, n)
    win = np.abs(xo[None, None] - xc[..., None]) <= 2 * a.width
    with np.errstate(all="ignore"):
        mw = np.sqrt(np.sum(win * (pred - tgt) ** 2, axis=2) / win.sum(axis=2)) / Av
        pos = np.abs(xo[np.argmax(np.nan_to_num(pred, nan=-np.inf), axis=2)] - xc)
        amp = np.abs(pred.max(axis=2) - tgt.max(axis=2)) / Av
    fin = np.isfinite(pred).all(axis=2)                                      # (S, n)
    pos = np.where(fin, pos, np.nan)
    return mw, pos, amp, fin


# ---------------- threshold sweep on validation ----------------
vn = a.horizon // 2
sweep, fits = [], {}
for lam in [float(s_) for s_ in a.lam_grid.split(",")]:
    t0 = time.time()
    cf, ic, en = ensemble_sindy(A, b, n_models=100, lam_threshold=lam, inclusion_tol=a.tol, agg="median", seed=a.seed)
    ft_ = time.time() - t0
    mw, _, _, fin = wave_metrics(predict(cf, "val", 2, vn), "val", 2)
    allfin = bool(fin.all() and np.isfinite(mw).all())
    okrow = np.isfinite(mw).all(1)
    row = dict(lam=lam, val_E_mw=float(mw.mean()) if allfin else None,
               val_E_mw_finite_starts=float(mw[okrow].mean()) if okrow.any() else None,
               val_finite_frac=float(okrow.mean()), n_terms=int(np.count_nonzero(cf)),
               terms={n: float(c_) for n, c_ in zip(names, cf) if c_ != 0},
               inclusion_prob={n: float(v) for n, v in zip(names, ic)},
               normalised_coef={n: float(abs(c_) * cn) for n, c_, cn in zip(names, cf, colnorm) if c_ != 0},
               weak_residual=float(np.linalg.norm(A @ cf - b) / np.linalg.norm(b)),
               max_re_linear_symbol=float(symbols(cf)[0].real.max()), fit_time_s=round(ft_, 2))
    sweep.append(row)
    fits[lam] = (cf, ic, en, ft_)
    print(f"lam {lam:6g}: {row['n_terms']:2d} terms, val E_mw "
          f"{('%.4f' % row['val_E_mw']) if allfin else 'invalid'} (finite {okrow.sum()}/{len(okrow)}), "
          f"max Re lin {row['max_re_linear_symbol']:.3g}, resid {row['weak_residual']:.4f}; u_t = " +
          " ".join(f"{c_:+.4f}*{n}" for n, c_ in row["terms"].items()) +
          "  | incl " + " ".join(f"{n}:{v:.2f}" for n, v in row["inclusion_prob"].items() if v > 0), flush=True)
ok = [r for r in sweep if r["val_E_mw"] is not None]
if not ok:
    raise SystemExit("no threshold with fully finite validation rollouts")
best = min(ok, key=lambda r: r["val_E_mw"])
lam_sel = best["lam"]
coef, incl, ens, fit_time = fits[lam_sel]
identified = {n: float(c_) for n, c_ in zip(names, coef) if c_ != 0}
print(f"selected lam = {lam_sel:g} (val E_mw {best['val_E_mw']:.4f}); u_t =",
      " ".join(f"{c_:+.5f}*{n}" for n, c_ in identified.items()), flush=True)

# ---------------- test (main-wave protocol) ----------------
mainw, pred_time = {}, {}
for step in (1, 2):
    n = a.horizon // step
    for lab, cf in (("ewsindy", coef), ("persistence", None)):
        t0 = time.time()
        pr = predict(cf, "test", step, n)
        pred_time[f"{lab}_step{step}"] = round(time.time() - t0, 2)
        mw, pos, amp, fin = wave_metrics(pr, "test", step)
        okl = np.isfinite(mw) & fin
        okr = okl.all(1)
        with np.errstate(all="ignore"):
            col = lambda v: [float(v[okl[:, j], j].mean()) if okl[:, j].any() else None for j in range(n)]
            se = [float(mw[okl[:, j], j].std(ddof=1) / np.sqrt(okl[:, j].sum())) if okl[:, j].sum() > 1 else None
                  for j in range(n)]
        mainw[f"{lab}_step{step}"] = dict(
            lead_s=[round(0.02 * step * (j + 1), 3) for j in range(n)], n=int(okr.sum()), n_starts=len(mw),
            n_finite_by_lead=okl.sum(0).tolist(), n_diverged=int((~okr).sum()),
            E_mw=col(mw), E_mw_se=se, E_mw_mean=float(mw[okr].mean()) if okr.any() else None,
            crest_pos_cm=col(pos), crest_pos_mean=float(pos[okr].mean()) if okr.any() else None,
            crest_height=col(amp), crest_height_mean=float(amp[okr].mean()) if okr.any() else None,
            note="means over starts whose whole rollout is finite (per lead: finite at that lead)")
        r = mainw[f"{lab}_step{step}"]
        print(f"MAIN-WAVE test step {step} [{lab:11s}] n={r['n']}/{r['n_starts']} E_mw by lead: " +
              " ".join(f"{L_:.2f}s:" + ("none" if v is None else f"{v:.4f}") for L_, v in zip(r["lead_s"], r["E_mw"])) +
              (f" | mean E_mw {r['E_mw_mean']:.4f}, crest pos {r['crest_pos_mean']:.2f} cm, crest height "
               f"{r['crest_height_mean']:.4f}" if r["n"] else " | all diverged"), flush=True)
pr = mainw["persistence_step1"]
print(f"persistence check: mean E_mw {pr['E_mw_mean']:.4f} (expect 0.3949), crest pos {pr['crest_pos_mean']:.2f} cm "
      f"(expect 7.39)", flush=True)

summary = dict(method="ewsindy", protocol="main-wave (train_soliton.py --selection main)", seed=a.seed,
               units="x cm, t frames (0.02 s), u = eta in cm", n_rows=int(A.shape[0]), library_terms=len(names),
               n_starts={k: len(v) for k, v in starts.items()}, lam_selected=lam_sel,
               val_E_mw_selected=best["val_E_mw"], n_terms=int(np.count_nonzero(coef)), fit_time_s=round(fit_time, 2),
               total_time_s=round(time.time() - t_start, 1), predict_time_s=pred_time,
               identified=identified, identified_per_second={n: v * 50.0 for n, v in identified.items()},
               inclusion_prob={n: float(v) for n, v in zip(names, incl)},
               ensemble_coef_mean={n: float(v) for n, v in zip(names, ens.mean(0))},
               ensemble_coef_std={n: float(v) for n, v in zip(names, ens.std(0))},
               weak_residual=float(np.linalg.norm(A @ coef - b) / np.linalg.norm(b)),
               max_re_linear_symbol=float(symbols(coef)[0].real.max()), lam_sweep=sweep, main_wave=mainw,
               config=vars(a))
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
print("saved", out, f"({time.time() - t_start:.1f} s)", flush=True)
