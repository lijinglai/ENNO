"""E-WSINDy on SEVIR IR069, with the protocol of sevir/train_sevir.py, bootstrap seeds --seeds.

Library u_t = c_0 + sum_{p<=2, |q|<=2} c * D^q (u^p); weak form with bump test functions (Mx = My = 6, Mt = 4, p = 6),
circular in space, valid in time, strides (t, x, y) = (2, 8, 8); STRidge (threshold 0.5, ridge 1e-5) inside an ensemble of
100 bootstrap fits of 50,000 rows, median aggregation, inclusion tolerance 0.5.
Training data: the 10,340 training events, observed frames only, u = (x - mean) / std; the time unit of the fit is one
observed frame (10 min), the space unit one grid cell. The seed is the bootstrap seed; the library is built once.
Test: from the frame at the origin (frame 36) the identified equation is integrated by RK4 with spectral derivatives and
0.5-min sub-steps and scored at every lead 5, ..., 60 min. Non-finite rollouts are counted; the MSE is reported over all
events (non-finite if any event blows up) and over the finite events.
The reported results use the threshold and library selected on the validation events by ewsindy_sweep_ir069.py.

    python sevir/ewsindy_ir069.py --seeds 0,1,2,3,4 --name ir069f_ewsindy
"""
import argparse, glob, json, os, time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(ROOT, "data", "sevir"))
p.add_argument("--tag", default="192_ir069_full_obs2")
p.add_argument("--test-tag", default="192_ir069_full")
p.add_argument("--norm", default="ir069_full_norm.json")
p.add_argument("--n-train", type=int, default=10340)
p.add_argument("--n-test", type=int, default=2439)
p.add_argument("--obs-stride", type=int, default=2)
p.add_argument("--seeds", default="0,1,2,3,4")
p.add_argument("--substeps", type=int, default=10, help="RK4 sub-steps per 5 min")
p.add_argument("--block", type=int, default=500, help="training events per saved library block")
p.add_argument("--chunk", type=int, default=50, help="training events per GPU chunk")
p.add_argument("--eval-batch", type=int, default=64)
p.add_argument("--out-root", default=os.path.join(ROOT, "results", "sevir"))
p.add_argument("--name", default="ir069f_ewsindy")
p.add_argument("--time-budget", type=float, default=0.0, help="stop after this many seconds (resume by re-running)")
args, _ = p.parse_known_args()                    # known-args: ewsindy_sweep_ir069.py imports this module

T_START = time.time()
POLY_ORDER, MAX_Q, MX, MT, PBUMP = 2, 2, 6, 4, 6
STRIDE_X, STRIDE_T = 8, 2
LAM, RIDGE, N_MODELS, INCL_TOL, BOOT_ROWS = 0.5, 1e-5, 100, 0.5, 50_000
ORIGIN, HORIZON, SO = 36, 12, args.obs_stride
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
norm = json.load(open(os.path.join(args.data, args.norm)))
OFFSET, SCALE = float(norm["mean"]), float(norm["std"])
LIB = os.path.join(args.out_root, args.name + "_lib")
os.makedirs(LIB, exist_ok=True)


def out_of_time():
    return args.time_budget > 0 and time.time() - T_START > args.time_budget


def term_names():
    names = ["1"]
    for pw in range(1, POLY_ORDER + 1):
        base = "u" if pw == 1 else f"u^{pw}"
        for qt in range(MAX_Q + 1):
            for qx in range(qt, -1, -1):
                qy = qt - qx
                names.append(base if qt == 0 else f"Dx^{qx}Dy^{qy}({base})")
    return names


def bump(half, q_max):
    phi = np.poly1d([-1.0, 0.0, 1.0]) ** PBUMP
    s = np.linspace(-1.0, 1.0, 2 * half + 1)
    return [np.polyval(phi.deriv(q), s) for q in range(q_max + 1)]


FX, FT = bump(MX, MAX_Q), bump(MT, 1)


def corr_space(u, kx, ky):
    """u (B, T, N, N): circular correlation with kx along axis 2 and ky along axis 3 (as circular_conv1d)."""
    B, T, N, M = u.shape
    m = len(kx); pad = m // 2
    v = u.reshape(B * T, 1, N, M)
    v = F.pad(v, (0, 0, pad, pad), mode="circular")
    v = F.conv2d(v, torch.as_tensor(kx, dtype=u.dtype, device=u.device).view(1, 1, m, 1))
    v = F.pad(v, (pad, pad, 0, 0), mode="circular")
    v = F.conv2d(v, torch.as_tensor(ky, dtype=u.dtype, device=u.device).view(1, 1, 1, m))
    return v.view(B, T, N, M)


def corr_time_valid(u, kt):
    """u (B, T, N, M): valid correlation along axis 1 (as valid_conv1d)."""
    k = torch.as_tensor(kt, dtype=u.dtype, device=u.device)
    m = len(kt)
    return sum(k[j] * u[:, j:u.shape[1] - m + 1 + j] for j in range(m))


def library_chunk(u):
    """u (B, T, N, N) float64 on the device -> A (rows, D), b (rows,), as build_weak_library_2d (dx = dy = dt = 1)."""
    cols = []
    one = torch.ones_like(u)
    c = corr_time_valid(corr_space(one, FX[0], FX[0]), FT[0])
    cols.append(c)
    pw_u = one
    for pw in range(1, POLY_ORDER + 1):
        pw_u = pw_u * u
        for qt in range(MAX_Q + 1):
            for qx in range(qt, -1, -1):
                qy = qt - qx
                kx = FX[qx] * (1.0 / MX) ** qx
                ky = FX[qy] * (1.0 / MX) ** qy
                c = corr_time_valid(corr_space(pw_u, kx, ky), FT[0])
                cols.append((-1.0) ** (qx + qy) * c)
    bcol = -corr_time_valid(corr_space(u, FX[0], FX[0]), FT[1] * (1.0 / MT))
    A = torch.stack(cols, -1)[:, ::STRIDE_T, ::STRIDE_X, ::STRIDE_X]
    b = bcol[:, ::STRIDE_T, ::STRIDE_X, ::STRIDE_X]
    return A.reshape(-1, A.shape[-1]).float().cpu().numpy(), b.reshape(-1).float().cpu().numpy()


def build_library():
    tv = np.load(os.path.join(args.data, f"train_val_{args.tag}.npy"), mmap_mode="r")
    nb = (args.n_train + args.block - 1) // args.block
    for k in range(nb):
        f = os.path.join(LIB, f"block{k:03d}.npz")
        if os.path.exists(f):
            continue
        if out_of_time():
            return False
        As, bs = [], []
        for s in range(k * args.block, min((k + 1) * args.block, args.n_train), args.chunk):
            x = np.asarray(tv[s:min(s + args.chunk, (k + 1) * args.block, args.n_train)], dtype=np.float64)
            u = (torch.from_numpy(x).to(dev) - OFFSET) / SCALE
            A, b = library_chunk(u)
            As.append(A); bs.append(b)
        np.savez(f + ".tmp.npz", A=np.concatenate(As), b=np.concatenate(bs))
        os.replace(f + ".tmp.npz", f)
        print(f"library block {k + 1}/{nb} ({time.time() - T_START:.0f} s)", flush=True)
    return True


def strridge(Th, Ut):
    norms = np.linalg.norm(Th, axis=0); norms[norms == 0] = 1.0
    Tn = Th / norms
    d = Th.shape[1]
    Xi = np.linalg.solve(Tn.T @ Tn + RIDGE * np.eye(d), Tn.T @ Ut)
    for _ in range(25):
        small = np.abs(Xi) < LAM
        Xi[small] = 0.0
        big = ~small
        if not big.any():
            break
        A = Tn[:, big]
        Xi[big] = np.linalg.solve(A.T @ A + RIDGE * np.eye(big.sum()), A.T @ Ut)
    return Xi / norms


def fit(A, b, seed):
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    n_sub = max(1, int(round(n * min(1.0, BOOT_ROWS / n))))
    coefs = np.zeros((N_MODELS, A.shape[1]))
    for i in range(N_MODELS):
        idx = rng.integers(0, n, size=n_sub)
        coefs[i] = strridge(A[idx].astype(np.float64), b[idx].astype(np.float64))
    incl = (np.abs(coefs) > 0).mean(0)
    return np.median(coefs, 0) * (incl >= INCL_TOL), incl


def multipliers(coef, N):
    """Fourier multipliers M_p with rhs = c_0 + irfft2(M_1 rfft2(u) + M_2 rfft2(u^2)) (spectral_deriv_2d, dx = 1)."""
    kx = 2 * np.pi * np.fft.fftfreq(N, d=1.0)
    ky = 2 * np.pi * np.fft.rfftfreq(N, d=1.0)
    Ms, idx = [], 1
    for pw in range(1, POLY_ORDER + 1):
        M = np.zeros((N, N // 2 + 1), dtype=np.complex128)
        for qt in range(MAX_Q + 1):
            for qx in range(qt, -1, -1):
                qy = qt - qx
                M = M + coef[idx] * (1j * kx[:, None]) ** qx * (1j * ky[None, :]) ** qy
                idx += 1
        Ms.append(torch.from_numpy(M).to(dev))
    return float(coef[0]), Ms


def rollout_test(coef, X):
    """X: test memmap. Returns per-event MSE and MAE (n, HORIZON) from the frame at ORIGIN."""
    N = X.shape[-1]
    c0, Ms = multipliers(coef, N)
    h = (5.0 / (SO * 5.0)) / args.substeps            # sub-step in fit time units (one observed frame = SO*5 min)

    def rhs(u):
        return c0 + torch.fft.irfft2(Ms[0] * torch.fft.rfft2(u) + Ms[1] * torch.fft.rfft2(u * u), s=(N, N))

    ev, ae = [], []
    for i in range(0, args.n_test, args.eval_batch):
        x = torch.from_numpy(np.asarray(X[i:i + args.eval_batch, ORIGIN:ORIGIN + HORIZON + 1], dtype=np.float64)).to(dev)
        x = (x - OFFSET) / SCALE
        u = x[:, 0]
        e1, e2 = [], []
        for L in range(1, HORIZON + 1):
            for _ in range(args.substeps):
                k1 = rhs(u); k2 = rhs(u + 0.5 * h * k1); k3 = rhs(u + 0.5 * h * k2); k4 = rhs(u + h * k3)
                u = u + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            d = u - x[:, L]
            e1.append((d ** 2).mean(dim=(1, 2))); e2.append(d.abs().mean(dim=(1, 2)))
        ev.append(torch.stack(e1, 1).cpu().numpy()); ae.append(torch.stack(e2, 1).cpu().numpy())
    return np.concatenate(ev), np.concatenate(ae)


def summarize(ev, ae):
    fin = np.all(np.isfinite(ev), axis=1)
    obs = (np.arange(1, HORIZON + 1) % SO) == 0
    mse_all = ev.mean(0)
    mse_fin = ev[fin].mean(0) if fin.any() else np.full(HORIZON, np.nan)
    se = ev[fin].std(0, ddof=1) / np.sqrt(fin.sum()) if fin.sum() > 1 else np.full(HORIZON, np.nan)
    entry = dict(lead_min=(5.0 * np.arange(1, HORIZON + 1)).tolist(), mse=mse_all.tolist(),
                 mse_finite_events=mse_fin.tolist(), mae=ae.mean(0).tolist(),
                 mse_event_mean=mse_fin.tolist(), mse_event_se=se.tolist(),
                 n_finite_events=int(fin.sum()), n_events=int(len(ev)),
                 n_finite_per_lead=np.isfinite(ev).sum(0).tolist(),
                 mean_all=float(mse_all.mean()), mean_all_finite_events=float(mse_fin.mean()),
                 mean_observed_leads=float(mse_all[obs].mean()), mean_intermediate_leads=float(mse_all[~obs].mean()))
    return entry


if __name__ == "__main__":
    print("device:", dev, flush=True)
    if not build_library():
        print("PAUSED during library build (time budget)", flush=True)
        raise SystemExit(0)
    A = b = None
    X = np.load(os.path.join(args.data, f"test_{args.test_tag}.npy"), mmap_mode="r")
    names = term_names()
    for seed in [int(s) for s in args.seeds.split(",")]:
        out = os.path.join(args.out_root, f"{args.name}_s{seed}")
        if os.path.exists(os.path.join(out, "summary.json")):
            continue
        if out_of_time():
            print("PAUSED (time budget)", flush=True)
            raise SystemExit(0)
        if A is None:
            parts = [np.load(f) for f in sorted(glob.glob(os.path.join(LIB, "block*.npz")))]
            A = np.concatenate([q["A"] for q in parts]); b = np.concatenate([q["b"] for q in parts])
            print(f"library: {A.shape[0]:,} rows x {A.shape[1]} terms ({time.time() - T_START:.0f} s)", flush=True)
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        coef, incl = fit(A, b, seed)
        print(f"seed {seed}: identified PDE u_t = " +
              " ".join(f"{c:+.4g}*{n}" for c, n in zip(coef, names) if c != 0) + f" ({time.time() - t0:.0f} s)", flush=True)
        ev, ae = rollout_test(coef, X)
        entry = summarize(ev, ae)
        json.dump({"origin": ORIGIN, "obs_stride": SO, "anylead": {"ewsindy": entry}},
                  open(os.path.join(out, "test_best.json"), "w"), indent=1)
        json.dump(dict(name=f"{args.name}_s{seed}", seed=seed, params=int((coef != 0).sum()),
                       terms={n: float(c) for c, n in zip(coef, names)},
                       inclusion={n: float(q) for q, n in zip(incl, names)},
                       best={"ewsindy": {k: entry[k] for k in ("mse", "mean_all", "mean_all_finite_events",
                                                                "n_finite_events", "n_events")}},
                       time_min=round((time.time() - t0) / 60, 2)),
                  open(os.path.join(out, "summary.json"), "w"), indent=1)
        print(f"seed {seed}: finite events {entry['n_finite_events']}/{entry['n_events']}, MSE per lead "
              f"{np.round(entry['mse'], 4).tolist()} (finite events: {np.round(entry['mse_finite_events'], 4).tolist()})",
              flush=True)
    print("done", flush=True)
