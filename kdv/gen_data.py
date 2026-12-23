"""Generate the KdV data of the paper, with the same random numbers.

    u_t + 6 u u_x + u_xxx = 0  on [0, 10), periodic, N = 128 points.
Space: Fourier pseudospectral, right-hand side -6 u u_x - u_xxx evaluated at the grid points, no de-aliasing.
Time:  training and validation: scipy DOP853, rtol 1e-8, atol 1e-10; test: classical Runge-Kutta (RK4), step 1e-5.
Initial condition: 3 sine modes plus 1 or 2 solitons,
    sine part   sum_{m=1..3} a_m sin(2 pi m x / 10 + phi_m), a_m ~ U(-1,1)/m^2, phi_m ~ U(0, 2 pi)
    solitons    A sech^2(kappa sqrt(A) (x - x0)), A ~ U(1.5,3.5), x0 ~ U(2,8), not periodised
    training and validation: x_j = 10 j / 128, kappa = 1 / (3 sqrt 3); test: evaluated at x_j = 10 j / 127 with
    kappa * 127 / 128 (same width in grid cells)
Random numbers (numpy RandomState): training batch b (10 trajectories) seed 10000 + b, validation batch b seed
20000 + b, all test trajectories seed 99999. kdv/used_draws.json lists, for every training and validation batch,
which of the successive draws are in the data set.
Noise (training and validation): i.i.d. Gaussian with 5% of the standard deviation of each trajectory, torch.randn with
seed 1 (training) and 0 (validation), drawn at the solver output interval 1e-4 and kept at every 10th time.

    source env_torch.sh && python kdv/gen_data.py --workers 12        -> data/kdv/ (2.3 GB, files in data/README.md)

The original training and validation trajectories were integrated one at a time (--group 1, about 2 minutes for each).
The default integrates the 10 trajectories of a batch together; the relative difference is below 2e-6 in the first 50
frames, which are used for training, and 4e-5 at t = 1. The test files are the same in both cases.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp

L, N = 10.0, 128
SIZES = dict(train=2030, val=50, test=200)
BATCH = 10
SEEDS = dict(train=10000, val=20000, test=99999)
NOISE, NOISE_SEEDS = 0.05, dict(train=1, val=0)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "data", "kdv")

k = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)
k[-1] = 0.0                                  # odd derivatives of the Nyquist mode vanish at the grid points
ik, ik3 = 1j * k, (1j * k) ** 3


def draw(rng, x, kappa):
    u = np.zeros(N)
    for m in (1, 2, 3):
        a, phi = rng.uniform(-1, 1) / m**2, rng.uniform(0, 2 * np.pi)
        u += a * np.sin(2 * np.pi * m * x / L + phi)
    for _ in range(rng.randint(1, 3)):
        A, x0 = rng.uniform(1.5, 3.5), rng.uniform(2, 8)
        u += A / np.cosh(kappa * np.sqrt(A) * (x - x0)) ** 2
    return u


def initial_states(split):
    kappa = 1 / (3 * np.sqrt(3))
    if split == "test":
        rng, x = np.random.RandomState(SEEDS["test"]), np.linspace(0, L, N)
        return np.stack([draw(rng, x, kappa * 127 / 128) for _ in range(SIZES["test"])])
    x, out = np.arange(N) * L / N, []
    for b, used in enumerate(json.load(open(os.path.join(HERE, "used_draws.json")))[split]):
        rng = np.random.RandomState(SEEDS[split] + b)
        u = [draw(rng, x, kappa) for _ in range(max(used) + 1)]
        out += [u[i] for i in used]
    return np.stack(out)


def rhs(t, y):
    u = y.reshape(-1, N)
    uh = np.fft.rfft(u)
    return (-6 * u * np.fft.irfft(ik * uh, n=N) - np.fft.irfft(ik3 * uh, n=N)).ravel()


def solve_dop853(u0):
    """frames every 1e-3 on [0, 1]"""
    t = np.round(np.arange(1001) * 1e-3, 10)
    sol = solve_ivp(rhs, (0, 1), u0.ravel(), method="DOP853", t_eval=t, rtol=1e-8, atol=1e-10)
    assert sol.success, sol.message
    return sol.y.T.reshape(len(t), -1, N).transpose(1, 0, 2).astype(np.float32)


def solve_rk4(u0, h=1e-5):
    """frames every 5e-4 on [0, 1], and every 1e-4 on [0.009, 0.019]"""
    u, coarse, fine = u0.ravel(), [u0], []
    for n in range(1, 100001):
        a = rhs(0, u)
        b = rhs(0, u + h / 2 * a)
        c = rhs(0, u + h / 2 * b)
        d = rhs(0, u + h * c)
        u = u + h / 6 * (a + 2 * b + 2 * c + d)
        if n % 50 == 0:
            coarse.append(u.reshape(-1, N))
        if 900 <= n <= 1900 and n % 10 == 0:
            fine.append(u.reshape(-1, N))
    return np.stack(coarse, 1).astype(np.float32), np.stack(fine, 1).astype(np.float32)


def add_noise(clean, seed):
    import torch
    g, out = torch.Generator().manual_seed(seed), []
    for i in range(0, len(clean), BATCH):
        u = torch.from_numpy(clean[i:i + BATCH].copy())
        z = torch.randn(len(u), 10001, N, generator=g)[:, ::10]
        out.append((u + NOISE * u.flatten(1).std(1).view(-1, 1, 1) * z).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--splits", default="val,test,train")
    ap.add_argument("--group", type=int, default=BATCH, help="training and validation trajectories integrated together")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    save = lambda name, arr: (np.save(os.path.join(a.out, name), arr), print("  ", name, arr.shape, flush=True))
    for split in a.splits.split(","):
        t0, u0 = time.time(), initial_states(split)
        size = 20 if split == "test" else a.group
        with Pool(a.workers) as pool:
            res = pool.map(solve_rk4 if split == "test" else solve_dop853,
                           [u0[i:i + size] for i in range(0, len(u0), size)], chunksize=1)
        if split == "test":
            save("test_dt5e-4.npy", np.concatenate([r[0] for r in res]))
            save("test_t0.009_dt1e-4.npy", np.concatenate([r[1] for r in res]))
        else:
            clean = np.concatenate(res)
            assert np.isfinite(clean).all()
            save(f"{split}_clean_dt1e-3.npy", clean)
            save(f"{split}_dt1e-3.npy", add_noise(clean, NOISE_SEEDS[split]))
        print(split, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()