"""Shared helpers for the spatial-resolution test: nested periodic grids, trigonometric interpolation, errors."""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "data", "resolution")
OUT = os.path.join(ROOT, "results", "resolution")
S0 = 9                                   # common start frame, as in the paper
TARGETS = (1, 10, 100)                   # t_1, t_10, t_100 in observation intervals after the start frame
CASES = dict(kdv=dict(nd=1, native=128, fine=512, grids=(64, 128, 256, 512)),
             sh=dict(nd=2, native=160, fine=320, grids=(80, 160, 320)))


def upsample(u, n, nd):
    """Trigonometric interpolation of u (..., N[, N]) to a finer even grid n (exact for band-limited functions)."""
    N = u.shape[-1]
    if n == N:
        return np.asarray(u)
    assert n > N and N % 2 == 0 and n % 2 == 0
    u = np.asarray(u, np.float64)
    for ax in range(u.ndim - nd, u.ndim):
        c = np.moveaxis(np.fft.rfft(u, axis=ax), ax, -1)
        big = np.zeros(c.shape[:-1] + (n // 2 + 1,), complex)
        big[..., :N // 2 + 1] = c
        big[..., N // 2] *= 0.5          # the Nyquist mode is split between +N/2 and -N/2
        u = np.moveaxis(np.fft.irfft(big, n=n, axis=-1) * (n / N), -1, ax)
    return u


def sample(u, n, nd):
    """Values of the grid function u on the coarser nested grid with n points per direction."""
    N = u.shape[-1]
    assert N % n == 0
    r = N // n
    return u[..., ::r] if nd == 1 else u[..., ::r, ::r]


def to_grid(u, n, nd):
    return sample(u, n, nd) if n <= u.shape[-1] else upsample(u, n, nd)


def rel_l2(p, r, nd):
    """relative L2 error in percent, mean over the trajectories (first axis)."""
    p = np.asarray(p, np.float64).reshape(len(r), -1)
    r = np.asarray(r, np.float64).reshape(len(r), -1)
    return float(np.mean(np.linalg.norm(p - r, axis=1) / np.linalg.norm(r, axis=1)) * 100)


def load_ref(case):
    """context: frames 0..9 (B, 10, n[, n]); targets: frames 9 + TARGETS (B, 3, n[, n]), on the fine grid."""
    d = np.load(os.path.join(REF, f"{case}_ref.npz"))
    return d["context"], d["targets"]


def evaluate(case, roll, stored=None):
    """roll(context (B, 10, n[, n]) float32, n) -> predictions at t_1, t_10, t_100 (B, 3, n[, n]) on the grid n.
    Returns {grid: {"direct": [e1, e10, e100], "native": [...]}}: 'direct' runs the model on the test grid; 'native'
    resamples the input to the training grid, runs the model there and resamples the prediction to the test grid."""
    c = CASES[case]
    nd, N = c["nd"], c["native"]
    ctx, tgt = load_ref(case)
    err = lambda p, r: [rel_l2(p[:, i], r[:, i], nd) for i in range(len(TARGETS))]
    res = {}
    for n in c["grids"]:
        x, y = to_grid(ctx, n, nd), to_grid(tgt, n, nd)
        direct = roll(x.astype(np.float32), n)
        native = to_grid(roll(to_grid(x, N, nd).astype(np.float32), N), n, nd)
        res[str(n)] = dict(direct=err(direct, y), native=err(native, y))
    if stored is not None:                          # the paper's protocol: stored test data on the training grid
        sx, sy = stored[:, :S0 + 1], np.stack([stored[:, S0 + t] for t in TARGETS], 1)
        res["paper"] = err(roll(sx.astype(np.float32), N), sy)
        # the stored trajectories as band-limited functions, sampled on the other grids (no new reference solution)
        res["interp"] = {str(n): err(roll(to_grid(sx, n, nd).astype(np.float32), n), to_grid(sy, n, nd))
                         for n in c["grids"]}
        # the same inputs, but resampled to the training grid before the model is run there
        res["interp_native"] = {str(n): err(to_grid(roll(to_grid(to_grid(sx, n, nd), N, nd).astype(np.float32), N),
                                                    n, nd), to_grid(sy, n, nd)) for n in c["grids"]}
    return res
