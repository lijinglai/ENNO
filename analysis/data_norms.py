"""L2 norms and spectral energy fractions of the KdV and Swift-Hohenberg test states. numpy only.

    python analysis/data_norms.py
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- KdV: test_dt5e-4.npy (200, T, 128), L = 10 ----------------------------------------------------
f = os.path.join(ROOT, "data", "kdv", "test_dt5e-4.npy")
if os.path.exists(f):
    u = np.load(f, mmap_mode="r")
    L, N = 10.0, u.shape[-1]
    x = np.asarray(u[:, ::20]).astype(np.float64)                       # every 1e-2 in time
    l2 = np.sqrt((x**2).mean(-1) * L)                                  # ||u||_{L2(Omega)}
    print(f"KdV test {u.shape}: L2 norm min {l2.min():.3f} mean {l2.mean():.3f} max {l2.max():.3f}; "
          f"sup norm max {np.abs(x).max():.3f}; mean of u {x.mean():.3f}")
    uh = np.fft.rfft(x, axis=-1)
    e = np.abs(uh) ** 2
    e[..., 1:] *= 2
    tot = e.sum(-1)
    for K in [2, 4, 8, 16, 24, 32, 42, 64]:
        frac = 1 - e[..., :K + 1].sum(-1) / tot
        print(f"   energy outside |k| <= {K:2d}: mean {frac.mean():.3e} max {frac.max():.3e}")
    # mean removed
    e0 = e.copy()
    e0[..., 0] = 0
    print(f"   fraction of energy in the mean (k = 0): {(e[..., 0] / tot).mean():.3f}")

# ---- SH-2d: test.npy (30, 201, 160, 160), domain [0, 10 pi]^2 ----------------------------------------------------
f = os.path.join(ROOT, "data", "sh2d", "test.npy")
if os.path.exists(f):
    meta = json.load(open(os.path.join(ROOT, "data", "sh2d", "meta.json")))
    L = meta["domain_extent"]
    u = np.load(f, mmap_mode="r")
    N = u.shape[-1]
    x = np.asarray(u[:, 9::20]).astype(np.float64)                     # frames 9, 29, ...
    l2 = np.sqrt((x**2).mean((-1, -2)) * L * L)
    print(f"SH test {u.shape}, L = {L:.4f}: L2 norm min {l2.min():.3f} mean {l2.mean():.3f} max {l2.max():.3f}; "
          f"sup norm max {np.abs(x).max():.3f}; rms {np.sqrt((x**2).mean()):.3f}")
    uh = np.fft.fft2(x)
    e = np.abs(uh) ** 2
    m = np.fft.fftfreq(N, d=1.0 / N)
    mm = np.sqrt(m[:, None] ** 2 + m[None, :] ** 2)                    # integer mode radius
    tot = e.sum((-1, -2))
    for K in [5, 8, 10, 12, 15, 20, 30, 53]:
        frac = 1 - (e * (mm <= K)).sum((-1, -2)) / tot
        print(f"   energy outside |m| <= {K:2d} (|kappa| <= {2 * np.pi * K / L:.2f}): mean {frac.mean():.3e} "
              f"max {frac.max():.3e}")
