"""SH-2d: size of the true right-hand side u_t = A u + F(u) relative to its two parts on the clean test states used by
swift_hohenberg/effective_coefs.py (frames 9, 19, ..., 109), restricted to |m| <= K = N // 3.

    python swift_hohenberg/rhs_norms.py        (numpy only)
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
meta = json.load(open(os.path.join(ROOT, "data", "sh2d", "meta.json")))
L, N, r = meta["domain_extent"], meta["num_points"], meta["reactivity"]
test = np.load(os.path.join(ROOT, "data", "sh2d", "test.npy"), mmap_mode="r")
kx = 2 * np.pi * np.fft.fftfreq(N, d=L / N)[:, None]
ky = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)[None, :]
lap = -(kx**2 + ky**2)
m = np.sqrt((np.fft.fftfreq(N, d=1 / N)[:, None]) ** 2 + (np.fft.rfftfreq(N, d=1 / N)[None, :]) ** 2) <= N // 3
for frames in [range(9, 110, 10), range(9, 20), range(100, 201, 20)]:
    U = np.asarray(test[:, list(frames)]).reshape(-1, N, N).astype(np.float64)
    uh = np.fft.rfft2(U)
    lin = np.fft.irfft2(uh * m * ((r - 1) - 2 * lap - lap**2), s=(N, N))
    nl = np.fft.irfft2(np.fft.rfft2(U**2 - U**3) * m, s=(N, N))
    nrm = lambda a: np.linalg.norm(a.reshape(len(a), -1), axis=1)
    print(f"frames {frames.start}..{frames.stop - 1}: |lin|/|u| {np.mean(nrm(lin) / nrm(U)):.3f}  "
          f"|nonlin|/|u| {np.mean(nrm(nl) / nrm(U)):.3f}  |u_t|/|u| {np.mean(nrm(lin + nl) / nrm(U)):.4f}  "
          f"|u_t|/|lin| {np.mean(nrm(lin + nl) / nrm(lin)):.4f}")
