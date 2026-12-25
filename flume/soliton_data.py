"""Soliton flume data, splits, periodic embedding, main-wave selection and metrics, exactly as in
flume/train_soliton.py (--selection main); numpy and scipy only.

Data: Processed_mat.zip (DataverseNO doi:10.18710/MRTNPI, CC0). x_coordinates: 1200 points over 35.1 cm; train_k / test_k:
y_coordinates (frames, 1200) = surface elevation in m, 50 fps. Converted to cm, block-averaged over 8 points -> 150
observed points (dx = 2.34 mm). Splits by run: train = train_1..15, val = train_16..18, test = test_1..7.
Periodic box: observed window (150 points) + cosine bridge (150 points) from the right edge value to the left edge value
of the same frame -> N = 300 points, L = 70.3 cm (train_soliton.embed).
Main-wave protocol (train_soliton.py):
  A        = robust_amp: max over frames of the 5-frame running median of the per-frame window maximum
  INSIDE_t = (window max >= 0.5 A) & (crest index > 0)           main wave in view at frame t
  start t  : crest x <= 25.9 cm & INSIDE_t & t < nt - horizon & (history available);
             val/test additionally INSIDE for every frame t..t+horizon; train only at t (losses are time-masked).
  E_mw     = RMSE over |x - x_c| <= 2 lambda (lambda = 7.0 cm) around the TRUE crest, clipped to the window, / A;
             crest-position error (cm) and crest-height error / A (wave_metrics).
"""
import zipfile
from io import BytesIO

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import median_filter

FPS = 50.0                       # frames per second
H0, G0 = 3.2, 981.0              # water depth (cm), gravitational acceleration (cm/s^2)


def crest(u, dx):
    """(m, n_obs) -> crest position (cm) and height: maximum of the parabola fitted to the seven points around the highest
    one (flume/translation.py, flume/wave_speed.py)."""
    pos, height, s = [], [], np.arange(-3, 4)
    for r in u:
        i = min(max(int(np.argmax(r)), 3), len(r) - 4)
        q = np.polyfit(s, r[i - 3:i + 4], 2)
        s0 = float(np.clip(-q[1] / (2 * q[0]), -3, 3)) if q[0] < 0 else 0.0
        pos.append((i + 0.5 + s0) * dx)
        height.append(np.polyval(q, s0))
    return np.array(pos), np.array(height)


class SolitonData:
    def __init__(self, path, coarsen=8, entry_max=25.9, lam=7.0):
        zf = zipfile.ZipFile(path)
        x = loadmat(BytesIO(zf.read("Processed_mat/x_coordinates.mat")))["x_coordinates"].ravel() * 100.0   # cm
        c = coarsen
        self.n_obs = len(x) // c
        self.dx = float((x[1] - x[0]) * c)
        self.N = 2 * self.n_obs
        self.L = self.N * self.dx
        self.entry_max, self.lam = entry_max, lam

        def load(name):
            eta = loadmat(BytesIO(zf.read(f"Processed_mat/{name}.mat")))["y_coordinates"] * 100.0           # cm
            return eta[:, :self.n_obs * c].reshape(eta.shape[0], self.n_obs, c).mean(-1).astype(np.float32)

        self.runs = {"train": [load(f"train_{i}") for i in range(1, 16)],
                     "val": [load(f"train_{i}") for i in range(16, 19)],
                     "test": [load(f"test_{i}") for i in range(1, 8)]}
        robust = lambda e: float(median_filter(e.max(axis=1), size=5, mode="nearest").max())
        self.amp = {k: [robust(e) for e in v] for k, v in self.runs.items()}           # robust_amp
        self.inside = {k: [(e.max(axis=1) >= 0.5 * A) & (np.argmax(e, axis=1) > 0) for e, A in zip(v, self.amp[k])]
                       for k, v in self.runs.items()}
        self.xo = (np.arange(self.n_obs) + 0.5) * self.dx                              # observed points (cm)
        self.xbox = (np.arange(self.N) + 0.5) * self.dx                                # box points (cm)
        self.w_br = (0.5 - 0.5 * np.cos(np.pi * (np.arange(1, self.n_obs + 1) / (self.n_obs + 1)))).astype(np.float32)

    def valid_starts(self, split, i, horizon, hist=0):
        """train_soliton.valid_starts (selection main); hist = frames of history the method needs before t."""
        eta, ins = self.runs[split][i], self.inside[split][i]
        crest = self.xo[np.argmax(eta, axis=1)]
        ok = (crest <= self.entry_max) & ins & (np.arange(eta.shape[0]) >= hist)
        need = horizon if split != "train" else 0
        return [t for t in range(eta.shape[0] - horizon) if ok[t] and ins[t:t + need + 1].all()]

    def starts(self, split, horizon, hist=0):
        """[(run index, start frame)] in train_soliton.py order."""
        return [(i, t) for i in range(len(self.runs[split])) for t in self.valid_starts(split, i, horizon, hist)]

    def embed(self, u):
        """(..., n_obs) -> (..., N): observed half + cosine bridge from the right edge value to the left edge value."""
        a, b = u[..., -1:], u[..., :1]
        return np.concatenate([u, a + (b - a) * self.w_br], axis=-1).astype(np.float32)

    def padded(self, split):
        """(runs, nt_max, n_obs) frames and (runs, nt_max) INSIDE mask (zero padded; train_3 has 99 frames)."""
        runs = self.runs[split]
        nt = max(e.shape[0] for e in runs)
        out = np.zeros((len(runs), nt, self.n_obs), np.float32)
        ins = np.zeros((len(runs), nt), np.float32)
        for i, e in enumerate(runs):
            out[i, :e.shape[0]] = e
            ins[i, :e.shape[0]] = self.inside[split][i]
        return out, ins
