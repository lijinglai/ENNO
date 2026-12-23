"""How many start frames keep the main wave inside the 35 cm window for a whole prediction horizon?

Main wave "in the window" at frame t (true data only):
  (1) height: max of eta over the window >= 0.5 A, with A the run's main-wave amplitude, made robust to spikes:
      A = max over frames of the 5-frame running median of the per-frame window maximum;
  (2) position: lo <= crest x <= hi, so that only a small part of the wave lies outside the window.
A start frame t qualifies for horizon n if (1) and (2) hold at every frame t, t+1, ..., t+n.
Also prints the fitted soliton width lambda (eta ~ A sech^2((x-xc)/lambda)) from frames with the crest well inside.

    python flume/count_windows.py data/flume/Processed_mat.zip
"""
import sys
import zipfile
from io import BytesIO

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import median_filter

zf = zipfile.ZipFile(sys.argv[1])
x = loadmat(BytesIO(zf.read("Processed_mat/x_coordinates.mat")))["x_coordinates"].ravel() * 100.0
c, n_obs = 8, len(x) // 8
xo = (np.arange(n_obs) + 0.5) * (x[1] - x[0]) * c


def load(name):
    eta = loadmat(BytesIO(zf.read(f"Processed_mat/{name}.mat")))["y_coordinates"] * 100.0
    return eta[:, :n_obs * c].reshape(eta.shape[0], n_obs, c).mean(-1)


splits = {"train": [f"train_{i}" for i in range(1, 16)], "val": [f"train_{i}" for i in range(16, 19)],
          "test": [f"test_{i}" for i in range(1, 8)]}
data = {s: [load(n) for n in names] for s, names in splits.items()}

# soliton width: fit log(eta/A) = 2 log sech((x-xc)/lambda) on the main pulse (eta > 0.2 A) for frames with 12<=xc<=23
lams, amps = [], {}
for s, runs in data.items():
    for nm, e in zip(splits[s], runs):
        fm = e.max(axis=1)
        A = median_filter(fm, size=5, mode="nearest").max()
        amps[nm] = (A, fm.max())
        for t in range(e.shape[0]):
            i = np.argmax(e[t]); xc = xo[i]
            if 12 <= xc <= 23 and e[t, i] >= 0.8 * A:
                m = e[t] > 0.2 * e[t, i]
                y = np.arccosh(np.sqrt(np.clip(e[t, i] / e[t][m], 1, None)))      # = |x - xc| / lambda
                d = np.abs(xo[m] - xc)
                ok = d > 0.5
                if ok.sum() > 5:
                    lams.append(np.sum(d[ok] * y[ok]) / np.sum(y[ok] ** 2))
lam = float(np.median(lams))
print(f"soliton width lambda: median {lam:.2f} cm (IQR {np.percentile(lams, 25):.2f}-{np.percentile(lams, 75):.2f}, "
      f"{len(lams)} frames)")
for frac in (0.25, 0.10):
    print(f"  crest distance from an edge for edge height <= {frac:.0%} A: {lam * np.arccosh(1 / np.sqrt(frac)):.1f} cm")
for nm in ("train_13", "test_2", "test_6"):
    print(f"  {nm}: robust A {amps[nm][0]:.2f} cm, raw max {amps[nm][1]:.2f} cm")

for entry, lab in ((lam * np.arccosh(2.0), "right edge <= 25% A at the start"),
                   (lam * np.arccosh(np.sqrt(10.0)), "right edge <= 10% A at the start")):
    hi = n_obs * (x[1] - x[0]) * c - entry
    print(f"--- entry only: {lab} (start crest <= {hi:.1f} cm, height >= 0.5 A); during the horizon the main wave may "
          f"leave on the left but its crest stays inside the window (crest > first cell) with height >= 0.5 A")
    for s, runs in data.items():
        out = []
        for n in (5, 10, 15, 20):
            cnt, per = 0, []
            for e, nm in zip(runs, splits[s]):
                A = amps[nm][0]
                im = np.argmax(e, axis=1)
                crest, h = xo[im], e.max(axis=1)
                inside = (h >= 0.5 * A) & (im > 0)
                k = sum(1 for t in range(e.shape[0] - n)
                        if crest[t] <= hi and inside[t:t + n + 1].all())
                cnt += k; per.append(k)
            out.append(f"{n * 0.02:.1f} s: {cnt}")
        print(f"  {s:5s} " + " | ".join(out), flush=True)

for lo, hi, lab in ((5, 28, "lenient (old)"), (7, 28, "edge ~25%"), (10, 25, "edge ~10%")):
    print(f"--- window {lab}: {lo} <= crest <= {hi} cm, height >= 0.5 A")
    for s, runs in data.items():
        out = []
        for n in (5, 10, 15):
            cnt, per = 0, []
            for e, nm in zip(runs, splits[s]):
                A = amps[nm][0]
                crest, h = xo[np.argmax(e, axis=1)], e.max(axis=1)
                good = (h >= 0.5 * A) & (crest >= lo) & (crest <= hi)
                k = sum(1 for t in range(e.shape[0] - n) if good[t:t + n + 1].all())
                cnt += k; per.append(k)
            out.append(f"{n * 0.02:.1f} s: {cnt} (per run {per})")
        print(f"  {s:5s} " + " | ".join(out), flush=True)
