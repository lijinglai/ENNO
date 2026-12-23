"""Figure of the wave-flume example: measured surface elevation and ENNO prediction (steps of one frame, never used in
training) at three lead times for one test start, the one whose mean E_mw over 0.2 s is the median over the 67 test
starts. Shaded: the window |x - x_c| <= 2 lambda around the true crest, on which E_mw is computed; grey: initial frame.
The predictions are written by train_soliton.py --load ... --dump (flume/run_flume.sh).

    python flume/plot_soliton_fig.py results/flume/mw_d4_s0/test_predictions.npz OUT.pdf
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = np.load(sys.argv[1])
out = sys.argv[2]
x, lam = D["x"], float(D["lam"])
ns = len([k for k in D.files if k.endswith("_meta")])


def emw(pred, tgt, A):
    xc = x[np.argmax(tgt, axis=1)]
    win = np.abs(x[None] - xc[:, None]) <= 2 * lam
    return np.sqrt(np.sum(win * (pred - tgt) ** 2, axis=1) / win.sum(axis=1)) / A


scores = np.array([emw(D[f"s{k}_p1"], D[f"s{k}_truth"][1:], D[f"s{k}_meta"][2]).mean() for k in range(ns)])
k = int(np.argsort(scores)[ns // 2])
i, t, A = D[f"s{k}_meta"]
truth, pred = D[f"s{k}_truth"] * 10, D[f"s{k}_p1"] * 10          # mm
print(f"median start: test run {int(i) + 1}, frame {int(t)}, A = {A:.3f} cm, mean E_mw {scores[k]:.4f} "
      f"(all starts: median {np.median(scores):.4f}, mean {scores.mean():.4f})")

leads = (2, 6, 10)
plt.rcParams.update({"font.size": 8})
fig, axes = plt.subplots(1, len(leads), figsize=(6.3, 1.9), sharey=True)
for ax, n in zip(axes, leads):
    xc = x[np.argmax(truth[n])]
    ax.axvspan(max(xc - 2 * lam, x[0]), min(xc + 2 * lam, x[-1]), color="0.92", lw=0)
    ax.plot(x, truth[0], color="0.6", lw=0.8, label="initial frame")
    ax.plot(x, truth[n], "k", lw=1.2, label="measured")
    ax.plot(x, pred[n - 1], color="C0", ls="--", lw=1.2, label="ENNO")
    e = emw(pred[n - 1][None] / 10, truth[n][None] / 10, A)[0]
    ax.set_title(f"$t_0+{0.02 * n:.2f}$ s ($E_{{\\rm mw}}={100 * e:.1f}\\%$)", fontsize=8)
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("$x$ (cm)")
axes[0].set_ylabel("elevation (mm)")
axes[2].legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=1.8)
fig.tight_layout(pad=0.2, w_pad=0.6)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=150)
print("saved", out)
