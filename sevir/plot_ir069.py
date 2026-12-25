"""Figures of the IR069 example from results/sevir/figures/pred_{enno,kno}.npz (sevir/predict_ir069.py).

  ir069_pred.pdf       : last input frame, observed frames and ENNO at 5, 15, 30, 60 min
  ir069_comparison.pdf : observed frames, ENNO and KNO at the same lead times (the figure of the paper also has a row for
                         ConvLSTM, which is not in this repository)

    python sevir/plot_ir069.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "sevir"), "figures")
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "pdf.fonttype": 42})
P = {m: np.load(f"{D}/pred_{m}.npz") for m in ("enno", "kno")}
assert len({int(z["event"]) for z in P.values()}) == 1
truth = P["enno"]["truth"].astype(np.float32)          # frames 18..48 (history from frame 18, origin 36), deg C
u0, fut = truth[18], truth[19:]
LEADS = [5, 15, 30, 60]
j = [t // 5 - 1 for t in LEADS]
v = np.concatenate([u0[None], fut[j]])
lo, hi = np.percentile(v, [0.5, 99.5])
kw = dict(origin="lower", cmap="viridis", vmin=lo, vmax=hi, interpolation="nearest", rasterized=True)
print(json.load(open(f"{D}/event.json")), "range", lo, hi)
for m, z in P.items():
    print(m, "MSE x100 at", LEADS, np.round(100 * z["mse"][j], 2), "mean", round(100 * float(z["mse"].mean()), 2))


def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def bar(fig, im, axs, x):
    b0, b1 = axs[-1, -1].get_position(), axs[0, -1].get_position()
    cax = fig.add_axes([x, b0.y0, 0.013, b1.y1 - b0.y0])
    fig.colorbar(im, cax=cax, extend="both").set_label(r"brightness temperature ($^\circ$C)")


# main figure
fig, axs = plt.subplots(2, 5, figsize=(6.5, 2.62))
fig.subplots_adjust(left=0.035, right=0.90, bottom=0.01, top=0.92, wspace=0.04, hspace=0.04)
im = axs[0, 0].imshow(u0, **kw)
axs[0, 0].set_title("last input")
axs[1, 0].axis("off")
clean(axs[0, 0])
for c, (t, i) in enumerate(zip(LEADS, j), start=1):
    axs[0, c].imshow(fut[i], **kw)
    axs[1, c].imshow(P["enno"]["pred"][i].astype(np.float32), **kw)
    axs[0, c].set_title(f"{t} min")
    clean(axs[0, c])
    clean(axs[1, c])
axs[0, 0].set_ylabel("observed")
axs[1, 1].set_ylabel("ENNO")
bar(fig, im, axs, 0.912)
fig.savefig(f"{D}/ir069_pred.pdf", dpi=300)
fig.savefig(f"{D}/ir069_pred.png", dpi=150)

# comparison
rows = [("observed", fut), ("ENNO", P["enno"]["pred"]), ("KNO", P["kno"]["pred"])]
fig, axs = plt.subplots(3, 4, figsize=(5.6, 3.88))
fig.subplots_adjust(left=0.045, right=0.87, bottom=0.013, top=0.941, wspace=0.04, hspace=0.04)
for r, (lab, X) in enumerate(rows):
    for c, i in enumerate(j):
        im = axs[r, c].imshow(X[i].astype(np.float32), **kw)
        clean(axs[r, c])
        if r == 0:
            axs[r, c].set_title(f"{LEADS[c]} min")
    axs[r, 0].set_ylabel(lab)
bar(fig, im, axs, 0.885)
fig.savefig(f"{D}/ir069_comparison.pdf", dpi=300)
fig.savefig(f"{D}/ir069_comparison.png", dpi=150)
