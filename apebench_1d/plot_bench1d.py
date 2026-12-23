"""Paper-style rollout figures for the 1D APEBench benchmark (apebench_1d/bench1d.py).

    source env_jax.sh && python apebench_1d/plot_bench1d.py
Writes results/bench1d/figures/rollout_nrmse.{pdf,png} (mean nRMSE vs physical time, 5 scenarios) and
rollout_corr_ks.{pdf,png} (mean correlation, the two KS scenarios). Lines: mean over seeds; band: min-max over seeds.
ENNO is the phi1 version (the paper-formula variant is not plotted).
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCEN = [("phy_burgers_sc", "Burgers"), ("phy_kdv", "KdV"), ("phy_ks", "KS (gradient form)"),
        ("phy_ks_cons", "KS (conservative form)"), ("phy_fisher", "Fisher–KPP")]
METHODS = [  # key, label, color, linestyle, linewidth, zorder
    ("enno_phi1", "ENNO", "#c0392b", "-", 2.2, 10),
    ("res", "ResNet", "#2c7bb6", "-", 1.3, 5),
    ("conv", "ConvNet", "#7f7f7f", "-", 1.3, 4),
    ("dil", "Dilated ResNet", "#8e44ad", "-", 1.3, 4),
    ("unet", "UNet", "#2ca02c", "-", 1.3, 4),
    ("fno", "FNO", "#17becf", "-", 1.3, 4),
]
OUT = "results/bench1d/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def load(sc, key):
    root = "results/enno/bench1d" if key.startswith("enno") else "results/apebench/bench1d"
    runs = sorted(d for d in glob.glob(f"{root}/{sc}/{key}_s*") if os.path.exists(f"{d}/metrics.npz"))
    if not runs:
        return None
    dt = json.load(open(f"{runs[0]}/summary.json"))["summary"]["dt"]
    mets = [dict(np.load(f"{d}/metrics.npz")) for d in runs]
    return dt, mets


def band(ax, t, arr, label, color, ls, lw, z):
    arr = np.asarray(arr, float)
    ax.plot(t, np.nanmean(arr, 0), color=color, ls=ls, lw=lw, label=label, zorder=z)
    ax.fill_between(t, np.nanmin(arr, 0), np.nanmax(arr, 0), color=color, alpha=0.15, lw=0, zorder=z - 1)


# ---- nRMSE, five scenarios ----
fig, axes = plt.subplots(1, 5, figsize=(16, 3.3))
for ax, (sc, title) in zip(axes, SCEN):
    for key, label, color, ls, lw, z in METHODS:
        got = load(sc, key)
        if got is None:
            continue
        dt, mets = got
        arr = np.stack([m["mean_nRMSE"] for m in mets])
        band(ax, np.arange(1, arr.shape[1] + 1) * dt, arr, label, color, ls, lw, z)
    ax.set_yscale("log")
    ax.set_ylim(top=3)
    ax.set_title(title)
    ax.set_xlabel("time")
    ax.set_xlim(left=0)
    ax.grid(True, which="major", alpha=0.25)
axes[0].set_ylabel("mean nRMSE")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=len(METHODS), frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/rollout_nrmse.{ext}", dpi=150, bbox_inches="tight")

# ---- correlation, KS scenarios ----
fig, axes = plt.subplots(1, 2, figsize=(8, 3.1))
for ax, (sc, title) in zip(axes, [s for s in SCEN if s[0].startswith("phy_ks")]):
    for key, label, color, ls, lw, z in METHODS:
        got = load(sc, key)
        if got is None or "mean_correlation" not in got[1][0]:
            continue
        dt, mets = got
        arr = np.stack([m["mean_correlation"] for m in mets])
        band(ax, np.arange(1, arr.shape[1] + 1) * dt, arr, label, color, ls, lw, z)
    ax.axhline(0.8, color="k", lw=0.8, ls=":")
    ax.set_ylim(-0.1, 1.05)
    ax.set_xlim(left=0)
    ax.set_title(title)
    ax.set_xlabel("time")
    ax.grid(True, alpha=0.25)
axes[0].set_ylabel("mean correlation")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=len(METHODS), frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.1, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/rollout_corr_ks.{ext}", dpi=150, bbox_inches="tight")
print("saved", OUT)
