"""Figure: prediction error of ENNO against the horizon on KdV and Swift-Hohenberg, for one direct step and for a rollout,
after training on {tau} or on {tau, 2 tau}. Reads results/analysis/step_sweep_{kdv,sh}.npz.

    python analysis/plot_prediction_step_sweeps.py OUTPUT.pdf
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = Path(__file__).resolve().parents[1] / "results" / "analysis"
OUT = Path(sys.argv[1])
KDV, SH = RES / "step_sweep_kdv.npz", RES / "step_sweep_sh.npz"

# Axis order of per_seed_mean_percent: (protocol, training group, seed, ratio),
# protocol 0 = direct, 1 = rollout; group 0 = {tau}, 1 = {tau,2tau}.
def load(path):
    d = np.load(path)
    return d["ratio"], d["per_seed_mean_percent"].mean(axis=2)

panels = [("(a) KdV", *load(KDV)), ("(b) 2D Swift--Hohenberg", *load(SH))]

for name, ratio, m in panels:
    for q in (0.5, 1.5, 10.0):
        j = int(np.argmin(abs(ratio - q)))
        print(f"{name:28s} T/tau={q:4.1f}  direct one/two = {m[0,0,j]:.3f}/{m[0,1,j]:.3f}"
              f"   rollout one/two = {m[1,0,j]:.3f}/{m[1,1,j]:.3f}")

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8.5,
                     "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
colors = {0: "#c9761c", 1: "#2b6aa8"}
labels = {0: r"$\{\tau\}$", 1: r"$\{\tau,2\tau\}$"}
fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=False)
for ax, (title, ratio, m) in zip(axes, panels):
    for g in (0, 1):
        ax.plot(ratio, m[0, g], color=colors[g], lw=1.6, ls="-")
        ax.plot(ratio, m[1, g], color=colors[g], lw=1.6, ls=(0, (5, 3)))
    ax.set_yscale("log")
    ax.set_xlim(0.1, 10)
    ax.set_ylim(1e-2, 10 ** np.ceil(np.log10(m.max())))
    ax.set_xticks([0.1, 2, 4, 6, 8, 10])
    ax.set_xticklabels(["0.1", "2", "4", "6", "8", "10"])
    ax.grid(axis="y", which="major", color="0.85", lw=0.6)
    ax.set_xlabel(r"Prediction horizon $T/\tau$")
    ax.set_ylabel(r"Relative $L^2$ error (%)")
    ax.set_title(title.replace("--", "–"), loc="left", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

handles = []
for g in (0, 1):
    handles.append(plt.Line2D([], [], color=colors[g], lw=1.6, ls="-", label=f"Direct, train {labels[g]}"))
    handles.append(plt.Line2D([], [], color=colors[g], lw=1.6, ls=(0, (5, 3)), label=f"Rollout, train {labels[g]}"))
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.07))
fig.text(0.5, 0.015, "All curves: mean over five seeds.", ha="center", fontsize=8, color="0.35")
fig.tight_layout(rect=(0, 0.2, 1, 1))
fig.savefig(OUT)
print("saved", OUT)
