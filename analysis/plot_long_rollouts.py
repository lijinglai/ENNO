"""Figures: error against the number of rollout steps on KdV and Swift-Hohenberg (5% and 20% training noise), all methods,
mean and range over five seeds, steps of the observation interval. Reads the stored errors only:
  KdV: results/kdv/long_<method>.npz, err (seeds x 200), percent
  SH : results/sh2d_main/<method>_s<seed>/metrics.npz, mean_nRMSE (191 steps), and the OSG-FNO one-step rollouts
       results/sh2d_main/long_osgfno_sg_noise<p>_rollout.npz

    python analysis/plot_long_rollouts.py . ALL.pdf KDV.pdf SH.pdf SH20.pdf      (the last three are optional)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
KDV = ROOT / "results/kdv"
SH = ROOT / "results/sh2d_main"

COLORS = {"ENNO": "#c0392b", "TI-DeepONet": "#7f7f7f", "E-WSINDy": "#8c564b", "OSG-FNO": "#2b6aa8",
          "KNO": "#9467bd", "NOMAD": "#2ca02c", "FNO": "#17becf", "Persistence": "#000000"}


def kdv():
    files = {"ENNO": "long_enno_roll10_t12_nt50_w32d3_silu.npz",
             "TI-DeepONet": "long_tideeponet100k_b2048cos200k_nt50.npz",
             "E-WSINDy": "long_ewsindy_nt50_traj2030_nodealias.npz",
             "OSG-FNO": "long_osgfno_A_w22m24_b512_sg1_auto.npz",
             "KNO": "long_kno_o40m32_nt50.npz",
             "NOMAD": "long_nomad_n64w93_cos200k_nt50_k1.npz",
             "Persistence": "long_persistence.npz"}
    return {k: np.load(KDV / f)["err"].astype(float) for k, f in files.items()}


def sh(noise):
    runs = {"ENNO": f"enno_noise{noise}", "E-WSINDy": f"ewsindy_noise{noise}",
            "KNO": f"kno_noise{noise}", "FNO": f"fno_noise{noise}"}
    out = {}
    for k, m in runs.items():
        out[k] = np.array([100 * np.load(SH / f"{m}_s{s}/metrics.npz")["mean_nRMSE"] for s in range(5)], float)
    out["OSG-FNO"] = np.load(SH / f"long_osgfno_sg_noise{noise}_rollout.npz")["err"].astype(float)
    out["Persistence"] = 100 * np.load(SH / "persistence_s0/metrics.npz")["mean_nRMSE"][None].astype(float)
    return out


panels = [("(a) KdV", kdv()), ("(b) SH, 5% noise", sh(5)), ("(c) SH, 20% noise", sh(20))]

for title, data in panels:                      # checks against the main tables (t_1, t_10, t_100)
    print(title)
    for k, e in data.items():
        m = np.where(np.isfinite(e), e, np.nan)
        print(f"  {k:12s} seeds={e.shape[0]} steps={e.shape[1]}  t1 {np.nanmean(m[:, 0]):.3f}"
              f"  t10 {np.nanmean(m[:, 9]):.3f}  t100 {np.mean(e[:, 99]):.3f}"
              f"  nonfinite seeds {int((~np.isfinite(e)).any(1).sum())}")

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0))
for ax, (title, data) in zip(axes, panels):
    for k, e in data.items():
        steps = np.arange(1, e.shape[1] + 1)
        ok = np.isfinite(e).all(0) & (e.max(0) < 1e3)
        mean = np.where(ok, e.mean(0), np.nan)
        lw = 1.8 if k == "ENNO" else 1.1
        ls = (0, (4, 2)) if k == "Persistence" else "-"
        ax.plot(steps, mean, color=COLORS[k], lw=lw, ls=ls, label=k, zorder=3 if k == "ENNO" else 2)
        if e.shape[0] > 1:
            ax.fill_between(steps, np.where(ok, e.min(0), np.nan), np.where(ok, e.max(0), np.nan),
                            color=COLORS[k], alpha=0.15, lw=0)
    ax.set_yscale("log")
    ax.set_xlim(1, max(e.shape[1] for e in data.values()))
    ax.set_title(title.replace("--", "–"), loc="left", fontsize=9)
    ax.set_xlabel("Rollout step")
    ax.grid(axis="y", which="major", color="0.88", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel(r"Relative $L^2$ error (%)")
handles, labels = [], []
for ax in axes:
    for h, l in zip(*ax.get_legend_handles_labels()):
        if l not in labels:
            handles.append(h); labels.append(l)
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.16, 1, 1))
fig.savefig(OUT)
print("saved", OUT)

# Optional single KdV panel for the main text (half column width): python ... ROOT OUT.pdf OUT_KDV.pdf
if len(sys.argv) > 3:
    out_kdv = Path(sys.argv[3])
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    data = panels[0][1]
    for k, e in data.items():
        steps = np.arange(1, e.shape[1] + 1)
        ok = np.isfinite(e).all(0) & (e.max(0) < 1e3)
        mean = np.where(ok, e.mean(0), np.nan)
        lw = 1.6 if k == "ENNO" else 1.0
        ls = (0, (4, 2)) if k == "Persistence" else "-"
        ax.plot(steps, mean, color=COLORS[k], lw=lw, ls=ls, label=k, zorder=3 if k == "ENNO" else 2)
        if e.shape[0] > 1:
            ax.fill_between(steps, np.where(ok, e.min(0), np.nan), np.where(ok, e.max(0), np.nan),
                            color=COLORS[k], alpha=0.15, lw=0)
    ax.set_yscale("log")
    ax.set_xlim(1, max(e.shape[1] for e in data.values()))
    ax.set_ylim(bottom=0.12)
    ax.set_xlabel("Rollout step")
    ax.set_ylabel(r"Relative $L^2$ error (%)")
    ax.grid(axis="y", which="major", color="0.88", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", ncol=2, frameon=False, fontsize=6.5, handlelength=1.6, columnspacing=0.8,
              labelspacing=0.25)
    fig.tight_layout(pad=0.2)
    fig.savefig(out_kdv)
    print("saved", out_kdv)

# Optional SH panels (5% and 20% noise) stacked, half column width: ... OUT_KDV.pdf OUT_SH.pdf [OUT_SH20.pdf]
def sh_axis(ax, data, label):
    for k, e in data.items():
        steps = np.arange(1, e.shape[1] + 1)
        ok = np.isfinite(e).all(0) & (e.max(0) < 1e3)
        mean = np.where(ok, e.mean(0), np.nan)
        lw = 1.6 if k == "ENNO" else 1.0
        ls = (0, (4, 2)) if k == "Persistence" else "-"
        ax.plot(steps, mean, color=COLORS[k], lw=lw, ls=ls, label=k, zorder=3 if k == "ENNO" else 2)
        if e.shape[0] > 1:
            ax.fill_between(steps, np.where(ok, e.min(0), np.nan), np.where(ok, e.max(0), np.nan),
                            color=COLORS[k], alpha=0.15, lw=0)
    ax.set_yscale("log")
    ax.set_xlim(1, max(e.shape[1] for e in data.values()))
    ax.text(0.98, 0.04, label, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
    ax.grid(axis="y", which="major", color="0.88", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


if len(sys.argv) > 4:
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 3.1), sharex=True)
    for ax, (_, data), lab in zip(axes, panels[1:], ("5% noise", "20% noise")):
        sh_axis(ax, data, lab)
        ax.set_ylabel(r"Rel. $L^2$ error (%)")
    axes[1].set_xlabel("Rollout step")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.5, handlelength=1.6,
               columnspacing=0.8, labelspacing=0.25)
    fig.tight_layout(pad=0.2, rect=(0, 0.115, 1, 1))
    fig.savefig(Path(sys.argv[4]))
    print("saved", sys.argv[4])

if len(sys.argv) > 5:
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    sh_axis(ax, panels[2][1], "")
    ax.set_ylim(bottom=0.06)
    ax.set_xlabel("Rollout step")
    ax.set_ylabel(r"Relative $L^2$ error (%)")
    ax.legend(loc="lower right", ncol=2, frameon=False, fontsize=6.5, handlelength=1.6, columnspacing=0.8,
              labelspacing=0.25)
    fig.tight_layout(pad=0.2)
    fig.savefig(Path(sys.argv[5]))
    print("saved", sys.argv[5])
