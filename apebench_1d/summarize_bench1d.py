"""Summarise one scenario of apebench_1d/bench1d.py: mean +- SE over seeds per method, table (md) and plot.

    source env_jax.sh && python apebench_1d/summarize_bench1d.py phy_kdv
Aggregate error: mean nRMSE over the first 100 * (APEBench default dt) of physical time (APEBench uses the
first 100 rollout steps at its default dt; we keep the same physical horizon when dt is reduced).
"""
import glob
import json
import os
import re
import sys

import apebench
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sc = sys.argv[1]
dt0 = float(apebench.scenarios.scenario_dict[sc]().dt)
runs = glob.glob(f"results/enno/bench1d/{sc}/*") + glob.glob(f"results/apebench/bench1d/{sc}/*")
groups = {}
for r in sorted(runs):
    if not os.path.exists(os.path.join(r, "summary.json")):
        continue
    method = re.sub(r"_s\d+$", "", os.path.basename(r))
    s = json.load(open(os.path.join(r, "summary.json")))["summary"]
    m = dict(np.load(os.path.join(r, "metrics.npz")))
    groups.setdefault(method, []).append((s, m))

order = ["enno_phi1", "enno", "conv", "res", "unet", "dil", "fno"]
label = {"enno_phi1": "ENNO (phi1)", "enno": "ENNO (paper formula)", "conv": "Conv;34;10", "res": "Res;26;8",
         "unet": "UNet;12;2", "dil": "Dil;2;32;2", "fno": "FNO;12;18;4"}


def ms(x):
    x = np.asarray(x, float)
    return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


rows, coef_lines = [], []
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for meth in [o for o in order if o in groups] + [g for g in groups if g not in order]:
    items = groups[meth]
    dt = items[0][0]["dt"]
    agg = int(round(100 * dt0 / dt))
    nr = np.stack([m["mean_nRMSE"] for _, m in items])                       # (seeds, H)
    H = nr.shape[1]
    t = np.arange(1, H + 1) * dt
    row = dict(method=label.get(meth, meth), n=len(items), params=items[0][0]["params"],
               train=ms([s["train_time_s"] for s, _ in items]), one=ms(nr[:, 0]),
               agg=ms(nr[:, :min(agg, H)].mean(1)), end=ms(nr[:, -1]),
               finite=all(s["finite_rollout"] for s, _ in items))
    mean = np.nanmean(nr, 0)
    ax[1].semilogy(t, mean, label=row["method"])
    if "mean_correlation" in items[0][1]:
        co = np.stack([m["mean_correlation"] for _, m in items])
        row["tcorr"] = ms([s["time_corr_ge_0.8"] for s, _ in items])
        ax[0].plot(t, co.mean(0), label=row["method"])
    rows.append(row)
    if meth.startswith("enno"):
        keys = list(items[0][0]["true_c"])
        lc = {k: ms([s["learned_c"].get(k, np.nan) for s, _ in items]) for k in keys}
        line = f"{row['method']}: " + ", ".join(f"c{k} {v[0]:.3f}±{v[1]:.3f} (true {items[0][0]['true_c'][k]:g})"
                                                for k, v in lc.items())
        fk = [k for k in items[0][0] if k.startswith("f_fit_on_")]
        if fk:
            ft = [k for k in items[0][0] if k.startswith("f_true_on_")][0]
            fit = np.mean([s[fk[0]] for s, _ in items], 0)
            line += f"; f fit on {fk[0][9:]}: {np.round(fit, 3).tolist()} (true {items[0][0][ft]})"
        coef_lines.append(line)

ax[1].set_xlabel("time"); ax[1].set_ylabel("mean nRMSE (mean over seeds)"); ax[1].legend(fontsize=7)
if ax[0].lines:
    ax[0].axhline(0.8, color="gray", lw=0.8, ls="--"); ax[0].set_xlabel("time"); ax[0].set_ylabel("mean correlation")
    ax[0].legend(fontsize=7)
else:
    ax[0].axis("off")
fig.suptitle(f"{sc}, dt={dt:g}")
fig.tight_layout()
os.makedirs("results/bench1d", exist_ok=True)
fig.savefig(f"results/bench1d/{sc}.png", dpi=110)

f = lambda v, p=4: f"{v[0]:.{p}g} ± {v[1]:.2g}"
has_corr = any("tcorr" in r for r in rows)
hdr = ["model", "seeds", "params", "train s", "nRMSE 1 step", f"mean nRMSE (t ≤ {100 * dt0:g})", "nRMSE end"]
hdr += ["corr ≥ 0.8 until t"] if has_corr else []
lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for r in rows:
    cells = [r["method"] + ("" if r["finite"] else " (non-finite!)"), str(r["n"]), f"{r['params']:,}",
             f"{r['train'][0]:.0f}", f(r["one"]), f(r["agg"]), f(r["end"])]
    cells += [f(r["tcorr"], 3) if "tcorr" in r else "–"] if has_corr else []
    lines.append("| " + " | ".join(cells) + " |")
text = "\n".join(lines) + "\n\n" + "\n".join("- " + c for c in coef_lines) + "\n"
open(f"results/bench1d/{sc}.md", "w").write(f"# {sc}\n\n" + text)
print(text)
