"""E-WSINDy on the wave-flume solitons: results over the seeds (results/flume/mw_ewsindy_s<seed>/summary.json).

    python flume/summarize_ewsindy_mw.py
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "results", "flume", "mw_ewsindy_s*", "summary.json")))]
print("seeds", [s["seed"] for s in S], " selected thresholds", [s["lam_selected"] for s in S],
      " fit time (s)", [s["fit_time_s"] for s in S], " total (s)", [s["total_time_s"] for s in S])
print("threshold sweep (val E_mw per seed; n_terms per seed):")
for j, r0 in enumerate(S[0]["lam_sweep"]):
    v = [s["lam_sweep"][j]["val_E_mw"] for s in S]
    nt = [s["lam_sweep"][j]["n_terms"] for s in S]
    print(f"  lam {r0['lam']:6g}: val E_mw " + " ".join("inval" if x is None else f"{x:.4f}" for x in v) +
          f" | terms {nt} | " + " ".join(sorted(r0["terms"])))
names = list(S[0]["inclusion_prob"])
print("identified (selected threshold), mean [min, max] over seeds, x cm, t frames:")
for n in names:
    v = np.array([s["identified"].get(n, 0.0) for s in S])
    if v.any():
        print(f"  {n:12s} {v.mean():+.5f} [{v.min():+.5f}, {v.max():+.5f}]  incl " +
              " ".join(f"{s['inclusion_prob'][n]:.2f}" for s in S))


def cell(v):
    if any(x is None for x in v):
        return "diverged"
    v = np.array(v)
    return f"{v.mean():.4f} [{v.min():.4f},{v.max():.4f}]"


for key in ("ewsindy_step1", "ewsindy_step2", "persistence_step1", "persistence_step2"):
    rs = [s["main_wave"][key] for s in S]
    print(f"{key}: n finite {[r['n'] for r in rs]} of {rs[0]['n_starts']}")
    print("   lead(s) " + " ".join(f"{L_:>26.2f}" for L_ in rs[0]["lead_s"]))
    for m in ("E_mw", "crest_pos_cm", "crest_height"):
        print(f"   {m:12s}" + " ".join(f"{cell([r[m][j] for r in rs]):>26s}" for j in range(len(rs[0]['lead_s']))))
    for m in ("E_mw_mean", "crest_pos_mean", "crest_height_mean"):
        print(f"   {m:18s} {cell([r[m] for r in rs])}")
