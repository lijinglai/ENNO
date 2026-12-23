"""Numbers for the appendix subsection: LaTeX rows for KdV and the largest changes quoted in the text."""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "resolution")


def load(name, key):
    d = json.load(open(os.path.join(OUT, name + ".json")))
    get = {"interp": lambda r, g: r["interp"][g], "interp_native": lambda r, g: r["interp_native"][g],
           "direct": lambda r, g: r[g]["direct"], "native": lambda r, g: r[g]["native"]}[key]
    grids = [g for g in d["0"] if g.isdigit()]
    return grids, np.array([[get(d[s], g) for g in grids] for s in sorted(d)])          # seeds, grids, targets


def f3(m, s):
    dec = 3 if m < 1 else 2
    e = f"{s:.{dec}f}"
    return f"{m:.{dec}f}{{\\scriptsize$\\pm$" + (e if float(e) > 0 else "$<$0." + "0" * (dec - 1) + "1") + "}"


rows = [("ENNO", "kdv_enno", "interp"), ("KNO", "kdv_kno", "interp"), ("OSG-FNO", "kdv_osgfno", "interp"),
        ("OSG-FNO, resampled", "kdv_osgfno", "interp_native")]
data = {lab: load(n, k)[1] for lab, n, k in rows}
for i, t in enumerate(("$t_1$", "$t_{10}$", "$t_{100}$")):
    for lab, *_ in rows:
        a = data[lab][:, :, i]
        print(f"    {lab:20s} & {t} & " + " & ".join(f3(m, s) for m, s in zip(a.mean(0), a.std(0, ddof=1))) + r" \\")
print()
for name in ("kdv_enno", "kdv_kno", "kdv_osgfno"):
    a, b = load(name, "interp")[1].mean(0), load(name, "direct")[1].mean(0)
    print(name, "change of the mean on 256/512 against 128:", np.abs(a[2:] - a[1]).max(0).round(4),
          "| refined reference minus stored, max:", np.abs(a - b).max().round(4))
for m in ("enno", "fno", "osgfno", "kno"):
    for z in (5, 20):
        a = load(f"sh_{m}_noise{z}", "interp")[1]
        p = np.array([v["paper"] for v in json.load(open(os.path.join(OUT, f"sh_{m}_noise{z}.json"))).values()])
        b = load(f"sh_{m}_noise{z}", "direct")[1]
        print("sh", m, z, "max change over grids: mean", np.abs(a.mean(0) - p.mean(0)).max().round(5),
              "single seed", np.abs(a - p[:, None]).max().round(5), "refined", np.abs(b.mean(0) - p.mean(0)).max().round(5))
