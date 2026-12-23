"""Print the learned symbol coefficients (g alone) per seed.

KdV: results/kdv/<variant>_s<seed>/summary.json (learned_c = c_0..c_d of g(k) = sum c_n (ik)^n).
SH-2d: results/sh2d_main/effective_coefs.json (rows[...]["g"], even multi-indices only) if present.
Standard library only.

    python analysis/print_symbol_coefs.py
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

print("=== KdV variants found (results/kdv/enno*_s0)")
for d in sorted(glob.glob(os.path.join(ROOT, "results", "kdv", "enno*_s0"))):
    print("  ", os.path.basename(d)[:-3])

for d in sorted(glob.glob(os.path.join(ROOT, "results", "kdv", "enno*_s0"))):
    variant = os.path.basename(d)[:-3]
    rows = []
    for s in range(5):
        f = os.path.join(ROOT, "results", "kdv", f"{variant}_s{s}", "summary.json")
        if not os.path.exists(f):
            continue
        j = json.load(open(f))
        c = j.get("learned_c") or j.get("coefficients") or j.get("c_physical")
        if c is None:
            continue
        if isinstance(c, dict):
            c = [c[k] for k in sorted(c)]
        rows.append((s, [float(x) for x in c]))
    if rows:
        print(f"--- {variant}")
        for s, c in rows:
            print(f"   seed {s}: " + " ".join(f"{x:+.6f}" for x in c))

f = os.path.join(ROOT, "results", "sh2d_main", "effective_coefs.json")
print("=== SH-2d", "(found)" if os.path.exists(f) else "(effective_coefs.json not found)")
if os.path.exists(f):
    j = json.load(open(f))
    for tag, rows in j.items():
        if tag.startswith("ewsindy"):
            continue
        print(f"--- {tag}")
        for rw in rows:
            print(f"   seed {rw['seed']}: g " + " ".join(f"{k}={v:+.5f}" for k, v in rw["g"].items())
                  + " | eff " + " ".join(f"{k}={v:+.5f}" for k, v in rw["eff"].items()))
