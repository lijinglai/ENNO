"""Mean +- std over the five seeds of results/resolution/*.json.   python resolution/summarize.py [case]"""
import glob
import json
import os
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "resolution")
case = sys.argv[1] if len(sys.argv) > 1 else ""
for f in sorted(glob.glob(os.path.join(OUT, case + "*.json"))):
    d = json.load(open(f))
    seeds = sorted(d)
    grids = [g for g in d[seeds[0]] if g.isdigit()]
    ms = lambda get: " | ".join(f"{m:8.4f} +- {s:6.4f}" for m, s in zip(np.mean([get(d[x]) for x in seeds], 0),
                                                                       np.std([get(d[x]) for x in seeds], 0, ddof=1)))
    print(f"\n{os.path.basename(f)[:-5]}  ({len(seeds)} seeds)   t_1 | t_10 | t_100, relative L2 error in %")
    print("  paper protocol             ", ms(lambda r: r["paper"]))
    for name, get in (("fine reference, direct", lambda r, g: r[g]["direct"]),
                      ("fine ref., model on native", lambda r, g: r[g]["native"]),
                      ("stored data interpolated", lambda r, g: r["interp"][g]),
                      ("stored, model on native", lambda r, g: r["interp_native"][g])):
        if name == "stored, model on native" and "interp_native" not in d[seeds[0]]:
            continue
        for g in grids:
            print(f"  {name:27s} {g:>4s}", ms(lambda r: get(r, g)))
