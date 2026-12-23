"""Mean +- std over seeds of the scored KdV runs (results/kdv/<method>_s<seed>/summary.json).
    python kdv/summarize.py METHOD [METHOD ...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kdv.common import RESULTS  # noqa: E402

keys = ("t_1/2", "t_1", "t_5", "t_10")
print(f"{'':48s}" + "".join(f"{k:>16s}" for k in keys) + "   per-seed t_5 / t_10")
for m in sys.argv[1:]:
    v = []
    for s in range(10):
        f = os.path.join(RESULTS, f"{m}_s{s}", "summary.json")
        if os.path.exists(f):
            j = json.load(open(f))["rel_l2_percent_mean_se"]
            v.append([j[k][0] if k in j else np.nan for k in keys])
    v = np.array(v)
    sd = v.std(0, ddof=1) if len(v) > 1 else np.zeros(4)
    print(f"{m + f' (n={len(v)})':48s}" + "".join(f"{x:9.3f}+-{y:.3f}" for x, y in zip(v.mean(0), sd))
          + "   " + " ".join(f"{a:.3f}/{b:.3f}" for a, b in v[:, 2:]))
