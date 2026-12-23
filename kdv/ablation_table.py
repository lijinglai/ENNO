"""KdV ablation summary: t_{1/2}, t_1, t_{3/2} ("step" inference), t_10, t_100 (mean +- std over seeds, %) for the
main ENNO configuration and its ablations, from results/kdv/{<m>_s*/summary.json, t32_<m>.json, long_<m>.npz}.

    python kdv/ablation_table.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kdv.common import RESULTS  # noqa: E402

B = "enno_roll10_t12_nt50_w32d3_silu"
ROWS = [("main {tau, 2tau}", B), ("{tau}", "enno_roll10_t1_nt50_w32d3_silu"),
        ("{tau, 5tau}", "enno_roll10_t15_nt50_w32d3_silu"), ("{tau, 2tau, 5tau}", "enno_roll10_t125_nt50_w32d3_silu"),
        ("no noise", B + "_clean"), ("d=1 identity", B + "_deg1"), ("d=1 M=4", B + "_deg1_lat4"),
        ("d=3 M=4", B + "_deg3_lat4")]


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():7.3f} +- {v.std(ddof=1) if len(v) > 1 else 0:.3f}" if len(v) else "      -        "


for label, m in ROWS:
    half, t1, t10, seeds = [], [], [], []
    for s in range(5):
        f = os.path.join(RESULTS, f"{m}_s{s}", "summary.json")
        if os.path.exists(f):
            d = json.load(open(f))["rel_l2_percent_mean_se"]
            half.append(d["t_1/2"][0]); t1.append(d["t_1"][0]); t10.append(d["t_10"][0]); seeds.append(s)
    f32 = os.path.join(RESULTS, f"t32_{m}.json")
    t32 = json.load(open(f32))["t_3_2"]["step"] if os.path.exists(f32) else []
    fl = os.path.join(RESULTS, f"long_{m}.npz")
    t100 = np.load(fl)["err"][:, 99] if os.path.exists(fl) else []
    print(f"{label:18s} seeds {len(seeds)}  t1/2 {ms(half)}  t1 {ms(t1)}  t3/2 {ms(t32)}  t10 {ms(t10)}  t100 {ms(t100)}")
