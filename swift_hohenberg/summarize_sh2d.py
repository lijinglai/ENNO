"""Mean +- std over seeds (ddof = 1) of results/<dir>/<method>_<noise>_s<seed>/summary.json, in percent.

    python3 swift_hohenberg/summarize_sh2d.py [--dir sh2d_main]
"""
import argparse
import glob
import json
import os
import re
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--dir", default="sh2d_main")
a = p.parse_args()
COLS = [("t1/2", "half_step_rel_l2"), ("t1", "1"), ("t3/2", "t32_rel_l2"), ("t2", "2"), ("t5", "5"), ("t10", "10"),
        ("t20", "20"), ("t50", "50"), ("t100", "100"), ("t191", "191"), ("mean1-100", "mean_nRMSE_first100")]
groups = {}
for f in sorted(glob.glob(os.path.join(ROOT, "results", a.dir, "*_s*", "summary.json"))):
    name = os.path.basename(os.path.dirname(f))
    key, seed = re.match(r"(.*)_s(\d+)$", name).groups()
    d = json.load(open(f))
    d = d.get("summary", d)
    groups.setdefault(key, []).append((int(seed), d))


def val(d, k):
    v = d.get("nRMSE_steps", {}).get(k) if k.isdigit() else d.get(k)
    return None if v is None else 100 * v


print("method | seeds | params | " + " | ".join(c for c, _ in COLS))
for key in sorted(groups):
    runs = sorted(groups[key], key=lambda x: x[0])
    cells = []
    for _, k in COLS:
        v = [val(d, k) for _, d in runs]
        v = [x for x in v if x is not None]
        if not v:
            cells.append("-")
        elif len(v) == 1:
            cells.append(f"{v[0]:.4g}")
        else:
            sd_fmt = os.environ.get("SD_FMT", ".2g")      # e.g. SD_FMT=.4f for unrounded values
            mean_fmt = os.environ.get("MEAN_FMT", ".4g")
            cells.append(f"{statistics.mean(v):{mean_fmt}} +- {statistics.stdev(v):{sd_fmt}}")
    print(f"{key} | {[s for s, _ in runs]} | {runs[0][1].get('params')} | " + " | ".join(cells))
