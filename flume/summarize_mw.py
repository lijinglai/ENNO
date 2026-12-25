"""Tables of the wave-flume example from results/flume/mw_<run>_s<seed>/summary.json: error E_mw in percent at single lead
times with steps of one frame (0.02 s) and of two frames (0.04 s), and the error of the crest position in mm after 0.2 s;
mean and sample standard deviation over the seeds.

    python flume/summarize_mw.py
"""
import glob
import json
import os

import numpy as np

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "flume")
# label, run name, key of the predictions in summary.json["main_wave"] (without _step1 / _step2)
METHODS = [("ENNO", "mw_d4", "enno"), ("TI-DeepONet", "mw_tideeponet", "tideeponet"), ("E-WSINDy", "mw_ewsindy", "ewsindy"),
           ("OSG-FNO", "mw_osgfno", "osgfno"), ("KNO", "mw_kno", "kno"), ("NOMAD", "mw_nomad", "nomad"),
           ("Translation", "mw_translation", "translation"), ("Persistence", "mw_d4", "persistence")]
ABLATION = [("d = 1", "mw_d1"), ("d = 2", "mw_d2"), ("d = 3", "mw_d3"), ("d = 4", "mw_d4"), ("steps {2}", "mw_d4_t2"),
            ("steps {2, 10}", "mw_d4_t2_10"), ("steps {2, 4, 10}", "mw_d4_t2_4_10"), ("encoder-decoder, ten frames", "mw_enc_d4")]


def row(run, key):
    files = sorted(glob.glob(os.path.join(RUNS, f"{run}_s[0-9]", "summary.json"))) or [os.path.join(RUNS, run, "summary.json")]
    vals = []
    for f in files:
        d = json.load(open(f))["main_wave"]
        one, two = d[f"{key}_step1"], d[f"{key}_step2"]
        at = lambda b, lead, q: b[q][int(np.argmin(np.abs(np.array(b["lead_s"]) - lead)))]
        vals.append([100 * at(one, 0.02, "E_mw"), 100 * at(one, 0.1, "E_mw"), 100 * at(one, 0.2, "E_mw"),
                     100 * at(two, 0.2, "E_mw"), 10 * at(one, 0.2, "crest_pos_cm")])
    v = np.array(vals)
    return len(files), v.mean(0), v.std(0, ddof=1) if len(files) > 1 else 0 * v[0]


print(f"{'':30s} seeds  {'1 frame: 0.02 s':>16s} {'0.1 s':>16s} {'0.2 s':>16s} {'2 frames: 0.2 s':>16s} {'crest (mm)':>16s}")
for label, run, key in METHODS + [(a, b, "enno") for a, b in ABLATION]:
    n, m, s = row(run, key)
    print(f"{label:30s} {n:5d}  " + " ".join(f"{a:8.2f} +- {b:4.2f}" for a, b in zip(m, s)))
