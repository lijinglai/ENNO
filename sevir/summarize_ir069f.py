"""Test MSE of the IR069 runs (units of the training variance), mean +- sample SD over seeds, x 1e-2.

Reads results/sevir/ir069f_<name>_s*/test_best.json; for every test step size prints the leads 5, 10, 15, 20, 30, 60 min
and the mean over the twelve leads 5..60 min.
"""
import glob
import json
import os

import numpy as np

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "sevir")
LEADS = (5, 10, 15, 20, 30, 60)
NAMES = ("encrec_couple", "enc_couple", "enc1rec_couple", "encrec", "enc", "noenc", "noencw74", "enc1", "enc1rec", "osg10",
         "osg10w4m7", "kno", "kno1", "osgfno", "convlstm", "pysteps", "tideeponet", "nomad", "ewsindy", "ewsindy_sel")


def row(vals):
    v = np.array(vals) * 100
    sd = v.std(0, ddof=1) if len(v) > 1 else np.full(v.shape[1], np.nan)
    return " ".join(f"{m:7.3f}+-{s:5.3f}" for m, s in zip(v.mean(0), sd))


for n in NAMES:
    dirs = sorted(glob.glob(os.path.join(RES, f"ir069f_{n}_s[0-9]"))) or \
        [os.path.join(RES, f"ir069f_{n}")]
    res = {}
    par, tmin, best = [], [], []
    for d in dirs:
        r = json.load(open(os.path.join(d, "test_best.json")))
        for k, v in r["anylead"].items():
            i = [v["lead_min"].index(float(L)) for L in LEADS]
            res.setdefault(k, []).append([v["mse"][j] for j in i] + [float(np.mean(v["mse"]))])
        s = json.load(open(os.path.join(d, "summary.json")))
        par.append(s.get("params"))
        tmin.append(s.get("train_time_min"))
        best.append(s.get("best_update"))
    print(f"== {n}: {len(dirs)} run(s), params {sorted(set(map(str, par)))}, train min {tmin}, best update {best}")
    for k, v in res.items():
        print(f"   {k:>13}  {row(v)}")
pers = json.load(open(os.path.join(RES, "ir069f_encrec_s1", "test_persistence.json")))["anylead"]
for k, v in pers.items():
    print("== persistence", row([[v["mse"][v["lead_min"].index(float(L))] for L in LEADS] + [float(np.mean(v["mse"]))]]))
