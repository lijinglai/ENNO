"""LaTeX rows of the IR069 tables (MSE x 1e-2, units of the training variance): mean and sample standard deviation over
the training seeds of the pooled MSE over the 2,439 test events, from results/sevir/ir069f_*/test_best.json.

    python sevir/table_ir069f.py
"""
import glob
import json
import os

import numpy as np

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "sevir")
I = [0, 1, 2, 3, 5, 11]                      # leads 5, 10, 15, 20, 30, 60 min


def load(n, k, fn="test_best.json"):
    ds = sorted(glob.glob(os.path.join(R, f"ir069f_{n}_s[0-9]"))) or [os.path.join(R, f"ir069f_{n}")]
    a = np.array([json.load(open(os.path.join(d, fn)))["anylead"][k]["mse"] for d in ds]) * 100
    return np.concatenate([a[:, I], a.mean(1, keepdims=True)], axis=1)


def tex(lab, a, sd=True):
    m = a.mean(0)
    if len(a) == 1 or not sd:
        return f"    {lab} & " + " & ".join(f"{x:.2f}" for x in m) + r" \\"
    s = a.std(0, ddof=1)
    return f"    {lab} & " + " & ".join(f"{x:.2f}{{\\scriptsize$\\pm${y:.2f}}}" for x, y in zip(m, s)) + r" \\"


pers = np.array(json.load(open(os.path.join(R, "ir069f_encrec_s1", "test_persistence.json")))["anylead"]["5min"]["mse"]) * 100
pers = np.append(pers[I], pers.mean())[None]
print("% main table (ten input frames)")
print(tex("ENNO & 12.3k", load("encrec_couple", "10min")))
print(tex("OSG-FNO & 12.9k", load("osg10w4m7", "30min")))
print(tex("OSG-FNO & 84k", load("osg10", "30min")))
print(tex("KNO & 74k", load("kno", "10min+interp")))
print(tex("ConvLSTM & 740k", load("convlstm", "10min+interp")))
print(tex("NOMAD & 474k", load("nomad", "direct")))
print(tex("Persistence & ---", pers))
print("% ablation (means)")
for lab, n in (("main", "encrec_couple"), ("independent fields", "encrec"), ("no recon", "enc_couple"),
               ("one frame, enc", "enc1rec_couple"), ("one frame, no enc", "noenc"),
               ("one frame, no enc, w74", "noencw74")):
    a = load(n, "10min")
    print(tex(f"{lab} ({len(a)} seeds)", a, sd=False))
print("% main model, other prediction steps")
for k in ("5min", "10min", "15min", "20min", "30min", "60min"):
    print(tex(f"step {k}", load("encrec_couple", k), sd=False))
print("% one or two input frames")
print(tex("OSG-FNO & 84k", load("osgfno", "60min")))
print(tex("ENNO, no encoder--decoder & 2.0k", load("noenc", "10min")))
print(tex("KNO & 74k", load("kno1", "10min+interp")))
print(tex("pysteps", load("pysteps", "pysteps")))
print(tex("TI-DeepONet & 575k", load("tideeponet", "60min")))
print(tex("E-WSINDy & 13 terms", load("ewsindy_sel", "ewsindy")))
print("% ConvLSTM after 50,000 updates")
print(tex("ConvLSTM final", load("convlstm", "10min+interp", "test_final.json")))
