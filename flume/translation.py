"""Translation reference of the flume table: the periodic initial frame is shifted at the speed sqrt(g0 (h0 + A0)) of a
solitary wave, with g0 = 981 cm/s^2, the water depth h0 = 3.2 cm and the crest height A0 in that frame. Test starts and
error measures as in flume/train_soliton.py. Needs data/flume/Processed_mat.zip; writes
results/flume/mw_translation/summary.json, which flume/summarize_mw.py reads.

    python flume/translation.py
"""
import argparse
import json
import os

import numpy as np

from soliton_data import FPS, G0, H0, SolitonData, crest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "results", "flume")
p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(ROOT, "data", "flume", "Processed_mat.zip"))
a = p.parse_args()

D = SolitonData(a.data)
n = 10                                                                      # frames predicted from every start (0.2 s)
starts = D.starts("test", n)
u0 = np.array([D.runs["test"][i][t] for i, t in starts], float)
tgt = np.array([D.runs["test"][i][t + 1:t + n + 1] for i, t in starts], float)             # (starts, frames, points)
A = np.array([D.amp["test"][i] for i, _ in starts])[:, None]
lead = np.arange(1, n + 1) / FPS


def errors(pred):
    """Means over the starts for every lead time, as wave_metrics in flume/train_soliton.py."""
    xc = D.xo[np.argmax(tgt, -1)]
    win = np.abs(D.xo - xc[..., None]) <= 2 * D.lam
    mw = np.sqrt((win * (pred - tgt) ** 2).sum(-1) / win.sum(-1)) / A
    pos = np.abs(D.xo[np.argmax(pred, -1)] - xc)
    height = np.abs(pred.max(-1) - tgt.max(-1)) / A
    return mw.mean(0), pos.mean(0), height.mean(0)


def entry(e, j):
    return dict(lead_s=lead[j].round(2).tolist(), n=len(starts), E_mw=e[0][j].tolist(), crest_pos_cm=e[1][j].tolist(),
                crest_height=e[2][j].tolist())


# same starts and error measures as the trained models: persistence agrees with the stored values
ref = json.load(open(os.path.join(RUNS, "mw_d4_s0", "summary.json")))["main_wave"]["persistence_step1"]
assert ref["n"] == len(starts) and np.allclose(errors(np.repeat(u0[:, None], n, 1))[0], ref["E_mw"], rtol=1e-5)

speed = np.sqrt(G0 * (H0 + crest(u0, D.dx)[1]))                             # cm/s, towards the left end of the window
k = 2 * np.pi * np.arange(D.N // 2 + 1) / D.L
uh = np.fft.rfft(D.embed(u0), axis=-1)
pred = np.stack([np.fft.irfft(uh * np.exp(1j * k * (speed * s)[:, None]), n=D.N, axis=-1)[:, :D.n_obs] for s in lead], 1)
e = errors(pred)
out = os.path.join(RUNS, "mw_translation")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "summary.json"), "w", newline="\n") as f:
    json.dump(dict(main_wave=dict(translation_step1=entry(e, np.arange(n)), translation_step2=entry(e, np.arange(1, n, 2)))),
              f, indent=1)
print(f"{len(starts)} starts, speeds {speed.min():.1f} to {speed.max():.1f} cm/s")
print("E_mw (%) at 0.02, 0.1, 0.2 s:", np.round(100 * e[0][[0, 4, 9]], 2), "  crest position (mm) at 0.2 s:", round(10 * e[1][9], 2))
