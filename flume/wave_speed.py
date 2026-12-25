"""Crest speed of the main wave in the seven test runs: measured, ENNO (five seeds, steps of one frame) and E-WSINDy, whose
only term u_x is a translation at constant speed. Needs data/flume/Processed_mat.zip and the stored models; writes
results/flume/wave_speed.json.

For every test start the speed is the least-squares slope of the crest position over the 11 frames from the start to 0.2 s
later; the crest is the maximum of a parabola through the seven points around the highest one. The speeds are averaged over
the starts of a run, those of ENNO also over the seeds.

    python flume/wave_speed.py
"""
import argparse
import json
import os

import numpy as np

from soliton_data import FPS, SolitonData, crest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "results", "flume")
p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(ROOT, "data", "flume", "Processed_mat.zip"))
a = p.parse_args()

D = SolitonData(a.data)
n = 10
starts = D.starts("test", n)


class Model:
    """NumPy version of a stored ENNO model without encoder (flume/train_soliton.py), for evaluation only."""

    def __init__(self, run):
        cfg = json.load(open(os.path.join(RUNS, run, "config.json")))
        d, M = cfg["d"], cfg["M"]
        leaves = []
        with open(os.path.join(RUNS, run, "model_best.eqx"), "rb") as f:   # arrays in the order of the model's fields
            while True:
                try:
                    leaves.append(np.asarray(np.load(f, allow_pickle=False), float))
                except (EOFError, ValueError):
                    break
        c_free, theta, W, self.feature_scale, self.out_scale = leaves[0], leaves[1], leaves[2:-2], leaves[-2], leaves[-1]
        self.layers = list(zip(W[::2], W[1::2]))
        c = np.zeros(d + 1)
        c[[j for j in range(d + 1) if j != 2 * M]] = c_free
        c[2 * M] = (-1.0) ** (M + 1) * np.exp(theta)                       # dissipative highest even coefficient
        c /= cfg["k_scale"] ** np.arange(d + 1)
        self.k = 2 * np.pi * np.arange(D.N // 2 + 1) / D.L
        self.g = sum(c[j] * (1j * self.k) ** j for j in range(d + 1))      # symbol per frame
        self.mask = np.arange(D.N // 2 + 1) <= cfg["K"]

    def f(self, z):
        z = z / self.feature_scale
        for j, (w, b) in enumerate(self.layers):
            z = z @ w.T + b
            if j < len(self.layers) - 1:
                z = z / (1 + np.exp(-z))                                   # SiLU
        return z[..., 0] * self.out_scale

    def step(self, u, tau):
        vh = np.exp(tau * self.g) * np.fft.rfft(u, axis=-1) * self.mask
        phi = np.stack([np.fft.irfft((1j * self.k) ** j * vh, n=D.N, axis=-1) for j in range(3)], -1)   # v, v_x, v_xx
        return np.fft.irfft(vh + tau * np.fft.rfft(self.f(phi), axis=-1) * self.mask, n=D.N, axis=-1)

    def rollout(self, u, tau, m):
        """u (starts, points) -> (starts, m + 1, points) on the observed window."""
        out = [D.embed(u).astype(float)]
        for _ in range(m):
            out.append(self.step(out[-1], tau))
        return np.stack(out, 1)[..., :D.n_obs]


def speed(e):
    """(starts, frames, points) -> speed towards the left end of the window in cm/s."""
    t = np.arange(e.shape[1]) / FPS
    return np.array([-np.polyfit(t, crest(x, D.dx)[0], 1)[0] for x in e])


u0 = np.array([D.runs["test"][i][t] for i, t in starts], float)
run = np.array([i for i, _ in starts])
measured = np.array([D.runs["test"][i][t:t + n + 1] for i, t in starts], float)
pred = [Model(f"mw_d4_s{s}").rollout(u0, 1, n) for s in range(5)]
stored = np.load(os.path.join(RUNS, "mw_d4_s0", "test_predictions.npz"))
dev = max(np.abs(pred[0][j, 1:] - stored[f"s{j}_p1"]).max() for j in range(len(starts)))
assert dev < 1e-4, dev                                                     # cm; the stored predictions are in single precision
by_run = lambda v: np.array([v[run == i].mean() for i in range(7)])
v = by_run(speed(measured))
enno = np.array([by_run(speed(q)) for q in pred])
ews = np.mean([json.load(open(os.path.join(RUNS, f"mw_ewsindy_s{s}", "summary.json")))["identified"]["D_x(u)"] * FPS
               for s in range(5)])
height = by_run(np.median([crest(x, D.dx)[1] for x in measured], axis=1))
d_enno, d_ews = np.abs(enno.mean(0) - v), np.abs(ews - v)
print("run  crest height (cm)  measured  ENNO (mean, sd over seeds)   [speeds in cm/s]")
for i in range(7):
    print(f"{i + 1:3d}  {height[i]:17.2f}  {v[i]:8.2f}  {enno[:, i].mean():8.2f} {enno[:, i].std(ddof=1):5.2f}")
print(f"mean difference from the measured speed over the runs: ENNO {d_enno.mean():.2f} cm/s ({100 * (d_enno / v).mean():.1f}%), "
      f"E-WSINDy {d_ews.mean():.2f} cm/s at the constant speed {ews:.2f} cm/s")
with open(os.path.join(RUNS, "wave_speed.json"), "w", newline="\n") as f:
    json.dump(dict(crest_height_cm=height.tolist(), measured=v.tolist(), enno_seeds=enno.tolist(), ewsindy=float(ews),
                   mean_abs_diff=dict(enno=float(d_enno.mean()), ewsindy=float(d_ews.mean()))), f, indent=1)
