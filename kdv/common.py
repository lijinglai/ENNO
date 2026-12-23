"""Data loading and scoring for the KdV experiments.

Data (data/kdv/, written by kdv/gen_data.py, see data/README.md): train_dt1e-3.npy (2030, 1001, 128) and
val_dt1e-3.npy (50, 1001, 128) carry i.i.d. Gaussian noise at 5% of each trajectory's own std; test_dt5e-4.npy
(200, 2001, 128) is clean.

Protocol: every method is conditioned on test frame t0 = frame 9 (KNO's ten-frame context) and scored at t_{1/2},
t_1, t_5, t_10 (steps of 1e-3) by the relative L2 error in percent, mean +- standard error over the 200 test
trajectories. The test file stores frames every 5e-4, so frame j of the 1e-3 grid is test[:, 2 j] and t_{1/2} is
test[:, 2 * 9 + 1].
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "kdv")
RESULTS = os.path.join(ROOT, "results", "kdv")
MODELS = RESULTS + "_models"                       # checkpoints of KNO, TI-DeepONet and NOMAD
S0, H = 9, 10


def load():
    """train (2030, 1001, N) and val (50, 1001, N) with noise; test frames on the 1e-3 grid (200, 1001, N) and
    the clean t_{1/2} targets (200, N)."""
    meta = dict(L=10.0, N=128, out_dt=dict(train=1e-3, val=1e-3, test=5e-4))
    train = np.load(os.path.join(DATA, "train_dt1e-3.npy"))
    val = np.load(os.path.join(DATA, "val_dt1e-3.npy"))
    test_fine = np.load(os.path.join(DATA, "test_dt5e-4.npy"))
    return meta, train, val, test_fine[:, ::2], test_fine[:, 2 * S0 + 1]


def load_clean():
    """noise-free train and validation trajectories (training without noise)."""
    return (np.load(os.path.join(DATA, "train_clean_dt1e-3.npy")),
            np.load(os.path.join(DATA, "val_clean_dt1e-3.npy")))


def rel_l2(pred, ref):
    return np.linalg.norm(pred - ref, axis=-1) / np.linalg.norm(ref, axis=-1)


def score(method, seed, pred, half, test, half_ref, info):
    """pred: (200, H, N) predictions of frames S0+1..S0+H; half: (200, N) prediction at t0 + dt/2."""
    err = rel_l2(pred, test[:, S0 + 1:S0 + 1 + H]) * 100                     # (200, H) in %
    eh = rel_l2(half, half_ref) * 100
    se = lambda e: float(e.std(ddof=1) / np.sqrt(len(e)))
    summ = {"t_1/2": [float(eh.mean()), se(eh)]}
    for k in (1, 5, 10):
        summ[f"t_{k}"] = [float(err[:, k - 1].mean()), se(err[:, k - 1])]
    out = dict(method=method, seed=seed, rel_l2_percent_mean_se=summ,
               rel_l2_percent_steps=[float(v) for v in err.mean(0)], finite=bool(np.isfinite(pred).all()), **info)
    d = os.path.join(RESULTS, f"{method}_s{seed}")
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "pred.npz"), pred=pred.astype(np.float32), half=half.astype(np.float32))
    json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1)
    print(method, "seed", seed, " ".join(f"{k} {v[0]:.3f}+-{v[1]:.3f}%" for k, v in summ.items()), flush=True)
    return d
