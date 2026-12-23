"""Shared helpers for the PyTorch baselines on APEBench Swift-Hohenberg 2D (data from export_sh2d.py).

The baseline networks come from third_party/ and baselines/; the runners in this folder share the training budget
(10000 optimiser steps, final model, no early stopping).
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.environ.get("CASE2D", "sh2d")          # data/<CASE>
DATA = os.path.join(ROOT, "data", CASE)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STEPS = 10000


def add_path(sub):
    p = os.path.join(ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)


def load_data():
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    train = np.load(os.path.join(DATA, "train.npy"))            # (50, 51, N, N)
    test = np.load(os.path.join(DATA, "test.npy"))              # (30, 201, N, N)
    return meta, train, test


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def real_param_count(model):
    """Number of real parameters; a complex weight counts as two (as in APEBench/pdequinox)."""
    return int(sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters()))


def norm_coords_2d(N):
    """Periodic grid x_j = j/N in [0, 1)^2, flattened row-major like u.reshape(-1): (N*N, 2)."""
    x = torch.arange(N, dtype=torch.float32) / N
    X, Y = torch.meshgrid(x, x, indexing="ij")
    return torch.stack([X.reshape(-1), Y.reshape(-1)], dim=-1)


RESULTS = os.environ.get("RESULTS2D", CASE)        # results/<RESULTS>; e.g. RESULTS2D=sh2d_main


def run_dir(method, seed):
    d = os.path.join(ROOT, "results", RESULTS, f"{method}_s{seed}")
    os.makedirs(d, exist_ok=True)
    return d


def save_prediction(method, seed, pred, half, info, t32=None):
    """pred: (30, H, N, N) rollout from test frame 9; half, t32: (30, N, N) or None (states dt/2 and 3 dt/2 after
    frame 9). Scored later by score_external.py."""
    d = run_dir(method, seed)
    arrays = dict(pred=np.asarray(pred, np.float32))
    if half is not None:
        arrays["half"] = np.asarray(half, np.float32)
    if t32 is not None:
        arrays["t32"] = np.asarray(t32, np.float32)
    np.savez(os.path.join(d, "pred.npz"), **arrays)
    info = dict(info, method=method, seed=seed)
    json.dump(info, open(os.path.join(d, "info.json"), "w"), indent=1)
    print(f"saved {d}/pred.npz  {info}", flush=True)
    return d


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self):
        return round(time.time() - self.t0, 1)
