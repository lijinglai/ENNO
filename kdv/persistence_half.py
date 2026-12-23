"""Persistence at t_{1/2} on KdV: relative L2 (%) of test frame 9 against the t_{1/2} reference, mean over trajectories.

    source env_torch.sh && python kdv/persistence_half.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kdv.common import S0, load, rel_l2  # noqa: E402

_, _, _, test, half_ref = load()
print(f"persistence t_1/2: {float(rel_l2(test[:, S0].astype(np.float64), half_ref).mean() * 100):.4f}%")
