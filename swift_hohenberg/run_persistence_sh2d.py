"""Persistence reference on an exported 2D case: every prediction (rollout, half step, t_{3/2}) is test frame 9.

    CASE2D=sh2d RESULTS2D=sh2d_main python swift_hohenberg/run_persistence_sh2d.py
"""
import numpy as np

from sh2d_common import load_data, save_prediction

meta, _, test = load_data()
s0 = meta["protocol"]["eval_start_frame"]
H = test.shape[1] - 1 - s0
u0 = np.asarray(test[:, s0], np.float32)
pred = np.repeat(u0[:, None], H, axis=1)
save_prediction("persistence", 0, pred, u0, dict(params=0, train_time_s=0.0), t32=u0)
