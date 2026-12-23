"""Common scoring for all methods (ENNO, APEBench networks, PyTorch baselines) on an APEBench scenario.

Protocol: rollouts start from test frame `start` (default 9, so that KNO has 10 frames of context) and are
compared with test frames start+1 ... end using the APEBench metric code (scene.perform_tests_on_rollout).
Optionally a half-step prediction (time dt/2 after the start frame) and a t_{3/2} prediction (3 dt/2 after it)
are compared with reference states.
"""
import json
import os

import numpy as np


def _rel_l2(p, r):
    p = np.asarray(p, np.float32).reshape(len(r), -1)
    r = np.asarray(r, np.float32).reshape(len(r), -1)
    return float(np.mean(np.linalg.norm(p - r, axis=1) / np.linalg.norm(r, axis=1)))


def score_rollout(scene, pred, test, start, dt, out_dir, half_pred=None, half_ref=None, extra=None,
                  t32_pred=None, t32_ref=None):
    """pred: (S, H, N[, N]) or (S, H, 1, N[, N]) rollout from test[:, start]; test: (S, T+1, ...) incl. frame 0.
    Writes out_dir/metrics.npz and out_dir/summary.json (merging `extra`) and returns the summary dict."""
    nd = int(scene.num_spatial_dims)
    add_channel = lambda a: a[:, :, None] if a.ndim == 2 + nd else a     # APEBench layout (S, T, C, N...)
    pred = add_channel(np.asarray(pred, np.float32))
    test = add_channel(np.asarray(test, np.float32))
    H = pred.shape[1]
    ref = test[:, start + 1:start + 1 + H]
    assert ref.shape == pred.shape, f"prediction {pred.shape} vs reference {ref.shape}"
    metrics = {k: np.asarray(v)[0] for k, v in scene.perform_tests_on_rollout(pred, ref).items()}
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "metrics.npz"), **metrics)

    summary = dict(extra or {})
    summary.update(dt=float(dt), eval_start_frame=int(start), eval_steps=int(H),
                   finite_rollout=bool(np.isfinite(pred).all()))
    nr = metrics["mean_nRMSE"]
    summary["nRMSE_steps"] = {str(s): float(nr[s - 1]) for s in (1, 2, 5, 10, 20, 50, 100, 150, H) if s <= H}
    summary["mean_nRMSE_first100"] = float(np.nanmean(nr[:100]))
    summary["mean_nRMSE_all"] = float(np.nanmean(nr))
    if "mean_correlation" in metrics:
        co = metrics["mean_correlation"]
        below = np.nonzero(~(co >= 0.8))[0]
        summary["time_corr_ge_0.8"] = float((below[0] if below.size else H) * dt)
    if half_pred is not None and half_ref is not None:
        summary["half_step_rel_l2"] = _rel_l2(half_pred, half_ref)
    if t32_pred is not None and t32_ref is not None:                  # 1.5 dt after the start frame
        summary["t32_rel_l2"] = _rel_l2(t32_pred, t32_ref)
    json.dump(dict(summary=summary), open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    return summary
