"""Score a rollout saved by a PyTorch baseline with the APEBench metric code (run in the JAX env).

    source env_jax.sh && python swift_hohenberg/score_external.py RUN_DIR [--keep]
RUN_DIR must contain pred.npz (pred: (30, 191, 160, 160); optional half: (30, 160, 160)) and info.json
(method, seed, params, train time, ...). Writes RUN_DIR/summary.json and metrics.npz; deletes pred.npz
unless --keep.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # project root, for `enno`

import apebench  # noqa: E402
import numpy as np  # noqa: E402

from enno.scoring import score_rollout  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("run_dir")
p.add_argument("--data", default="data/sh2d")
p.add_argument("--keep", action="store_true")
a = p.parse_args()

meta = json.load(open(os.path.join(a.data, "meta.json")))
scene = apebench.scenarios.scenario_dict[meta["scenario"]](num_spatial_dims=meta["num_spatial_dims"])
test = np.load(os.path.join(a.data, "test.npy"), mmap_mode="r")
half_ref = np.load(os.path.join(a.data, "half_ref.npy"))
t32_file = os.path.join(a.data, "t32_ref.npy")
t32_ref = np.load(t32_file) if os.path.exists(t32_file) else None
z = np.load(os.path.join(a.run_dir, "pred.npz"))
info = json.load(open(os.path.join(a.run_dir, "info.json")))
s = score_rollout(scene, z["pred"], np.asarray(test), meta["protocol"]["eval_start_frame"], meta["dt"], a.run_dir,
                  half_pred=z["half"] if "half" in z.files else None, half_ref=half_ref, extra=info,
                  t32_pred=z["t32"] if "t32" in z.files else None, t32_ref=t32_ref)
print(json.dumps(s, indent=1))
if not a.keep:
    os.remove(os.path.join(a.run_dir, "pred.npz"))
