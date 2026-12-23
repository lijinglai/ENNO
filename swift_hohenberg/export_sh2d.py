"""Export the APEBench Swift-Hohenberg 2D data (phy_sh, all defaults, num_spatial_dims=2) for the PyTorch baselines.

    source env_jax.sh && python swift_hohenberg/export_sh2d.py
Writes data/sh2d/:
  train.npy     (50, 51, 160, 160) float32   APEBench train trajectories (default seed), frames every dt = 0.1
  test.npy      (30, 201, 160, 160) float32  APEBench test trajectories (default seed)
  half_ref.npy  (30, 160, 160) float32       test states at t = 0.95: same initial conditions rolled out with
                                             dt = 0.05 (frame 19); reference for half-step prediction from frame 9
  meta.json     scenario parameters, grid, protocol, checks
The channel axis of APEBench is dropped. No noise is added (clean data, APEBench as is).
"""
import json
import os

import apebench
import numpy as np

OUT = "data/sh2d"
os.makedirs(OUT, exist_ok=True)

scene = apebench.scenarios.scenario_dict["phy_sh"](num_spatial_dims=2)
train = np.asarray(scene.get_train_data())[:, :, 0].astype(np.float32)
test = np.asarray(scene.get_test_data())[:, :, 0].astype(np.float32)
print("train", train.shape, "test", test.shape, flush=True)

# half-step reference: same test ICs (test_seed, no warm-up in phy_sh), dt halved, internal step kept small
half_scene = apebench.scenarios.scenario_dict["phy_sh"](num_spatial_dims=2, dt=0.05, num_substeps=5,
                                                        test_temporal_horizon=20)
half = np.asarray(half_scene.get_test_data())[:, :, 0].astype(np.float32)        # (30, 21, N, N), t = 0..1
check_ic = float(np.abs(half[:, 0] - test[:, 0]).max())
check_t09 = float(np.linalg.norm(half[:, 18] - test[:, 9]) / np.linalg.norm(test[:, 9]))
print(f"half-step run: IC max diff {check_ic:.2e}, rel. diff at t=0.9 vs default run {check_t09:.2e}", flush=True)
assert check_ic < 1e-6 and check_t09 < 1e-4, "half-step reference does not match the default test run"

np.save(f"{OUT}/train.npy", train)
np.save(f"{OUT}/test.npy", test)
np.save(f"{OUT}/half_ref.npy", half[:, 19])
meta = dict(
    scenario="phy_sh", num_spatial_dims=2, domain_extent=float(scene.domain_extent), num_points=int(scene.num_points),
    dt=float(scene.dt), num_substeps=int(scene.num_substeps), reactivity=float(scene.reactivity),
    critical_number=float(scene.critical_number), polynomial_coefficients=[float(c) for c in scene.polynomial_coefficients],
    train_seed=int(scene.train_seed), test_seed=int(scene.test_seed), grid="x_j = j L / N, j = 0..N-1 (periodic)",
    protocol=dict(eval_start_frame=9, eval_steps=int(test.shape[1] - 10), half_step_time_after_start=0.05,
                  kno_context_frames=10),
    checks=dict(half_ic_max_abs_diff=check_ic, half_rel_diff_t09=check_t09),
)
json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
print(json.dumps(meta, indent=1))
