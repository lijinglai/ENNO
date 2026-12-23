"""t_{3/2} reference for an exported 2D case: test frame START advanced by three dt/2 steps of APEBench's reference
stepper (scenario defaults, dt halved). Checks: one step vs half_ref.npy, two steps vs test frame START+1.

    source env_jax.sh && python swift_hohenberg/make_t32_ref.py --case sh2d
Writes data/<case>/t32_ref.npy (S, N, N) float32 and adds the checks to data/<case>/meta.json.
"""
import argparse
import json
import os

import apebench
import jax
import jax.numpy as jnp
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--case", default="sh2d")
a = p.parse_args()
d = os.path.join("data", a.case)
meta = json.load(open(os.path.join(d, "meta.json")))
start = meta["protocol"]["eval_start_frame"]
test = np.load(os.path.join(d, "test.npy"), mmap_mode="r")
half_ref = np.load(os.path.join(d, "half_ref.npy"))

scene = apebench.scenarios.scenario_dict[meta["scenario"]](num_spatial_dims=meta["num_spatial_dims"])
half_scene = apebench.scenarios.scenario_dict[meta["scenario"]](num_spatial_dims=meta["num_spatial_dims"],
                                                                dt=0.5 * float(scene.dt))
step = jax.jit(jax.vmap(half_scene.get_ref_stepper()))
u = jnp.asarray(np.asarray(test[:, start])[:, None])
states = []
for _ in range(3):
    u = step(u)
    states.append(np.asarray(u[:, 0], np.float32))
rel = lambda x, y: float(np.linalg.norm(x - y) / np.linalg.norm(y))
checks = dict(t32_one_half_vs_half_ref=rel(states[0], half_ref),
              t32_two_half_vs_frame_plus1=rel(states[1], np.asarray(test[:, start + 1])))
print("checks", checks, flush=True)
assert checks["t32_two_half_vs_frame_plus1"] < 1e-2, "t_3/2 reference does not match the stored trajectory"
np.save(os.path.join(d, "t32_ref.npy"), states[2])
meta.setdefault("checks", {}).update(checks)
meta["protocol"]["t32_time_after_start"] = 1.5 * float(scene.dt)
json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
print("saved", os.path.join(d, "t32_ref.npy"), states[2].shape)
