"""Write the weights of the main KdV and Swift-Hohenberg ENNO models (five seeds) and the test states at frame 9 as
plain .npz / .npy files in results/analysis/weights/, for stability_states.py and stability_constants.py, which need
numpy only.

    source env_jax.sh && python analysis/export_weights.py
"""
import json
import os

import numpy as np

from models import KDV_RUN, OUT, ROOT, load_kdv, load_sh

W = os.path.join(OUT, "weights")
os.makedirs(W, exist_ok=True)


def layers(model):
    out = {}
    for j, layer in enumerate(model.mlp.layers):
        out[f"weight_{j}"], out[f"bias_{j}"] = np.asarray(layer.weight), np.asarray(layer.bias)
    return out


np.save(os.path.join(W, "states_kdv.npy"), np.load(os.path.join(ROOT, "data", "kdv", "test_t0.009_dt1e-4.npy"))[:, 0])
for seed in range(5):
    m, _ = load_kdv(KDV_RUN.format(steps="t12", seed=seed))
    np.savez_compressed(os.path.join(W, f"kdv_s{seed}.npz"), coefficients=np.asarray(m.coefficients()),
                        feat_scale=np.asarray(m.feat_scale), out_scale=np.asarray(m.out_scale), **layers(m))

meta = json.load(open(os.path.join(ROOT, "data", "sh2d", "meta.json")))
test = np.load(os.path.join(ROOT, "data", "sh2d", "test.npy"), mmap_mode="r")
np.save(os.path.join(W, "states_sh.npy"), np.asarray(test[:, 9], np.float32))
for seed in range(5):
    m, _ = load_sh(os.path.join(ROOT, "results", "sh2d_main", f"enno_noise5_s{seed}"), meta["domain_extent"],
                   meta["num_points"])
    np.savez_compressed(os.path.join(W, f"sh_s{seed}.npz"),
                        **{k: np.asarray(getattr(m, k)) for k in ("p_free", "theta", "q", "feat_scale", "out_scale",
                                                                  "free_idx", "top_idx", "feat_idx")}, **layers(m))
print("written", W)
