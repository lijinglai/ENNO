"""Long-horizon scoring of saved OSG-FNO runs (results/kdv/<method>_s<seed>/model.pt, train_osgfno.py):
from test frame 9 up to --steps, relative L2 error (%) per step, mean over the 200 test trajectories, two inferences:
  auto  steps of dt;
  jump  the largest trained step K dt chained: k dt = (k // K) jumps of K dt + one jump of (k % K) dt.
Output: results/kdv/long_<method>_{auto,jump}.npz (err: seeds x steps) and printed mean curves.

    source env_torch.sh && python kdv/eval_osg_long.py --method osgfno_A_w22m24_b512_sg1 --steps 200
"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "baselines"))
sys.path.insert(0, ROOT)
from osg_fno_1d import OSG_FNO_1d  # noqa: E402

from kdv.common import RESULTS, S0, load, rel_l2  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--method", required=True)
p.add_argument("--seeds", default="0,1,2,3,4")
p.add_argument("--steps", type=int, default=100)
a = p.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
meta, _, _, test, _ = load()
dt = meta["out_dt"]["train"]
ref = test[:, S0 + 1:S0 + 1 + a.steps]
out = {"auto": [], "jump": []}
for s in [int(x) for x in a.seeds.split(",")]:
    c = torch.load(os.path.join(RESULTS, f"{a.method}_s{s}", "model.pt"), map_location=dev, weights_only=False)
    cfg, K = c["config"], c["config"]["max_k"]
    tmin, tmax = c["tmin"], c["tmax"]
    vmin, vmax = c["vmin"].to(dev), c["vmax"].to(dev)
    ur, um = vmax - vmin, 0.5 * (vmax + vmin)
    m = OSG_FNO_1d(cfg["modes"], cfg["width"], cfg["depth"], tmin, tmax).to(dev)
    m.load_state_dict(c["model_state"]); m.eval()

    def jump(u, tau):
        un = 2 * (u - um) / ur
        tn = torch.full_like(un, 2 * (tau - 0.5 * (tmax + tmin)) / (tmax - tmin))
        return m(torch.stack([un, tn], -1))[..., 0] * 0.5 * ur + um

    with torch.no_grad():
        u0 = torch.from_numpy(test[:, S0].astype(np.float32)).to(dev)
        auto, w = [], u0
        for _ in range(a.steps):
            w = jump(w, dt); auto.append(w.cpu().numpy())
        big, w = {}, u0                      # chained K-jumps, reused: frame q K from frame (q-1) K
        for q in range(1, a.steps // K + 1):
            w = jump(w, K * dt); big[q] = w
        jp = []
        for k in range(1, a.steps + 1):
            q, r = divmod(k, K)
            base = u0 if q == 0 else big[q]
            jp.append((jump(base, r * dt) if r else base).cpu().numpy())
    for name, pr in (("auto", auto), ("jump", jp)):
        e = rel_l2(np.stack(pr, 1), ref).mean(0) * 100
        out[name].append(e)
        print(f"seed {s} {name}: t1 {e[0]:.3f} t10 {e[9]:.3f} t50 {e[49]:.3f} t100 {e[-1]:.3f}", flush=True)
for name, v in out.items():
    v = np.array(v)
    np.savez(os.path.join(RESULTS, f"long_{a.method}_{name}.npz"), err=v)
    print("MEAN", a.method, name, " ".join(f"{x:.3f}" for x in v.mean(0)))
