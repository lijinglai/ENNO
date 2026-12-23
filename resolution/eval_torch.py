"""Spatial-resolution test of the PyTorch baselines (no training): the reported checkpoints evaluated on several grids,
with the inference of the paper's tables: OSG-FNO jumps of 10 dt plus one shorter jump, KNO one step at a time from
its ten-frame context.
On KdV, OSG-FNO normalises u with the training minimum and maximum at every grid point; on other grids these two
functions are interpolated (--norm-interp linear, periodic; or trig).

    source env_torch.sh && python resolution/eval_torch.py --method kdv_osgfno
Output: results/resolution/<method>[_noise<level>][_trig].json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resolution.grids import CASES, OUT, ROOT, S0, TARGETS, evaluate, to_grid  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--method", choices=["kdv_osgfno", "kdv_kno", "sh_osgfno", "sh_kno"], required=True)
p.add_argument("--noise", default="5", help="SH only")
p.add_argument("--seeds", default="0,1,2,3,4")
p.add_argument("--norm-interp", choices=["linear", "trig"], default="linear")
a = p.parse_args()
case, kind = a.method.split("_")
nd = CASES[case]["nd"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if case == "kdv":
    dt, stored = 1e-3, np.load(os.path.join(ROOT, "data", "kdv", "test_dt5e-4.npy"), mmap_mode="r")[:, ::2]
else:
    dt, stored = 0.1, np.load(os.path.join(ROOT, "data", "sh2d", "test.npy"), mmap_mode="r")
stored = np.asarray(stored[:, :S0 + TARGETS[-1] + 1])


def norm_const(v, n):
    """per-point constant (1, 128) on the grid n."""
    v = v.cpu().numpy().astype(np.float64)
    N = v.shape[-1]
    if n <= N or a.norm_interp == "trig":
        w = to_grid(v, n, 1)
    else:
        w = np.interp(np.arange(n) / n, np.arange(N + 1) / N, np.append(v[0], v[0, 0]))[None]
    return torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).to(dev)


def osg(seed):
    if case == "kdv":
        sys.path.insert(0, os.path.join(ROOT, "baselines"))
        from osg_fno_1d import OSG_FNO_1d
        c = torch.load(os.path.join(ROOT, "results", "kdv", f"osgfno_A_w22m24_b512_sg1_s{seed}", "model.pt"),
                       map_location=dev, weights_only=False)
        cf, K = c["config"], c["config"]["max_k"]
        net = OSG_FNO_1d(cf["modes"], cf["width"], cf["depth"], c["tmin"], c["tmax"]).to(dev)
        net.load_state_dict(c["model_state"])
        consts = lambda n: (norm_const(c["vmin"], n), norm_const(c["vmax"], n))
    else:
        sys.path.insert(0, os.path.join(ROOT, "third_party"))
        from due.networks.fno import osg_fno2d
        c = torch.load(os.path.join(ROOT, "results", "sh2d_main", f"osgfno_sg_noise{a.noise}_s{seed}", "model.pt"),
                       map_location=dev, weights_only=False)
        K = 10
        net = osg_fno2d(np.array([c["vmin"]], np.float32), np.array([c["vmax"]], np.float32), c["tmin"], c["tmax"],
                        c["config"], multiscale=False).to(dev)
        net.load_state_dict(c["state_dict"])
        consts = lambda n: (c["vmin"], c["vmax"])                      # scalars on SH
    net.eval()
    tmin, tmax = c["tmin"], c["tmax"]

    def jump(u, tau, vmin, vmax):
        ur, um = vmax - vmin, 0.5 * (vmax + vmin)
        un = 2 * (u - um) / ur
        tn = torch.full_like(un, 2 * (tau - 0.5 * (tmax + tmin)) / (tmax - tmin))
        return net(torch.stack([un, tn], -1))[..., 0] * 0.5 * ur + um

    def roll(ctx, n):
        vv = consts(n)
        out = []
        for t in TARGETS:
            w = ctx[:, -1]
            for _ in range(t // K):
                w = jump(w, K * dt, *vv)
            if t % K:
                w = jump(w, (t % K) * dt, *vv)
            out.append(w)
        return torch.stack(out, 1)
    return roll


def kno(seed):
    sys.path.insert(0, os.path.join(ROOT, "third_party"))
    import koopmanlab as kp
    if case == "kdv":
        f = os.path.join(ROOT, "results", "kdv_models", f"kno_o40m32_nt50_s{seed}", "best.pt")
        state = torch.load(f, map_location=dev, weights_only=False)["model_params"]
        km = kp.model.koopman(backbone="KNO1d", autoencoder="MLP", device=dev, t_in=10, o=40, m=32)
    else:
        c = torch.load(os.path.join(ROOT, "results", "sh2d_main", f"kno_noise{a.noise}_s{seed}", "model.pt"),
                       map_location=dev, weights_only=False)
        state, cf = c["state_dict"], c["config"]
        km = kp.model.koopman(backbone="KNO2d", autoencoder="MLP", device=dev, **cf)
    km.compile()
    km.kernel.load_state_dict(state)
    km.kernel.eval()

    def roll(ctx, n):
        x = torch.movedim(ctx, 1, -1)                                   # (B, n[, n], 10), time last
        out = []
        for t in range(1, TARGETS[-1] + 1):
            nxt = km.kernel(x)[0][..., -1:]
            x = torch.cat([x[..., 1:], nxt], -1)
            if t in TARGETS:
                out.append(nxt[..., 0])
        return torch.stack(out, 1)
    return roll


res = {}
for s in [int(x) for x in a.seeds.split(",")]:
    model = (osg if kind == "osgfno" else kno)(s)

    def roll(ctx, n):
        b = 200 if nd == 1 else 6
        with torch.no_grad():
            return np.concatenate([model(torch.from_numpy(np.ascontiguousarray(ctx[i:i + b])).to(dev), n).cpu().numpy()
                                   for i in range(0, len(ctx), b)])

    res[s] = evaluate(case, roll, stored)
    print("seed", s, json.dumps(res[s]), flush=True)
os.makedirs(OUT, exist_ok=True)
name = a.method + ("" if case == "kdv" else f"_noise{a.noise}") + ("_trig" if a.norm_interp == "trig" else "")
json.dump(res, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
print("saved", name, flush=True)
