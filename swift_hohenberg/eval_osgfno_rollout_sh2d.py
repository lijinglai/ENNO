"""Inference only: one-step autoregressive rollout (steps of dt) of the saved SH-2D OSG-FNO models.

Loads results/<RESULTS2D>/<method>_s<seed>/model.pt (written by run_osgfno_sh2d.py), rolls out from test frame 9
for all remaining frames, and scores each step by the mean over test trajectories of ||pred - ref|| / ||ref||
(in percent). As a check of the metric, the stored "direct" protocol (jumps of K dt) is recomputed and compared
with the stored metrics.npz. Output: results/<RESULTS2D>/long_<method>_rollout.npz (err: seeds x steps, percent).

    CASE2D=sh2d RESULTS2D=sh2d_main python swift_hohenberg/eval_osgfno_rollout_sh2d.py --method osgfno_sg_noise5
"""
import argparse
import os

import numpy as np
import torch

from sh2d_common import DEVICE, ROOT, RESULTS, add_path, load_data

p = argparse.ArgumentParser()
p.add_argument("--method", default="osgfno_sg_noise5")
p.add_argument("--seeds", default="0,1,2,3,4")
a = p.parse_args()

add_path("third_party")
from due.networks.fno import osg_fno2d  # noqa: E402

meta, _, test = load_data()
dt, N = meta["dt"], meta["num_points"]
s0 = meta["protocol"]["eval_start_frame"]
H = test.shape[1] - 1 - s0
ref = test[:, s0 + 1:s0 + 1 + H]


def score(pred):
    diff = np.sqrt(((pred - ref) ** 2).reshape(*pred.shape[:2], -1).sum(-1))
    nrm = np.sqrt((ref ** 2).reshape(*ref.shape[:2], -1).sum(-1))
    return 100 * (diff / nrm).mean(0)


errs = []
for s in [int(x) for x in a.seeds.split(",")]:
    d = os.path.join(ROOT, "results", RESULTS, f"{a.method}_s{s}")
    ck = torch.load(os.path.join(d, "model.pt"), map_location=DEVICE, weights_only=False)
    vmin, vmax, tmin, tmax = ck["vmin"], ck["vmax"], ck["tmin"], ck["tmax"]
    model = osg_fno2d(np.array([vmin], np.float32), np.array([vmax], np.float32), tmin, tmax, ck["config"],
                      multiscale=False).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    mid, rng = 0.5 * (vmax + vmin), vmax - vmin
    norm_u = lambda u: 2 * (u - mid) / rng
    denorm_u = lambda z: z * 0.5 * rng + mid
    norm_t = lambda t: 2 * (t - 0.5 * (tmax + tmin)) / (tmax - tmin)

    def full(u, tau):
        tt = norm_t(torch.full((u.shape[0],), tau, device=DEVICE)).view(-1, 1, 1, 1).expand(-1, N, N, 1)
        return model(torch.cat([u[..., None], tt], dim=-1))[..., 0]

    K = round(tmax / dt)
    with torch.no_grad():
        u = torch.from_numpy(norm_u(test[:, s0])).float().to(DEVICE)
        roll, v = [], u
        for _ in range(H):
            v = full(v, dt)
            roll.append(denorm_u(v.cpu().numpy()))
        chain = [u]
        for _ in range(H // K):
            chain.append(full(chain[-1], K * dt))
        direct = []
        for n in range(1, H + 1):
            q, r = divmod(n, K)
            direct.append(denorm_u((chain[q] if r == 0 else full(chain[q], r * dt)).cpu().numpy()))
    e_roll = score(np.stack(roll, 1))
    e_dir = score(np.stack(direct, 1))
    stored = 100 * np.load(os.path.join(d, "metrics.npz"))["mean_nRMSE"]
    print(f"seed {s}: check direct vs stored max |diff| {np.abs(e_dir - stored).max():.2e} (%), "
          f"rollout t1 {e_roll[0]:.3f} t10 {e_roll[9]:.3f} t100 {e_roll[99]:.3f} t{H} {e_roll[-1]:.3f}", flush=True)
    errs.append(e_roll)
errs = np.array(errs)
out = os.path.join(ROOT, "results", RESULTS, f"long_{a.method}_rollout.npz")
np.savez(out, err=errs)
print("saved", out)
