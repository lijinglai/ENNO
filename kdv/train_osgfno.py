"""OSG-FNO on the KdV data, trained on jumps k dt, k = 1..10, optionally with the semigroup loss of DUE's OSG-Net.

  data       the first --nt-train = 50 frames of each training trajectory (start frames 0..39, k = 1..10): all
             2030 x 40 x 10 = 812,000 pairs every epoch, gathered on the GPU by index
  model      OSG_FNO_1d of baselines/osg_fno_1d.py
  inputs     u normalised per grid point to [-1, 1] with vmin/vmax over frames 0..49 of the training data,
             step normalised to [-1, 1] over [dt, 10 dt]; MSE in the normalised variable
  optimiser  Adam 1e-3, CosineAnnealingLR(T_max = 300) stepped per epoch, grad-norm clip 1.0,
             a fresh random permutation of all pairs every epoch
  stopping   at most 300 epochs; validation every epoch: direct jumps of k dt (k = 1..10) from frame 0 of the noisy
             validation trajectories, mean relative L2 over the 10 jumps; patience 15
Seeds: --seed sets torch (model initialisation), numpy and the permutation generator. Every seed writes its own
folder results/kdv/<method-name>_s<seed>/ (model.pt with the normalisation constants, train_log.json,
summary.json with the test errors of the best-validation model, auto-regressive and direct).

    source env_torch.sh && python kdv/train_osgfno.py --seed 0 --width 22 --modes 24 --batch 512 --sg-lambda 1 \
        --method-name osgfno_A_w22m24_b512_sg1
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "baselines"))
sys.path.insert(0, ROOT)
from osg_fno_1d import OSG_FNO_1d  # noqa: E402

from kdv.common import RESULTS, H, S0, load, score  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--modes", type=int, default=32)
p.add_argument("--width", type=int, default=64)
p.add_argument("--depth", type=int, default=4)
p.add_argument("--nt-train", type=int, default=50)
p.add_argument("--max-k", type=int, default=10)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--epochs", type=int, default=300)
p.add_argument("--patience", type=int, default=15)
p.add_argument("--max-epochs-run", type=int, default=0, help="stop after this many epochs (smoke tests); 0 = off")
p.add_argument("--sg-lambda", type=float, default=0.0,
               help="weight of the semigroup loss (DUE's OSG-Net, lambda = Q = 1 in its example); 0 = off")
p.add_argument("--method-name", default="osgfno")
a = p.parse_args()

torch.manual_seed(a.seed)
np.random.seed(a.seed)
gen = torch.Generator(device="cuda").manual_seed(a.seed)
dev = torch.device("cuda")
out_dir = os.path.join(RESULTS, f"{a.method_name}_s{a.seed}")
os.makedirs(out_dir, exist_ok=True)

meta, train, val, test, half_ref = load()
dt, N, K = meta["out_dt"]["train"], meta["N"], a.max_k
U = torch.from_numpy(np.ascontiguousarray(train[:, :a.nt_train])).to(dev)        # (2030, 50, N), noisy
B, NT, _ = U.shape
n_start = NT - K                                                                   # start frames 0..39
n_pairs = B * n_start * K
vmin = U.amin(dim=(0, 1), keepdim=True)[0]                                         # (1, N): frames 0..49
vmax = U.amax(dim=(0, 1), keepdim=True)[0]
tmin, tmax = dt, K * dt
ur, um = vmax - vmin, 0.5 * (vmax + vmin)
print(f"seed {a.seed}: train {tuple(U.shape)} -> {n_pairs} pairs/epoch ({n_start} starts x {K} steps), "
      f"{-(-n_pairs // a.batch)} steps/epoch; u range [{vmin.min():.3f}, {vmax.max():.3f}]", flush=True)

model = OSG_FNO_1d(a.modes, a.width, a.depth, tmin, tmax).to(dev)
n_params = int(sum(q.numel() * (2 if q.is_complex() else 1) for q in model.parameters()))
print(f"OSG-FNO params {n_params} (modes {a.modes}, width {a.width}, depth {a.depth})", flush=True)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)


def fwd(u, tau):
    """u (b, N) physical, tau (b,) -> prediction in the normalised variable (b, N)."""
    un = 2 * (u - um) / ur
    tn = 2 * (tau - 0.5 * (tmax + tmin)) / (tmax - tmin)
    x = torch.stack([un, tn[:, None].expand_as(un)], -1)
    return model(x)[..., 0]


def phys(pn):
    return pn * 0.5 * ur + um


Vt = torch.from_numpy(val[:, :K + 1].astype(np.float32)).to(dev)


def val_error():
    """direct jumps k dt from val frame 0, mean rel L2 over k = 1..10 (noisy targets)."""
    model.eval()
    errs = []
    with torch.no_grad():
        for k in range(1, K + 1):
            pr = phys(fwd(Vt[:, 0], torch.full((len(Vt),), k * dt, device=dev)))
            ref = Vt[:, k]
            errs.append(torch.mean(torch.linalg.norm(pr - ref, dim=-1) / (torch.linalg.norm(ref, dim=-1) + 1e-8)))
    model.train()
    return float(torch.stack(errs).mean())


best, best_val, best_ep, bad, log = None, np.inf, -1, 0, []
t0 = time.time()
for ep in range(a.epochs):
    perm = torch.randperm(n_pairs, device=dev, generator=gen)
    tot, nb, dsum, sgsum, nlog = 0.0, 0, 0.0, 0.0, 0
    for i in range(0, n_pairs, a.batch):
        idx = perm[i:i + a.batch]
        b, r = idx // (n_start * K), idx % (n_start * K)
        s, k = r // K, r % K + 1
        pred = fwd(U[b, s], k.float() * dt)
        tgt = 2 * (U[b, s + k] - um) / ur
        loss = torch.mean((pred - tgt) ** 2)
        if a.sg_lambda > 0:          # semigroup: one jump of D = D1 + D2 vs jumps D1 then D2, D in [2dt, K dt],
            u0 = U[b, s]             # D1, D2 >= dt, continuous (no labels needed); Q = 1 split per pair
            big = (2 + (K - 2) * torch.rand(len(idx), device=dev, generator=gen)) * dt
            d1 = dt + (big - 2 * dt) * torch.rand(len(idx), device=dev, generator=gen)
            one = fwd(u0, big)
            two = fwd(phys(fwd(u0, d1)), big - d1)
            sg = torch.mean((one - two) ** 2)
            if nb % 50 == 0:
                dsum += float(loss.detach()); sgsum += float(sg.detach()); nlog += 1
            loss = loss + a.sg_lambda * sg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += float(loss.detach()) if nb % 200 == 0 else 0.0
        nb += 1
    sched.step()
    v = val_error()
    improved = v < best_val
    if improved:
        best_val, best_ep, bad = v, ep, 0
        best = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
        torch.save({"model_state": best, "vmin": vmin.cpu(), "vmax": vmax.cpu(), "tmin": tmin, "tmax": tmax,
                    "epoch": ep, "best_val": v, "seed": a.seed, "config": vars(a)}, os.path.join(out_dir, "model.pt"))
    else:
        bad += 1
    sg_txt = f" | data {dsum / nlog:.3e} sg {sgsum / nlog:.3e}" if nlog else ""
    log.append(dict(epoch=ep, val=v, lr=sched.get_last_lr()[0], time_s=round(time.time() - t0, 1),
                    **({"data_loss": dsum / nlog, "sg_loss": sgsum / nlog} if nlog else {})))
    print(f"epoch {ep:3d} | val {100 * v:.4f}% | {'** best **' if improved else f'no improve ({bad})'} | "
          f"lr {sched.get_last_lr()[0]:.2e}{sg_txt} | {time.time() - t0:.0f} s", flush=True)
    json.dump(log, open(os.path.join(out_dir, "train_log.json"), "w"))
    if bad >= a.patience or (a.max_epochs_run and ep + 1 >= a.max_epochs_run):
        break
train_time = time.time() - t0
print(f"stopped after epoch {ep}; best epoch {best_ep} (val {100 * best_val:.4f}%), {train_time / 60:.1f} min",
      flush=True)

# ---- test, best-validation model, our protocol (frame 9; t_1/2, t_1, t_5, t_10) ----
model.load_state_dict(best)
model.eval()
with torch.no_grad():
    u0 = torch.from_numpy(test[:, S0].astype(np.float32)).to(dev)
    n0 = len(u0)
    half = phys(fwd(u0, torch.full((n0,), 0.5 * dt, device=dev))).cpu().numpy()
    auto, w = [], u0
    for _ in range(H):
        w = phys(fwd(w, torch.full((n0,), dt, device=dev))); auto.append(w.cpu().numpy())
    direct = [phys(fwd(u0, torch.full((n0,), k * dt, device=dev))).cpu().numpy() for k in range(1, H + 1)]
info = dict(params=n_params, train_time_s=round(train_time, 1), best_epoch=best_ep, epochs_run=ep + 1,
            best_val=best_val, config=vars(a))
score(a.method_name, a.seed, np.stack(auto, 1), half, test, half_ref, dict(info, inference="auto"))
score(a.method_name + "_direct", a.seed, np.stack(direct, 1), half, test, half_ref, dict(info, inference="direct"))
