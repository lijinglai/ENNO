"""OSG-FNO (DUE osg_fno2d, unchanged) on APEBench SH 2D with jumps k dt, k = 1..10, and the semigroup loss,
set up as the KdV runs (kdv/train_osgfno.py --sg-lambda 1).

Network: width 6, modes 10x10, depth 4, GELU (backbone of APEBench's FNO;10;6;4), 58,315 real parameters.
Data: (u(s), k, u(s + k)) for every training trajectory, start frames s = 0..T-K, k = 1..K (K = 10);
u normalised to [-1, 1] by the training min/max, the step k dt normalised over [dt, K dt].
Loss: MSE(S_{k dt} u(s), u(s + k)) + lambda * MSE(S_D u, S_{D - D1} S_{D1} u), with D ~ U[2 dt, K dt] and
D1 ~ U[dt, D - dt] drawn per sample (no labels needed), lambda = 1.
Training: Adam 1e-3, cosine annealing, batch 128, grad-clip 1.0, 10000 optimiser steps, final model.
Prediction ("direct", as for KdV): step n = q K + r is reached by q jumps of K dt and one jump of r dt;
half step: one jump of dt/2; t_{3/2}: one jump of 3 dt/2.

    CASE2D=sh2d RESULTS2D=sh2d_main python swift_hohenberg/run_osgfno_sh2d.py --seed 0 --noise 0.05
"""
import argparse

import numpy as np
import torch

from sh2d_common import DEVICE, STEPS, Timer, add_path, load_data, real_param_count, save_prediction, set_seed

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=STEPS)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--width", type=int, default=6)
p.add_argument("--modes", type=int, default=10)
p.add_argument("--K", type=int, default=10, help="largest jump in units of dt")
p.add_argument("--sg-lambda", type=float, default=1.0)
p.add_argument("--noise", type=float, default=0.0,
               help="relative training noise, same realisation as run_ewsindy_sh2d.py / train_enno.py "
                    "(default_rng(1234), i.i.d. Gaussian x each trajectory's std); test data stay clean")
p.add_argument("--method-name", default="osgfno_sg")
a = p.parse_args()

add_path("third_party")                                       # so that `import due` resolves to the vendored copy
from due.networks.fno import osg_fno2d                 # noqa: E402  (its import sets torch.manual_seed(0))

set_seed(a.seed)
meta, train, test = load_data()
dt, N = meta["dt"], meta["num_points"]
s0, K = meta["protocol"]["eval_start_frame"], a.K
if a.noise > 0:
    rng_noise = np.random.default_rng(1234)
    train = train.copy()
    for i in range(train.shape[0]):
        train[i] += (rng_noise.standard_normal(train[i].shape) * a.noise * train[i].std()).astype(train.dtype)
    print(f"training data: {a.noise:g} relative Gaussian noise added (seed 1234)", flush=True)

vmin, vmax = float(train.min()), float(train.max())
mid, rng = 0.5 * (vmax + vmin), vmax - vmin
tmin, tmax = 1 * dt, K * dt
norm_u = lambda u: 2 * (u - mid) / rng
denorm_u = lambda z: z * 0.5 * rng + mid
norm_t = lambda t: 2 * (t - 0.5 * (tmax + tmin)) / (tmax - tmin)

X = torch.from_numpy(norm_u(train)).float().to(DEVICE)               # (B, T, N, N)
n_start = X.shape[1] - K
pairs = torch.tensor([(b, s, k) for b in range(X.shape[0]) for s in range(n_start) for k in range(1, K + 1)],
                     device=DEVICE)
print(f"training pairs: {len(pairs)} ({X.shape[0]} trajectories x {n_start} starts x {K} jumps)", flush=True)

cfg = dict(problem_dim=1, modes1=a.modes, modes2=a.modes, depth=4, width=a.width, activation="gelu")
set_seed(a.seed)
model = osg_fno2d(np.array([vmin], np.float32), np.array([vmax], np.float32), tmin, tmax, cfg,
                  multiscale=False).to(DEVICE)
n_params = real_param_count(model)
print(f"OSG-FNO params (real): {n_params}", flush=True)


def fwd(u, delta):
    """u: normalised states (B, N, N); delta: (B,) step sizes in time units -> normalised states (B, N, N)."""
    tt = norm_t(delta).view(-1, 1, 1, 1).expand(-1, N, N, 1)
    return model(torch.cat([u[..., None], tt], dim=-1))[..., 0]


gen = torch.Generator(device=DEVICE)
gen.manual_seed(a.seed)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
timer = Timer()
for step in range(1, a.steps + 1):
    idx = pairs[torch.randint(len(pairs), (a.batch,), device=DEVICE, generator=gen)]
    b, s, k = idx[:, 0], idx[:, 1], idx[:, 2]
    u0 = X[b, s]
    loss_d = torch.mean((fwd(u0, k.float() * dt) - X[b, s + k]) ** 2)
    loss = loss_d
    if a.sg_lambda > 0:
        big = (2 + (K - 2) * torch.rand(a.batch, device=DEVICE, generator=gen)) * dt
        d1 = dt + (big - 2 * dt) * torch.rand(a.batch, device=DEVICE, generator=gen)
        loss_sg = torch.mean((fwd(u0, big) - fwd(fwd(u0, d1), big - d1)) ** 2)
        loss = loss + a.sg_lambda * loss_sg
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 1000 == 0 or step == 1:
        sg_txt = f" sg {loss_sg.item():.3e}" if a.sg_lambda > 0 else ""
        print(f"step {step:6d} loss {loss.item():.3e} data {loss_d.item():.3e}{sg_txt} ({timer()} s)", flush=True)
train_time = timer()

model.eval()
H = test.shape[1] - 1 - s0
with torch.no_grad():
    u = torch.from_numpy(norm_u(test[:, s0])).float().to(DEVICE)
    full = lambda v, tau: fwd(v, torch.full((v.shape[0],), tau, device=DEVICE))
    half = denorm_u(full(u, 0.5 * dt).cpu().numpy())
    t32 = denorm_u(full(u, 1.5 * dt).cpu().numpy())
    chain = [u]                                        # states after q jumps of K dt
    for _ in range(H // K):
        chain.append(full(chain[-1], K * dt))
    preds = []
    for n in range(1, H + 1):
        q, r = divmod(n, K)
        v = chain[q] if r == 0 else full(chain[q], r * dt)
        preds.append(denorm_u(v.cpu().numpy()))
pred = np.stack(preds, axis=1)
d = save_prediction(a.method_name, a.seed, pred, half,
                    dict(params=n_params, train_time_s=train_time, final_loss=float(loss.item()), steps=a.steps,
                         batch=a.batch, config=cfg, K=K, sg_lambda=a.sg_lambda, step_range=[tmin, tmax],
                         inference="direct (q jumps of K dt + one jump of r dt)", train_noise=a.noise), t32=t32)
torch.save(dict(state_dict=model.state_dict(), config=cfg, vmin=vmin, vmax=vmax, tmin=tmin, tmax=tmax),
           f"{d}/model.pt")
