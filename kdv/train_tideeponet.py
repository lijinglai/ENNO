"""TI-DeepONet: PyTorch version of the authors' KdV network and training recipe (Nayak & Goswami, CMAME 2026,
arXiv 2505.17341, Table A4; official code Codes/1D_KdV/TI-DeepONet.ipynb), on our KdV data. The size, batch, schedule and pairs of the reported runs are set by flags (kdv/run_kdv.sh).

Network (as the notebook, flax -> torch):
  branch   N sensors -> [128] x 6 (tanh) -> 80, last layer linear
  trunk    x -> [128] x 6 (tanh) -> 80 (tanh), tanh also on the last layer
  output   u_t(x) = sum_k b_k(u) tau_k(x), no extra bias; one output (the time derivative only)
  init     Glorot-normal kernels, zero biases (flax nn.Dense defaults); raw x as trunk input, no data scaling
Training (as the notebook):
  loss     mean (RK4 step of u_t over dt from u^n - u^{n+1})^2
  steps    1e5 optimiser steps; each step 256 pairs drawn without replacement (permutation, first 256)
  optim    Adam, lr 1e-3 * 0.95^(step / 5000) (optax exponential_decay, not staircase), no gradient clipping
  select   the parameters with the lowest held-out one-step loss, evaluated after every step; the notebook uses its
           test split, we use the validation trajectories (pairs built as for training)
Data: pairs of consecutive frames of the 2030 training and the 50 validation trajectories (see --nt-train).
Scoring from test frame 9, two inferences (reported: rk4):
  abam  the notebook's Adams-Bashforth / Adams-Moulton predictor-corrector, first step with u_dot_prev = u_dot_curr
  rk4   classical RK4 (the training integrator)
t_1/2 is one step of dt/2 with the same scheme. Results: results/kdv/<name>_{abam,rk4}_s<seed>/.

    source env_torch.sh && python kdv/train_tideeponet.py --seed 0
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kdv.common import H, MODELS, S0, load, score  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--name", default="tideeponet")
p.add_argument("--steps", type=int, default=100_000)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--width", type=int, default=128, help="hidden width of both nets (overridden by the next two)")
p.add_argument("--layers", type=int, default=6, help="hidden layers of both nets (overridden by the next two)")
p.add_argument("--branch-width", type=int, default=0)
p.add_argument("--branch-layers", type=int, default=0)
p.add_argument("--trunk-width", type=int, default=0)
p.add_argument("--trunk-layers", type=int, default=0)
p.add_argument("--p", type=int, default=80)
p.add_argument("--print-every", type=int, default=5000)
p.add_argument("--nt-train", type=int, default=0,
               help="0: pairs t -> t+1 for t = 0, 10, ..., 990; NT > 0: every pair t = 0..NT-2 within the "
                    "first NT frames (as ENNO / OSG-FNO with NT = 50), for training and validation")
p.add_argument("--lr-schedule", choices=["exp", "cosine"], default="exp",
               help="exp: the notebook's 1e-3 * 0.95^(step/5000); cosine: 1e-3 annealed to 0 over --steps")
a = p.parse_args()
bw, bl = a.branch_width or a.width, a.branch_layers or a.layers
tw, tl = a.trunk_width or a.width, a.trunk_layers or a.layers

dev = torch.device("cuda")
torch.manual_seed(a.seed); np.random.seed(a.seed)

meta, train, val, test, half_ref = load()
L, dt = meta["L"], meta["out_dt"]["train"]
N = train.shape[-1]


def pairs(arr):
    if a.nt_train:
        ts = np.arange(0, a.nt_train - 1)
    else:
        ts = np.arange(0, arr.shape[1] - 1, max(1, (arr.shape[1] - 1) // 100))
    cur = torch.from_numpy(np.ascontiguousarray(arr[:, ts], dtype=np.float32)).reshape(-1, N).to(dev)
    nxt = torch.from_numpy(np.ascontiguousarray(arr[:, ts + 1], dtype=np.float32)).reshape(-1, N).to(dev)
    return cur, nxt


Uc, Un = pairs(train)
Vc, Vn = pairs(val)
coords = torch.from_numpy(np.linspace(0, L, N, endpoint=False, dtype=np.float32)[:, None]).to(dev)


def mlp(sizes, last_act):
    layers = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        nn.init.xavier_normal_(lin.weight); nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < len(sizes) - 2 or last_act:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class TIDeepONet(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = mlp([N] + [bw] * bl + [a.p], last_act=False)
        self.trunk = mlp([1] + [tw] * tl + [a.p], last_act=True)

    def forward(self, u):                                   # (B, N) -> u_t (B, N)
        return self.branch(u) @ self.trunk(coords).T


model = TIDeepONet().to(dev)
n_params = sum(q.numel() for q in model.parameters())
print(f"{a.name} seed {a.seed}: {n_params:,} params (branch {bl}x{bw}, trunk {tl}x{tw}, p {a.p}); "
      f"{len(Uc)} train pairs, {len(Vc)} val pairs, {a.steps} steps x batch {a.batch}, dt {dt}", flush=True)


def rk4(u, tau):
    k1 = model(u); k2 = model(u + 0.5 * tau * k1); k3 = model(u + 0.5 * tau * k2); k4 = model(u + tau * k3)
    return u + tau / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


opt = torch.optim.Adam(model.parameters(), lr=1e-3)
if a.lr_schedule == "exp":
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.95 ** (s / 5000))
else:
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
gen = torch.Generator(device="cuda").manual_seed(a.seed)
best_val, best_step, best_state = float("inf"), -1, None
t0 = time.time()
for step in range(a.steps):
    model.train()
    idx = torch.randperm(len(Uc), device=dev, generator=gen)[:a.batch]
    loss = torch.mean((rk4(Uc[idx], dt) - Un[idx]) ** 2)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        vl = float(torch.mean((rk4(Vc, dt) - Vn) ** 2))
    if vl < best_val:
        best_val, best_step = vl, step
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if step % a.print_every == 0 or step == a.steps - 1:
        print(f"  step {step:6d} | train {float(loss):.4e} | val {vl:.4e} | lr {opt.param_groups[0]['lr']:.2e} | "
              f"best val {best_val:.4e} (step {best_step}) | {time.time() - t0:.0f} s", flush=True)
print(f"best val {best_val:.4e} at step {best_step}; {(time.time() - t0) / 60:.1f} min", flush=True)

model.load_state_dict(best_state); model.eval()
out = os.path.join(MODELS, f"{a.name}_s{a.seed}")
os.makedirs(out, exist_ok=True)
torch.save({"model_state": best_state, "best_step": best_step, "best_val": best_val, "config": vars(a)},
           os.path.join(out, "best.pt"))


def abam_step(u, f_curr, f_prev, tau):
    u_pred = u + tau * (1.5 * f_curr - 0.5 * f_prev)
    return u + tau * (5 / 12 * model(u_pred) + 8 / 12 * f_curr - 1 / 12 * f_prev)


info = dict(params=n_params, best_step=best_step, best_val=best_val, train_time_s=round(time.time() - t0, 1),
            config=vars(a))
with torch.no_grad():
    u0 = torch.from_numpy(test[:, S0].astype(np.float32)).to(dev)
    f0 = model(u0)
    half = abam_step(u0, f0, f0, 0.5 * dt).cpu().numpy()       # first step: u_dot_prev = u_dot_curr
    u, f_prev, preds = u0, f0, []
    for k in range(H):
        f_curr = model(u)
        if k == 0:
            f_prev = f_curr
        u_new = abam_step(u, f_curr, f_prev, dt)
        u, f_prev = u_new, f_curr
        preds.append(u.cpu().numpy())
    score(f"{a.name}_abam", a.seed, np.stack(preds, 1), half, test, half_ref, dict(inference="abam", **info))
    half = rk4(u0, 0.5 * dt).cpu().numpy()
    u, preds = u0, []
    for _ in range(H):
        u = rk4(u, dt); preds.append(u.cpu().numpy())
    score(f"{a.name}_rk4", a.seed, np.stack(preds, 1), half, test, half_ref, dict(inference="rk4", **info))
