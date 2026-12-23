"""NOMAD: PyTorch version of the authors' network and training recipe (Seidman, Kissas, Perdikaris & Pappas 2022,
arXiv 2206.03551, Appendix Tables 3-4; official code PredictiveIntelligenceLab/NOMAD,
Advection/Train_model/train_advection.py and Shallow Water /Train_model/train_SW.py), on the KdV data.
The size, schedule and windows of the reported runs are set by flags (kdv/run_kdv.sh).

Network (as the official code, jax/stax -> torch):
  branch   N sensors -> [100] x 5 (GELU) -> n, last layer linear
  decoder  [tile(y, n / dy), beta] (2n inputs) -> [100] x 5 (GELU) -> 1, last layer linear
           y = (t, x) query coordinates, tiled n/2 times and concatenated with beta
  init     Glorot-normal weights, zero biases (stax Dense defaults up to the 1e-6 bias noise)
Training (as the official code):
  loss     MSE over all query points of the batch
  steps    1e5 Adam steps, batch 100 input functions with all their query points, lr 1e-3 * 0.99^(step / 100)
           (exponential_decay, not staircase), no gradient clipping
Training functions: without --window-stride, branch = frame 0 of each training trajectory and targets = frames
0..nt-1 on the full grid, coordinates (t_index / nt, x_index / N). With --window-stride S every trajectory is cut into
windows starting at s = 0, S, 2S, ..., each a training function (branch = frame s, targets frames s..s+nt-1, relative
time).
Model selection: the parameters with the lowest validation error (branch = validation frame --val-frame, mean rel. L2
over the next 10 frames), checked every --val-every steps.
Scoring, two variants (reported: A):
  A  branch = test frame 9, elapsed 1..10 (t_1/2: 0.5)
  B  branch = test frame 0, elapsed 10..19 (t_1/2: 9.5)
Results: results/kdv/<name>_{A,B}_s<seed>/; model: results/kdv_models/<name>_s<seed>/best.pt.

    source env_torch.sh && python kdv/train_nomad.py --seed 0 --name nomad_n64w93_cos200k_nt50 --n 64 --width 93 \
        --steps 200000 --lr-schedule cosine --frames 50 --nt-train 11 --window-stride 1 --val-frame 9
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
p.add_argument("--name", default="nomad")
p.add_argument("--n", type=int, default=20)
p.add_argument("--width", type=int, default=100)
p.add_argument("--layers", type=int, default=5)
p.add_argument("--steps", type=int, default=100_000)
p.add_argument("--batch", type=int, default=100)
p.add_argument("--nt-train", type=int, default=50, help="frames of a training function (0..nt-1)")
p.add_argument("--queries", type=int, default=0,
               help="0: every training function uses all nt-train x N grid points; P > 0: P random "
                    "points per function, drawn once before training (time and space indices each with "
                    "replacement, as output_construction in the official train_SW.py, P = 128 there)")
p.add_argument("--window-stride", type=int, default=0,
               help="0: one training function per trajectory, branch = frame 0; S > 0: windows "
                    "starting at frames s = 0, S, 2S, ... (branch = frame s, targets frames s..s+nt-1 at relative "
                    "times (k - s) / nt), as many as fit in the trajectory")
p.add_argument("--frames", type=int, default=0,
               help="0: whole training trajectories; F > 0: only their first F frames (as ENNO / OSG-FNO: 50), "
                    "e.g. --frames 50 --nt-train 11 --window-stride 1 gives windows s = 0..39, targets s..s+10")
p.add_argument("--val-frame", type=int, default=0,
               help="validation branch frame f, scored on frames f+1..f+10 (9 = as in the test)")
p.add_argument("--lr-schedule", choices=["exp", "cosine"], default="exp",
               help="exp: the official 1e-3 * 0.99^(step/100); cosine: 1e-3 annealed to 0 over --steps")
p.add_argument("--val-every", type=int, default=100)
p.add_argument("--print-every", type=int, default=5000)
a = p.parse_args()
assert a.n % 2 == 0, "n must be even (the coordinates (t, x) are tiled n/2 times)"

dev = torch.device("cuda")
torch.manual_seed(a.seed); np.random.seed(a.seed)

meta, train, val, test, half_ref = load()
N = train.shape[-1]
NT = a.nt_train
TR = torch.from_numpy(np.ascontiguousarray(train[:, :a.frames or train.shape[1]], dtype=np.float32)).to(dev)  # (2030, T, N)
STARTS = [0] if a.window_stride == 0 else list(range(0, TR.shape[1] - NT + 1, a.window_stride))
FJ = torch.arange(len(TR), device=dev).repeat_interleave(len(STARTS))      # training function -> trajectory
FS = torch.tensor(STARTS, device=dev).repeat(len(TR))                       # training function -> start frame
U0 = TR[FJ, FS]                                                             # (F, N) branch inputs
KT = torch.arange(NT, device=dev)
vf = a.val_frame
V0 = torch.from_numpy(np.ascontiguousarray(val[:, vf], dtype=np.float32)).to(dev)
VT = torch.from_numpy(np.ascontiguousarray(val[:, vf + 1:vf + 1 + H], dtype=np.float32)).to(dev)  # f+1..f+10
xn = torch.arange(N, dtype=torch.float32, device=dev) / N


def grid(elapsed):
    """(len(elapsed) * N, 2) query coordinates (elapsed / NT, x / N)."""
    tt = torch.as_tensor(elapsed, dtype=torch.float32, device=dev) / NT
    T_, X_ = torch.meshgrid(tt, xn, indexing="ij")
    return torch.stack([T_.reshape(-1), X_.reshape(-1)], -1)


def mlp(sizes):
    layers = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        nn.init.xavier_normal_(lin.weight); nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < len(sizes) - 2:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class NOMAD(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = mlp([N] + [a.width] * a.layers + [a.n])
        self.decoder = mlp([2 * a.n] + [a.width] * a.layers + [1])

    def forward(self, u, y):                       # u (B, N), y (P, 2) shared or (B, P, 2) per function -> (B, P)
        b = self.branch(u)                                                   # (B, n)
        B_, P_ = len(u), y.shape[-2]
        yt = y.repeat(*([1] * (y.dim() - 1)), a.n // 2).expand(B_, P_, a.n)  # tile (t, x) to n dims
        bt = b.unsqueeze(1).expand(B_, P_, a.n)
        return self.decoder(torch.cat([yt, bt], -1)).squeeze(-1)


model = NOMAD().to(dev)
n_params = sum(q.numel() for q in model.parameters())
Y_TRAIN, Y_VAL = grid(range(NT)), grid(range(1, H + 1))
if a.queries > 0:                      # fixed random query points per function (official train_SW.py)
    rng = np.random.default_rng(a.seed)
    it = torch.from_numpy(rng.integers(NT, size=(len(U0), a.queries))).to(dev)
    ix = torch.from_numpy(rng.integers(N, size=(len(U0), a.queries))).to(dev)
    Y_TRAIN = torch.stack([it.float() / NT, ix.float() / N], -1)                         # (F, P, 2)
    S_TRAIN = TR[FJ[:, None], FS[:, None] + it, ix]                                      # (F, P)


def targets(idx):
    """Training targets of functions idx: (B, P) for the fixed query subsets, else the full window (B, NT * N)."""
    if a.queries > 0:
        return S_TRAIN[idx]
    return TR[FJ[idx, None], FS[idx, None] + KT].reshape(len(idx), -1)


nq = a.queries if a.queries > 0 else NT * N
print(f"{a.name} seed {a.seed}: {n_params:,} params (branch {a.layers}x{a.width} -> {a.n}, decoder {2 * a.n} -> "
      f"{a.layers}x{a.width} -> 1, GELU); {len(U0)} train functions ({len(STARTS)} start frames per trajectory: "
      f"{STARTS[0]}..{STARTS[-1]}) x {nq} queries{' (fixed random subset)' if a.queries > 0 else ''}; "
      f"{len(V0)} val, branch frame {vf}; {a.steps} steps x batch {a.batch}", flush=True)


def val_err():
    with torch.no_grad():
        pr = model(V0, Y_VAL).reshape(len(V0), H, N)
        return float((torch.linalg.norm(pr - VT, dim=-1) / torch.linalg.norm(VT, dim=-1)).mean())


opt = torch.optim.Adam(model.parameters(), lr=1e-3)
if a.lr_schedule == "exp":
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.99 ** (s / 100))
else:
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
gen = torch.Generator(device="cuda").manual_seed(a.seed)
best_val, best_step, best_state = float("inf"), -1, None
t0 = time.time()
for step in range(a.steps):
    model.train()
    idx = torch.randperm(len(U0), device=dev, generator=gen)[:a.batch]
    yq = Y_TRAIN[idx] if a.queries > 0 else Y_TRAIN
    loss = torch.mean((model(U0[idx], yq) - targets(idx)) ** 2)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step(); sched.step()
    if step % a.val_every == 0 or step == a.steps - 1:
        model.eval()
        ve = val_err()
        if ve < best_val:
            best_val, best_step = ve, step
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if step % a.print_every == 0 or step == a.steps - 1:
        print(f"  step {step:6d} | train {float(loss):.4e} | val {100 * ve:.4f}% | lr {opt.param_groups[0]['lr']:.2e} | "
              f"best val {100 * best_val:.4f}% (step {best_step}) | {time.time() - t0:.0f} s", flush=True)
print(f"best val {100 * best_val:.4f}% at step {best_step}; {(time.time() - t0) / 60:.1f} min", flush=True)

model.load_state_dict(best_state); model.eval()
out = os.path.join(MODELS, f"{a.name}_s{a.seed}")
os.makedirs(out, exist_ok=True)
torch.save({"model_state": best_state, "best_step": best_step, "best_val": best_val, "config": vars(a)},
           os.path.join(out, "best.pt"))

info = dict(params=n_params, best_step=best_step, best_val=best_val, train_time_s=round(time.time() - t0, 1),
            config=vars(a))


def predict(frame, elapsed):
    with torch.no_grad():
        u = torch.from_numpy(np.ascontiguousarray(test[:, frame], dtype=np.float32)).to(dev)
        return model(u, grid(elapsed)).reshape(len(u), len(elapsed), N).cpu().numpy()


score(f"{a.name}_A", a.seed, predict(S0, list(range(1, H + 1))), predict(S0, [0.5])[:, 0], test, half_ref,
      dict(variant="A: branch = frame 9", **info))
score(f"{a.name}_B", a.seed, predict(0, list(range(10, 10 + H))), predict(0, [9.5])[:, 0], test, half_ref,
      dict(variant="B: branch = frame 0", **info))
