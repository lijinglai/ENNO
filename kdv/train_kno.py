"""KNO on the KdV data: KNO1d of KoopmanLab (third_party/koopmanlab) with MLP encoder/decoder, operator size 40, 32 modes
(104,890 real parameters), 10 input frames.

Training: the first 2000 training trajectories, first 50 frames; each time a trajectory is drawn, its window of 10 input and
10 target frames starts at a random frame 0..30; koopman.train() with a ten-step rollout, loss 5 MSE(prediction) +
0.5 sum MSE(reconstruction); Adam (learning rate 1e-3, weight decay 1e-4), learning rate x 0.9 every 20 epochs, batch 20,
at most 2000 epochs. Validation after every epoch: ten-step rollout from the first ten frames of the noisy validation
trajectories, mean relative L2 error; training stops after 15 epochs without improvement and the best model is kept.
All seeds start from the same initial weights (drawn with torch seed 0, the state KoopmanLab sets when it is imported);
the seed controls the order of the trajectories and the windows.

Output: results/kdv_models/<name>_s<seed>/best.pt (evaluated by kdv/eval_kno.py).

    source env_torch.sh && python kdv/train_kno.py --seed 0
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party"))
sys.path.insert(0, ROOT)
import koopmanlab as kp  # noqa: E402

from kdv.common import MODELS, load  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--name", default="kno_o40m32_nt50")
p.add_argument("--o", type=int, default=40, help="operator size")
p.add_argument("--m", type=int, default=32, help="Fourier modes")
p.add_argument("--nt-train", type=int, default=50, help="frames of each training trajectory")
p.add_argument("--epochs", type=int, default=2000)
p.add_argument("--patience", type=int, default=15)
a = p.parse_args()
T_IN = T_OUT = 10
N_TRAIN, BATCH = 2000, 20
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RandomWindows(torch.utils.data.Dataset):
    """One item per trajectory: a window of T_IN + T_OUT frames at a random start."""

    def __init__(self, data):
        self.data = data                                      # (trajectories, N, frames)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        s = int(torch.randint(0, self.data.shape[-1] - T_IN - T_OUT + 1, (1,)))
        w = self.data[i, :, s:s + T_IN + T_OUT]
        return w[:, :T_IN], w[:, T_IN:]


def build(device):
    km = kp.model.koopman(backbone="KNO1d", autoencoder="MLP", device=device, t_in=T_IN, o=a.o, m=a.m)
    km.compile()
    return km


@torch.no_grad()
def validation_error(kernel, data):
    """mean over ten autoregressive steps of the relative L2 error; data (trajectories, frames, N)"""
    kernel.eval()
    xx = torch.from_numpy(data[:, :T_IN].transpose(0, 2, 1).astype(np.float32)).to(dev)
    errs = []
    for k in range(T_OUT):
        im, _ = kernel(xx)
        pred = im[:, :, -1]
        ref = data[:, T_IN + k]
        d = np.linalg.norm(pred.cpu().numpy() - ref, axis=1)
        errs.append(np.mean(d / (np.linalg.norm(ref, axis=1) + 1e-8)))
        xx = torch.cat([xx[:, :, 1:], pred.unsqueeze(-1)], dim=-1)
    kernel.train()
    return float(np.mean(errs))


torch.manual_seed(0)
init = build(torch.device("cpu")).kernel.state_dict()
torch.manual_seed(a.seed)
np.random.seed(a.seed)
random.seed(a.seed)
_, train, val, _, _ = load()
train = torch.from_numpy(train[:N_TRAIN, :a.nt_train].transpose(0, 2, 1).astype(np.float32).copy())
loader = torch.utils.data.DataLoader(RandomWindows(train), batch_size=BATCH, shuffle=True)
model = build(dev)
model.opt_init("Adam", lr=0.001, step_size=20, gamma=0.9)
model.kernel.load_state_dict(init)

out = os.path.join(MODELS, f"{a.name}_s{a.seed}")
os.makedirs(out, exist_ok=True)
best, wait = float("inf"), 0
for epoch in range(1, a.epochs + 1):
    model.train(epochs=1, trainloader=loader, evalloader=False, T_out=T_OUT)
    err = validation_error(model.kernel, val)
    wait = 0 if err < best else wait + 1
    if err < best:
        best = err
        torch.save({"epoch": epoch, "model_params": model.kernel.state_dict(), "best_val": best},
                   os.path.join(out, "best.pt"))
    print(f"epoch {epoch}: validation error {100 * err:.4f}% (best {100 * best:.4f}%)", flush=True)
    if wait >= a.patience:
        break
