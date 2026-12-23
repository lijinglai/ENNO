"""KNO (koopmanlab KNO2d, unchanged) on APEBench SH 2D.

Config: the KNO paper's 2D setting (arXiv:2301.10022, long-term prediction): operator size o=16, modes 12x12,
power r=6, MLP encoder/decoder over the 10-frame context, 74,346 real parameters.
Training as koopmanlab's koopman.train:
10-frame input windows, 10-step autoregressive rollout loss 5*MSE_pred + 0.5*sum MSE_recon, koopmanlab Adam
(lr 1e-4, weight decay 1e-4), batch 20, StepLR halving at 80% of training (original: every 100 epochs within a
125-epoch-equivalent budget), 10000 optimiser steps. Fixed step dt = 0.1: no half-step prediction.
Prediction: context = test frames 0..9, autoregressive rollout from frame 9.

    source env_torch.sh && python swift_hohenberg/run_kno_sh2d.py --seed 0
"""
import argparse

import numpy as np
import torch

from sh2d_common import DEVICE, STEPS, Timer, add_path, load_data, real_param_count, save_prediction, set_seed

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=STEPS)
p.add_argument("--batch", type=int, default=20)
p.add_argument("--o", type=int, default=16, help="Koopman operator size")
p.add_argument("--m", type=int, default=12, help="Fourier modes per direction")
p.add_argument("--r", type=int, default=6, help="power (decomposition steps) of the Koopman operator")
p.add_argument("--noise", type=float, default=0.0,
               help="relative training noise, same realisation as run_ewsindy_sh2d.py / train_enno.py")
p.add_argument("--method-name", default="kno")
a = p.parse_args()

add_path("third_party")
import koopmanlab as kp                                 # noqa: E402

T_IN = T_OUT = 10
set_seed(a.seed)
meta, train, test = load_data()
s0 = meta["protocol"]["eval_start_frame"]
assert s0 == T_IN - 1
if a.noise > 0:
    rng_noise = np.random.default_rng(1234)
    train = train.copy()
    for i in range(train.shape[0]):
        train[i] += (rng_noise.standard_normal(train[i].shape) * a.noise * train[i].std()).astype(train.dtype)
    print(f"training data: {a.noise:g} relative Gaussian noise added (seed 1234)", flush=True)

X = torch.from_numpy(train).float().to(DEVICE)                       # (B, T, N, N)
starts = torch.tensor([(b, t) for b in range(X.shape[0]) for t in range(X.shape[1] - T_IN - T_OUT + 1)],
                      device=DEVICE)
print(f"KNO training windows: {len(starts)}", flush=True)

set_seed(a.seed)          # koopmanlab seeds torch with 0 at import; re-seed before the weights are created
model = kp.model.koopman(backbone="KNO2d", autoencoder="MLP", o=a.o, m=a.m, r=a.r, t_in=T_IN, device=DEVICE)
model.compile()
n_params = real_param_count(model.kernel)
print(f"KNO params (real): {n_params}", flush=True)
model.opt_init("Adam", lr=1e-4, step_size=int(0.8 * a.steps), gamma=0.5)
mse = torch.nn.MSELoss()
win = torch.arange(T_IN + T_OUT, device=DEVICE)
timer = Timer()
for step in range(1, a.steps + 1):
    idx = starts[torch.randint(len(starts), (a.batch,), device=DEVICE)]
    seq = X[idx[:, 0:1], idx[:, 1:2] + win]                          # (bs, 20, N, N)
    seq = seq.permute(0, 2, 3, 1)                                    # (bs, N, N, 20), time last
    xx, yy = seq[..., :T_IN], seq[..., T_IN:]
    bs = xx.shape[0]
    l_recons, preds = 0.0, []
    for t in range(T_OUT):                                           # koopman.train inner loop
        im, im_re = model.kernel(xx)
        l_recons = l_recons + mse(im_re.reshape(bs, -1), xx.reshape(bs, -1))
        preds.append(im[..., -1:])
        xx = torch.cat((xx[..., 1:], im[..., -1:]), dim=-1)
    pred = torch.cat(preds, dim=-1)
    l_pred = mse(pred.reshape(bs, -1), yy.reshape(bs, -1))
    loss = 5 * l_pred + 0.5 * l_recons
    model.optimizer.zero_grad()
    loss.backward()
    model.optimizer.step()
    model.scheduler.step()
    if step % 1000 == 0 or step == 1:
        print(f"step {step:6d} loss {loss.item():.3e} pred {l_pred.item():.3e} ({timer()} s)", flush=True)
train_time = timer()

model.kernel.eval()
preds = []
with torch.no_grad():
    for i in range(0, len(test), 10):
        xx = torch.from_numpy(test[i:i + 10, :T_IN]).float().to(DEVICE).permute(0, 2, 3, 1)
        out = []
        for _ in range(test.shape[1] - T_IN):
            im, _ = model.kernel(xx)
            nxt = im[..., -1:]
            out.append(nxt[..., 0].cpu().numpy())
            xx = torch.cat((xx[..., 1:], nxt), dim=-1)
        preds.append(np.stack(out, axis=1))
pred = np.concatenate(preds)
cfg = dict(o=a.o, m=a.m, r=a.r, t_in=T_IN)
d = save_prediction(a.method_name, a.seed, pred, None,
                    dict(params=n_params, train_time_s=train_time, final_loss=float(loss.item()), steps=a.steps,
                         batch=a.batch, config=cfg, train_noise=a.noise))
torch.save(dict(state_dict=model.kernel.state_dict(), config=cfg), f"{d}/model.pt")
