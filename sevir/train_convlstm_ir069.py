"""ConvLSTM on SEVIR IR069, with the protocol of sevir/train_sevir.py.

Three ConvLSTM layers (64 channels, 3 x 3 kernels, cell third_party/convlstm.py) over the last ten observed frames (10 min
apart), 1 x 1 convolution on the last hidden state; target: the next observed frame (+10 min); u = (x - mean) / std.
50,000 updates, batch 16, Adam 1e-3 with cosine decay, gradient clipping at 1; validation (six autoregressive steps from
frame 36) every 1000 updates, the best model is kept (test_best.json), the final one is tested too (test_final.json).
Test from frame 36: autoregressive 10-min steps up to 60 min; the 5, 15, ..., 55-min leads by linear interpolation in time
between consecutive 10-min states, as for KNO.
Convolutions use TF32 (PyTorch's default); each cell step is checkpointed to fit the 192 x 192 activations; the training
data are held in host memory.

    python sevir/train_convlstm_ir069.py --name ir069f_convlstm_s0 --seed 0 --steps 50000 --val-every 1000
"""
import argparse, json, os, sys, time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party"))
from convlstm import ConvLSTMCell  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(ROOT, "data", "sevir"))
p.add_argument("--tag", default="192_ir069_full_obs2")
p.add_argument("--test-tag", default="192_ir069_full")
p.add_argument("--norm", default="ir069_full_norm.json")
p.add_argument("--n-train", type=int, default=10340)
p.add_argument("--n-val", type=int, default=500)
p.add_argument("--n-test", type=int, default=2439)
p.add_argument("--obs-stride", type=int, default=2)
p.add_argument("--tin", type=int, default=10)
p.add_argument("--steps", type=int, default=50000)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--val-every", type=int, default=1000)
p.add_argument("--log-every", type=int, default=100)
p.add_argument("--eval-batch", type=int, default=25)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out-root", default=os.path.join(ROOT, "results", "sevir"))
p.add_argument("--name", required=True)
p.add_argument("--time-budget", type=float, default=0.0)
args = p.parse_args()

T_JOB = time.time()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = True
out = os.path.join(args.out_root, args.name)
os.makedirs(out, exist_ok=True)
if args.time_budget > 0 and os.path.exists(os.path.join(out, "summary.json")):
    print("run already finished (summary.json exists)", flush=True)
    raise SystemExit(0)
json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=1)


def over_budget(frac=1.0):
    return args.time_budget > 0 and time.time() - T_JOB > frac * args.time_budget


dev = torch.device("cuda")
print("device:", torch.cuda.get_device_name(0), flush=True)
NT, ORIGIN, HORIZON = 49, 36, 12
SO, TIN = args.obs_stride, args.tin
norm = json.load(open(os.path.join(args.data, args.norm)))
OFFSET, SCALE = float(norm["mean"]), float(norm["std"])
tv = np.load(os.path.join(args.data, f"train_val_{args.tag}.npy"), mmap_mode="r")
val_np = np.ascontiguousarray(tv[args.n_train:args.n_train + args.n_val])
test_np = np.load(os.path.join(args.data, f"test_{args.test_tag}.npy"), mmap_mode="r")[:args.n_test]
N, NT_OBS = tv.shape[-1], tv.shape[1]
ORIGIN_OBS, HORIZON_OBS = ORIGIN // SO, HORIZON // SO
CKP = os.path.join(out, "ckpt.pt")
CK = torch.load(CKP, map_location="cpu", weights_only=False) if (args.time_budget > 0 and os.path.exists(CKP)) else None
TRAINED = CK is not None and CK["trained"]
t0 = time.time()
U = None if TRAINED else np.ascontiguousarray(tv[:args.n_train])
print(f"data: train in host memory {U is not None}, val {val_np.shape}, test {test_np.shape} ({time.time() - t0:.0f} s)",
      flush=True)


def to_float(x):
    return (x.float() - OFFSET) / SCALE


class ConvLSTMNowcast(nn.Module):
    def __init__(self, hidden=(64, 64, 64), k=(3, 3)):
        super().__init__()
        self.hidden = hidden
        self.cells = nn.ModuleList([ConvLSTMCell((N, N), 1 if i == 0 else hidden[i - 1], h, k, True)
                                    for i, h in enumerate(hidden)])
        self.head = nn.Conv2d(hidden[-1], 1, kernel_size=1)

    def forward(self, frames):                         # (B, T, N, N) -> (B, N, N)
        B, T = frames.shape[:2]
        x = [frames[:, t, None] for t in range(T)]
        for cell, h_dim in zip(self.cells, self.hidden):
            h = frames.new_zeros(B, h_dim, N, N); c = torch.zeros_like(h)
            outs = []
            for t in range(T):
                if self.training:
                    h, c = checkpoint(lambda a, b_, c_, cell=cell: tuple(cell(a, [b_, c_])), x[t], h, c,
                                      use_reentrant=False)       # cell bound now: recomputation runs after the loop
                else:
                    h, c = cell(x[t], [h, c])
                outs.append(h)
            x = outs
        return self.head(x[-1]).squeeze(1)


def make_model():
    torch.manual_seed(args.seed)
    return ConvLSTMNowcast().to(dev)


model = make_model()
n_params = sum(q.numel() for q in model.parameters())
print(f"ConvLSTM: {n_params:,} parameters, input frames {TIN}", flush=True)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
rng = np.random.default_rng(args.seed)


@torch.no_grad()
def rollout(m, win, n):
    """win (B, TIN, N, N) normalised; n autoregressive 10-min steps -> list of (B, N, N)."""
    preds = []
    for _ in range(n):
        y = m(win)
        preds.append(y)
        win = torch.cat([win[:, 1:], y[:, None]], dim=1)
    return preds


@torch.no_grad()
def val_error(m):
    se = 0.0
    for i in range(0, len(val_np), args.eval_batch):
        X = torch.from_numpy(val_np[i:i + args.eval_batch]).to(dev)
        preds = rollout(m, to_float(X[:, ORIGIN_OBS - TIN + 1:ORIGIN_OBS + 1]), HORIZON_OBS)
        for k, y in enumerate(preds, 1):
            se += float(((y - to_float(X[:, ORIGIN_OBS + k])) ** 2).double().sum())
    return se / (len(val_np) * HORIZON_OBS * N * N)


history, best_val, best_it, start_it, train_prev = [], float("inf"), 0, 1, 0.0
if CK is not None:
    model.load_state_dict(CK["model"]); opt.load_state_dict(CK["opt"]); sched.load_state_dict(CK["sched"])
    rng.bit_generator.state = CK["rng"]
    start_it, best_val, best_it, history, train_prev = CK["it"] + 1, CK["best_val"], CK["best_it"], CK["history"], \
        CK["train_time"]
    print(f"resumed at update {start_it} (best val {best_val:.4e} at {best_it}, trained {TRAINED})", flush=True)


def save_ckpt(it, done):
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                    rng=rng.bit_generator.state, it=it, best_val=best_val, best_it=best_it, history=history,
                    trained=done, train_time=train_prev + time.time() - t0), CKP)


t0 = time.time()
model.train()
for it in range(start_it, (0 if TRAINED else args.steps) + 1):
    if over_budget():
        save_ckpt(it - 1, False)
        print(f"PAUSED at update {it - 1} (time budget), checkpoint saved", flush=True)
        raise SystemExit(0)
    b = rng.integers(0, U.shape[0], args.batch)
    s = rng.integers(TIN - 1, NT_OBS - 1, args.batch)            # last input frame; target s + 1
    win = to_float(torch.from_numpy(U[b[:, None], s[:, None] + np.arange(1 - TIN, 2)[None]]).to(dev))
    loss = torch.mean((model(win[:, :TIN]) - win[:, TIN]) ** 2)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if it % args.log_every == 0 or it in (1, start_it):
        if not np.isfinite(loss.item()):
            print(f"step {it}: loss is not finite, stopping", flush=True)
            break
        mem = f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if it in (1, start_it) else ""
        print(f"step {it:6d} loss {loss.item():.4e} ({time.time() - t0:.0f} s{mem})", flush=True)
    if it % args.val_every == 0 or it == args.steps:
        model.eval(); v = val_error(model); model.train()
        better = v < best_val
        if better:
            best_val, best_it = v, it
            torch.save(model.state_dict(), os.path.join(out, "model_best.pt"))
        history.append(dict(step=it, loss=loss.item(), val=v))
        print(f"  val {v:.4e}{'  *best*' if better else ''}  (best {best_val:.4e} at {best_it})", flush=True)
train_time = train_prev + (0.0 if TRAINED else time.time() - t0)
if not TRAINED:
    torch.save(model.state_dict(), os.path.join(out, "model_final.pt"))
    json.dump(history, open(os.path.join(out, "history.json"), "w"), indent=1)
    print(f"training done: {train_time / 60:.1f} min, best val {best_val:.4e} at update {best_it}", flush=True)
    if args.time_budget > 0:
        train_prev, t0 = train_time, time.time()
        save_ckpt(args.steps, True)
        if over_budget(0.5):
            print("PAUSED after training (test in the next job)", flush=True)
            raise SystemExit(0)
U = None


@torch.no_grad()
def evaluate(m, D):
    se, ae, ev = np.zeros(HORIZON), np.zeros(HORIZON), []
    for i in range(0, len(D), args.eval_batch):
        X = torch.from_numpy(np.asarray(D[i:i + args.eval_batch])).to(dev)
        win = to_float(X[:, ORIGIN - SO * (TIN - 1):ORIGIN + 1:SO])
        states = [win[:, -1]] + rollout(m, win, HORIZON_OBS)          # t = 0, 10, ..., 60 min
        evb = np.zeros((X.shape[0], HORIZON))
        for Lf in range(1, HORIZON + 1):
            q, r = divmod(Lf, SO)
            pred = states[q] if r == 0 else (1 - r / SO) * states[q] + (r / SO) * states[q + 1]
            d = pred - to_float(X[:, ORIGIN + Lf])
            se[Lf - 1] += float((d ** 2).double().sum()); ae[Lf - 1] += float(d.abs().double().sum())
            evb[:, Lf - 1] = (d ** 2).mean(dim=(1, 2)).cpu().numpy()
        ev.append(evb)
    ev = np.concatenate(ev)
    cnt = len(D) * N * N
    mse = se / cnt
    obs = (np.arange(1, HORIZON + 1) % SO) == 0
    return dict(lead_min=(5.0 * np.arange(1, HORIZON + 1)).tolist(), mse=mse.tolist(), mae=(ae / cnt).tolist(),
                mse_event_mean=ev.mean(0).tolist(), mse_event_se=(ev.std(0, ddof=1) / np.sqrt(len(ev))).tolist(),
                mean_all=float(mse.mean()), mean_observed_leads=float(mse[obs].mean()),
                mean_intermediate_leads=float(mse[~obs].mean()))


final_sd = {k: v.clone() for k, v in model.state_dict().items()}
best_model = make_model()
best_model.load_state_dict(torch.load(os.path.join(out, "model_best.pt"), map_location=dev))
model.load_state_dict(final_sd)
model.eval(); best_model.eval()
summary = dict(name=args.name, params=n_params, input_frames=TIN, train_time_min=round(train_time / 60, 2),
               best_val=best_val, best_update=best_it)
for lab, m in (("best", best_model), ("final", model)):
    fn = os.path.join(out, f"test_{lab}.json")
    if not (args.time_budget > 0 and os.path.exists(fn)):
        if over_budget(0.6):
            print(f"PAUSED before test [{lab}] (time budget)", flush=True)
            raise SystemExit(0)
        t1 = time.time()
        json.dump({"origin": ORIGIN, "obs_stride": SO, "anylead": {"10min+interp": evaluate(m, test_np)}},
                  open(fn, "w"), indent=1)
        print(f"test [{lab}] done ({time.time() - t1:.0f} s)", flush=True)
    v = json.load(open(fn))["anylead"]["10min+interp"]
    summary[lab] = {"10min+interp": dict(mse=[round(x, 6) for x in v["mse"]], mean_all=v["mean_all"],
                                         mean_observed_leads=v["mean_observed_leads"],
                                         mean_intermediate_leads=v["mean_intermediate_leads"])}
    print(f"test [{lab}]: mean MSE {v['mean_all']:.4e} | "
          + " ".join(f"{L_:g}:{x:.3e}" for L_, x in zip(v["lead_min"], v["mse"])), flush=True)
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
print("saved", out, flush=True)
