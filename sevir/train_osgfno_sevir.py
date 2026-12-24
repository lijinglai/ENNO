"""OSG-FNO (DUE osg_fno2d, third_party/due) on SEVIR IR069 with the protocol of sevir/train_sevir.py (train/val arrays hold frames 0, 2, ..., 48; the test array all 49 frames).

Set up as in the Swift-Hohenberg example (swift_hohenberg/run_osgfno_sh2d.py): FNO backbone, depth 4, GELU,
input (u, step), output u + step * net; here width 6 and 12 x 12 modes (83k real parameters, comparable to KNO).
u = (x - mean) / std of the training data (as for ENNO and KNO); the step is normalised over [tmin, tmax] = [10, KJ*10] min.
Training pairs (event, observed start frame s, jump k): u(s) -> u(s + k), k = 1..KJ observed frames (10..60 min),
i.e. only multiples of the 10-min observation interval. Loss: data MSE + lambda * semigroup MSE
|S_D u - S_{D-D1} S_{D1} u|^2 with D in {20, ..., KJ*10} min and D1 in {10, ..., D-10} min (multiples of 10 min as
well, so no step that is not a multiple of the observation interval enters training). Adam 1e-3, cosine annealing,
grad-clip 1, batch 128. Validation every --val-every updates on the observed frames (origin 36, leads 10..60 min, one
jump each); the best-validation model is kept.
Test (as train_sevir.py): from origin 36, for each test step e (5-min frames), lead L by floor(L/e) jumps of e*5 min
and one jump of the remainder; leads 5..60 min, the odd ones never observed in training.

--tin T > 1 (history input; T = 10 in the main table of the paper): the network input is the last T observed frames (10-min
spacing) plus the step; output = last frame + step * net (DUE osg_fno2d with problem_dim T, decoder to 1 channel).
Semigroup term: the history at the intermediate time D1 is the observed frames up to the start time followed by the
model's own predictions at 10, 20, ..., D1 min (gradients through all of them). Test: lead L from the history at
base = e*floor(L/e) (e*(L/e - 1) when e divides L) by one jump; history frames after the origin are the model's own
earlier predictions on the 10-min grid, so the test steps e must be multiples of the observation interval.

    python sevir/train_osgfno_sevir.py --name ir069f_osgfno_s0 --seed 0 --steps 50000 --val-every 1000
    python sevir/train_osgfno_sevir.py --name ir069f_osg10_s0 --seed 0 --steps 50000 --val-every 1000 --tin 10 --eval-steps 2,4,6,12
    (the smaller version of the main table, 12,929 parameters: --name ir069f_osg10w4m7_s0 ... --width 4 --modes 7)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party"))
from due.networks.fno import MLP, osg_fno2d  # noqa: E402  (sets torch.manual_seed(0) and matmul precision 'high')

p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(ROOT, "data", "sevir"))
p.add_argument("--tag", default="192_ir069_full_obs2")
p.add_argument("--test-tag", default="192_ir069_full")
p.add_argument("--norm", default="ir069_full_norm.json")
p.add_argument("--n-train", type=int, default=10340)
p.add_argument("--n-val", type=int, default=500)
p.add_argument("--n-test", type=int, default=2439)
p.add_argument("--obs-stride", type=int, default=2)
p.add_argument("--dt", type=float, default=5.0)
p.add_argument("--KJ", type=int, default=6, help="largest jump in observed frames (6 x 10 min = 60 min)")
p.add_argument("--tin", type=int, default=1, help="input frames (observed, 10-min spacing); 1 = the original OSG-FNO")
p.add_argument("--width", type=int, default=6)
p.add_argument("--modes", type=int, default=12)
p.add_argument("--depth", type=int, default=4)
p.add_argument("--sg-lambda", type=float, default=1.0)
p.add_argument("--steps", type=int, default=30000)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--val-every", type=int, default=1000)
p.add_argument("--log-every", type=int, default=200)
p.add_argument("--eval-steps", default="1,2,3,4,6,12")
p.add_argument("--eval-batch", type=int, default=25)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out-root", default=os.path.join(ROOT, "results", "sevir"))
p.add_argument("--name", required=True)
p.add_argument("--time-budget", type=float, default=0.0,
               help="seconds per job (0 = off): checkpoint (results/sevir/<name>/ckpt.pt) and exit 0, the next job resumes")
args = p.parse_args()

T_JOB = time.time()
torch.set_float32_matmul_precision("highest")            # no TF32 (as the other SEVIR runs)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
out = os.path.join(args.out_root, args.name)
os.makedirs(out, exist_ok=True)
if args.time_budget > 0 and os.path.exists(os.path.join(out, "summary.json")):
    print("run already finished (summary.json exists)", flush=True)
    raise SystemExit(0)
json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=1)


def over_budget(frac=1.0):
    return args.time_budget > 0 and time.time() - T_JOB > frac * args.time_budget
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", flush=True)

# ---------------- data ----------------
NT, ORIGIN, HORIZON = 49, 36, 12
SO, dt = args.obs_stride, args.dt
norm = json.load(open(os.path.join(args.data, args.norm)))
OFFSET, SCALE = float(norm["mean"]), float(norm["std"])
t0 = time.time()
tv = np.load(os.path.join(args.data, f"train_val_{args.tag}.npy"), mmap_mode="r")
assert tv.shape[1] == (NT - 1) // SO + 1, tv.shape
train_np = tv[:args.n_train]
val_np = np.ascontiguousarray(tv[args.n_train:args.n_train + args.n_val])
test_np = np.load(os.path.join(args.data, f"test_{args.test_tag}.npy"), mmap_mode="r")[:args.n_test]
N, NT_OBS = train_np.shape[-1], train_np.shape[1]
CKP = os.path.join(out, "ckpt.pt")
CK = torch.load(CKP, map_location="cpu", weights_only=False) if (args.time_budget > 0 and os.path.exists(CKP)) else None
TRAINED = CK is not None and CK["trained"]
ORIGIN_OBS, HORIZON_OBS, KJ = ORIGIN // SO, HORIZON // SO, args.KJ
print(f"data: train {train_np.shape}, val {val_np.shape}, test {test_np.shape} ({time.time() - t0:.0f} s)", flush=True)
HOST = args.tin > 1                     # history input: training data stay in host memory, batches are copied over
U = None if TRAINED else (np.array(train_np) if HOST else torch.from_numpy(np.ascontiguousarray(train_np)).to(dev))
print(f"training data loaded, on the device: {U is not None and not HOST} ({time.time() - t0:.0f} s)", flush=True)


def to_float(x):
    return (x.float() - OFFSET) / SCALE


# ---------------- model ----------------
torch.manual_seed(args.seed)
np.random.seed(args.seed)
tmin, tmax = SO * dt, KJ * SO * dt
TIN = args.tin
cfg = dict(problem_dim=TIN, modes1=args.modes, modes2=args.modes, depth=args.depth, width=args.width,
           activation="gelu")


class OSGHist(osg_fno2d):
    """osg_fno2d with T input frames: unchanged network on (frames, step), decoder to one channel; forward of the
    parent returns frames + step * net (broadcast over the T channels), of which the last channel is
    u_0 + step * net."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.output_dim = 1
        self.de = MLP(self.hid_dim, 1, self.hid_dim * 4, self.activation)

    def forward(self, x):
        return super().forward(x)[..., -1:]


def make_model():
    cls = osg_fno2d if TIN == 1 else OSGHist
    return cls(np.full(TIN, -1.0, np.float32), np.full(TIN, 1.0, np.float32), tmin, tmax, cfg, multiscale=False).to(dev)


model = make_model()
n_params = int(sum(q.numel() * (2 if q.is_complex() else 1) for q in model.parameters()))
print(f"OSG-FNO params (real): {n_params}  (width {args.width}, modes {args.modes}, depth {args.depth}, input frames "
      f"{TIN}); jumps 1..{KJ} observed frames ({tmin:g}..{tmax:g} min), sg lambda {args.sg_lambda}", flush=True)


def norm_t(t):
    return 2 * (t - 0.5 * (tmax + tmin)) / (tmax - tmin)


def fwd(m, u, delta):
    """u (B, N, N) or history (B, T, N, N) normalised; delta (B,) or float, minutes -> (B, N, N)."""
    if not torch.is_tensor(delta):
        delta = torch.full((u.shape[0],), float(delta), device=u.device)
    tt = norm_t(delta).view(-1, 1, 1, 1).expand(-1, N, N, 1)
    h = u[..., None] if u.dim() == 3 else u.permute(0, 2, 3, 1)
    return m(torch.cat([h, tt], dim=-1))[..., 0]


opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
gen = torch.Generator(device=dev)
gen.manual_seed(args.seed)


@torch.no_grad()
def val_error(m):
    """observed frames only: from ORIGIN_OBS, one jump of k observed frames for k = 1..HORIZON_OBS."""
    se = 0.0
    for i in range(0, len(val_np), args.eval_batch):
        X = torch.from_numpy(val_np[i:i + args.eval_batch]).to(dev)
        u0 = to_float(X[:, ORIGIN_OBS]) if TIN == 1 else to_float(X[:, ORIGIN_OBS - TIN + 1:ORIGIN_OBS + 1])
        for k in range(1, HORIZON_OBS + 1):
            se += float(((fwd(m, u0, k * SO * dt) - to_float(X[:, ORIGIN_OBS + k])) ** 2).double().sum())
    return se / (len(val_np) * HORIZON_OBS * N * N)


# ---------------- training ----------------
history, best_val, best_it = [], float("inf"), 0
n_start = NT_OBS - KJ - (TIN - 1)                       # start frames s = TIN-1 .. NT_OBS-KJ-1
start_it, train_prev = 1, 0.0
if CK is not None:                                                            # resume a chained run
    model.load_state_dict(CK["model"])
    opt.load_state_dict(CK["opt"])
    sched.load_state_dict(CK["sched"])
    gen.set_state(CK["gen"])
    start_it, best_val, best_it, history, train_prev = CK["it"] + 1, CK["best_val"], CK["best_it"], CK["history"], \
        CK["train_time"]
    print(f"resumed at update {start_it} (best val {best_val:.4e} at {best_it}, trained {TRAINED})", flush=True)


def save_ckpt(it, done):
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), gen=gen.get_state(),
                    it=it, best_val=best_val, best_it=best_it, history=history, trained=done,
                    train_time=train_prev + time.time() - t0), CKP)


t0 = time.time()
model.train()
for it in range(start_it, (0 if TRAINED else args.steps) + 1):
    if over_budget():
        save_ckpt(it - 1, False)
        print(f"PAUSED at update {it - 1} (time budget), checkpoint saved", flush=True)
        raise SystemExit(0)
    b = torch.randint(U.shape[0], (args.batch,), device=dev, generator=gen)
    s = torch.randint(n_start, (args.batch,), device=dev, generator=gen) + (TIN - 1)
    k = torch.randint(1, KJ + 1, (args.batch,), device=dev, generator=gen)
    if TIN == 1:
        u0, u1 = to_float(U[b, s]), to_float(U[b, s + k])
    else:                                                                     # host batch: (B, T, N, N) and (B, N, N)
        bn, sn, kn = b.cpu().numpy(), s.cpu().numpy(), k.cpu().numpy()
        u0 = to_float(torch.from_numpy(U[bn[:, None], sn[:, None] + np.arange(1 - TIN, 1)[None]]).to(dev))
        u1 = to_float(torch.from_numpy(U[bn, sn + kn]).to(dev))
    loss_d = torch.mean((fwd(model, u0, k.float() * SO * dt) - u1) ** 2)
    loss = loss_d
    if args.sg_lambda > 0:
        big = torch.randint(2, KJ + 1, (args.batch,), device=dev, generator=gen)              # D / 10 min
        d1 = (torch.rand(args.batch, device=dev, generator=gen) * (big - 1).float()).long() + 1   # 1..D/10-1
        D_, D1_ = big.float() * SO * dt, d1.float() * SO * dt
        if TIN == 1:
            mid = fwd(model, u0, D1_)
        else:                    # history at D1: observed frames, then the model's predictions at 10, ..., D1 min
            ext = torch.cat([u0, torch.stack([fwd(model, u0, j * SO * dt) for j in range(1, KJ)], dim=1)], dim=1)
            mid = ext[torch.arange(args.batch, device=dev)[:, None], d1[:, None] + torch.arange(TIN, device=dev)[None]]
        loss_sg = torch.mean((fwd(model, u0, D_) - fwd(model, mid, D_ - D1_)) ** 2)
        loss = loss + args.sg_lambda * loss_sg
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if it % args.log_every == 0 or it == 1:
        if not np.isfinite(loss.item()):
            print(f"step {it}: loss is not finite, stopping", flush=True)
            break
        sg_txt = f" sg {loss_sg.item():.3e}" if args.sg_lambda > 0 else ""
        mem = f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if it == start_it + 0 or it == 1 \
            else ""
        print(f"step {it:6d} loss {loss.item():.4e} data {loss_d.item():.4e}{sg_txt} ({time.time() - t0:.0f} s{mem})",
              flush=True)
    if it % args.val_every == 0 or it == args.steps:
        model.eval()
        v = val_error(model)
        model.train()
        better = v < best_val
        if better:
            best_val, best_it = v, it
            torch.save(model.state_dict(), os.path.join(out, "model_best.pt"))
        history.append(dict(step=it, loss=loss.item(), data=loss_d.item(), val=v))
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
torch.cuda.empty_cache()


# ---------------- test ----------------
@torch.no_grad()
def evaluate_any(m, D, eval_steps):
    res = {"origin": ORIGIN, "obs_stride": SO, "anylead": {}}
    for e in eval_steps:
        se, ae, ev = np.zeros(HORIZON), np.zeros(HORIZON), []
        for i in range(0, len(D), args.eval_batch):
            X = torch.from_numpy(D[i:i + args.eval_batch]).to(dev)
            chain = [to_float(X[:, ORIGIN])]
            for _ in range(HORIZON // e):
                chain.append(fwd(m, chain[-1], e * dt))
            evb = np.zeros((X.shape[0], HORIZON))
            for Lf in range(1, HORIZON + 1):
                q, r = divmod(Lf, e)
                pred = chain[q] if r == 0 else fwd(m, chain[q], r * dt)
                d = pred - to_float(X[:, ORIGIN + Lf])
                se[Lf - 1] += float((d ** 2).double().sum())
                ae[Lf - 1] += float(d.abs().double().sum())
                evb[:, Lf - 1] = (d ** 2).mean(dim=(1, 2)).cpu().numpy()
            ev.append(evb)
        ev = np.concatenate(ev)
        cnt = len(D) * N * N
        mse = se / cnt
        obs = (np.arange(1, HORIZON + 1) % SO) == 0
        res["anylead"][f"{e * dt:g}min"] = dict(
            lead_min=(dt * np.arange(1, HORIZON + 1)).tolist(), mse=mse.tolist(), mae=(ae / cnt).tolist(),
            mse_event_mean=ev.mean(0).tolist(), mse_event_se=(ev.std(0, ddof=1) / np.sqrt(len(ev))).tolist(),
            mean_all=float(mse.mean()), mean_observed_leads=float(mse[obs].mean()),
            mean_intermediate_leads=float(mse[~obs].mean()))
    return res


@torch.no_grad()
def evaluate_hist(m, D, eval_steps):
    """--tin > 1: lead L (frames) from the history ending at base = e*floor(L/e) (L - e when e divides L) by one jump of
    L - base; history frames after the origin are this run's own predictions on the observation grid."""
    res = {"origin": ORIGIN, "obs_stride": SO, "anylead": {}}
    for e in eval_steps:
        assert e % SO == 0, "history input: test steps must be multiples of the observation interval"
        se, ae, ev = np.zeros(HORIZON), np.zeros(HORIZON), []
        for i in range(0, len(D), args.eval_batch):
            X = torch.from_numpy(D[i:i + args.eval_batch]).to(dev)
            P = {}

            def frame(t):
                return to_float(X[:, ORIGIN + t]) if t <= 0 else P[t]

            evb = np.zeros((X.shape[0], HORIZON))
            for Lf in range(1, HORIZON + 1):
                q, r = divmod(Lf, e)
                base = Lf - e if r == 0 else q * e
                hist = torch.stack([frame(base - SO * (TIN - 1 - j)) for j in range(TIN)], dim=1)
                P[Lf] = fwd(m, hist, (Lf - base) * dt)
                d = P[Lf] - to_float(X[:, ORIGIN + Lf])
                se[Lf - 1] += float((d ** 2).double().sum())
                ae[Lf - 1] += float(d.abs().double().sum())
                evb[:, Lf - 1] = (d ** 2).mean(dim=(1, 2)).cpu().numpy()
            ev.append(evb)
        ev = np.concatenate(ev)
        cnt = len(D) * N * N
        mse = se / cnt
        obs = (np.arange(1, HORIZON + 1) % SO) == 0
        res["anylead"][f"{e * dt:g}min"] = dict(
            lead_min=(dt * np.arange(1, HORIZON + 1)).tolist(), mse=mse.tolist(), mae=(ae / cnt).tolist(),
            mse_event_mean=ev.mean(0).tolist(), mse_event_se=(ev.std(0, ddof=1) / np.sqrt(len(ev))).tolist(),
            mean_all=float(mse.mean()), mean_observed_leads=float(mse[obs].mean()),
            mean_intermediate_leads=float(mse[~obs].mean()))
    return res


final_sd = {k: v.clone() for k, v in model.state_dict().items()}
best_model = make_model()
best_model.load_state_dict(torch.load(os.path.join(out, "model_best.pt"), map_location=dev))
model.load_state_dict(final_sd)
model.eval()
best_model.eval()
eval_steps = [int(x) for x in args.eval_steps.split(",")]
summary = dict(name=args.name, params=n_params, train_time_min=round(train_time / 60, 2), best_val=best_val,
               best_update=best_it)
for lab, m in (("best", best_model), ("final", model)):
    t1 = time.time()
    fn = os.path.join(out, f"test_{lab}.json")
    r = json.load(open(fn)) if (args.time_budget > 0 and os.path.exists(fn)) else None
    for e in eval_steps:                                                      # one step size at a time (resumable)
        if r is not None and f"{e * dt:g}min" in r["anylead"]:
            continue
        if over_budget(0.6):
            print(f"PAUSED before test [{lab}] step {e} (time budget)", flush=True)
            raise SystemExit(0)
        re_ = (evaluate_any if TIN == 1 else evaluate_hist)(m, test_np, [e])
        if r is None:
            r = re_
        else:
            r["anylead"].update(re_["anylead"])
        json.dump(r, open(fn, "w"), indent=1)
    summary[lab] = {k: dict(mse=[round(x, 6) for x in v["mse"]], mean_all=v["mean_all"],
                            mean_observed_leads=v["mean_observed_leads"],
                            mean_intermediate_leads=v["mean_intermediate_leads"]) for k, v in r["anylead"].items()}
    for k, v in r["anylead"].items():
        print(f"test [{lab}] step {k:>6} ({time.time() - t1:.0f} s): mean MSE all {v['mean_all']:.4e} | observed leads "
              f"{v['mean_observed_leads']:.4e} | intermediate {v['mean_intermediate_leads']:.4e} | "
              + " ".join(f"{L_:g}:{x:.3e}" for L_, x in zip(v["lead_min"], v["mse"])), flush=True)
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
print("saved", out, flush=True)
