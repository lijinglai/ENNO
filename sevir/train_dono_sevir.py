"""TI-DeepONet and NOMAD on SEVIR IR069, with the protocol of sevir/train_sevir.py.

  --model tideeponet : input = the current frame at a sensor grid (stride 6 on 192 x 192 -> 1024 sensors), sensor noise
                 0.05 x std in training; branch 4 x 256 tanh -> 2 x 128 codes, trunk 3 x 128 tanh on (x, y); two heads
                 u_recon, u_t; loss = |u_recon - u_0|^2 + 10 |u_recon + Delta u_t - u_Delta|^2;
                 step: u(t + Delta) = u_recon(u) + Delta u_t(u); longer leads by chaining steps (as OSG-FNO).
  --model nomad: input = 10 observed frames, convolutional branch -> 128 code, nonlinear decoder MLP(x, y, Delta, code)
                 4 x 128 GELU; loss = MSE at the target; every lead is queried directly with Delta = lead.

Training on the observed frames only (0, 10, ..., 240 min), jumps Delta = 10, ..., 60 min, time unit 10 min;
u = (x - mean) / std; 50,000 updates, batch 16, Adam 1e-3 with cosine decay, gradient clipping at 1; validation on the
observed frames from frame 36, best-validation model; test from frame 36 at every lead 5, 10, ..., 60 min.

    python sevir/train_dono_sevir.py --model tideeponet --name ir069f_tideeponet_s0 --seed 0 --steps 50000 --val-every 1000
    python sevir/train_dono_sevir.py --model nomad --name ir069f_nomad_s0 --seed 0 --steps 50000 --val-every 1000
"""
import argparse, json, os, time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--model", choices=["tideeponet", "nomad"], required=True)
p.add_argument("--data", default=os.path.join(ROOT, "data", "sevir"))
p.add_argument("--tag", default="192_ir069_full_obs2")
p.add_argument("--test-tag", default="192_ir069_full")
p.add_argument("--norm", default="ir069_full_norm.json")
p.add_argument("--n-train", type=int, default=10340)
p.add_argument("--n-val", type=int, default=500)
p.add_argument("--n-test", type=int, default=2439)
p.add_argument("--obs-stride", type=int, default=2)
p.add_argument("--KJ", type=int, default=6, help="largest jump in observed frames")
p.add_argument("--steps", type=int, default=50000)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--val-every", type=int, default=1000)
p.add_argument("--log-every", type=int, default=500)
p.add_argument("--eval-steps", default="1,2,3,4,6,12", help="tideeponet: rollout step sizes in 5-min frames")
p.add_argument("--eval-batch", type=int, default=25)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out-root", default=os.path.join(ROOT, "results", "sevir"))
p.add_argument("--name", required=True)
p.add_argument("--time-budget", type=float, default=0.0)
args = p.parse_args()

T_JOB = time.time()
torch.set_float32_matmul_precision("highest")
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
SO, DT = args.obs_stride, 5.0
UNIT = SO * DT                                   # time unit of Delta: one observed frame (10 min)
TIN = 10 if args.model == "nomad" else 1
norm = json.load(open(os.path.join(args.data, args.norm)))
OFFSET, SCALE = float(norm["mean"]), float(norm["std"])
tv = np.load(os.path.join(args.data, f"train_val_{args.tag}.npy"), mmap_mode="r")
train_np = tv[:args.n_train]
val_np = np.ascontiguousarray(tv[args.n_train:args.n_train + args.n_val])
test_np = np.load(os.path.join(args.data, f"test_{args.test_tag}.npy"), mmap_mode="r")[:args.n_test]
N, NT_OBS = train_np.shape[-1], train_np.shape[1]
ORIGIN_OBS, HORIZON_OBS, KJ = ORIGIN // SO, HORIZON // SO, args.KJ
CKP = os.path.join(out, "ckpt.pt")
CK = torch.load(CKP, map_location="cpu", weights_only=False) if (args.time_budget > 0 and os.path.exists(CKP)) else None
TRAINED = CK is not None and CK["trained"]
t0 = time.time()
U = None if TRAINED else torch.from_numpy(np.ascontiguousarray(train_np)).to(dev)
print(f"data: train {train_np.shape} (on the device: {U is not None}), val {val_np.shape}, test {test_np.shape} "
      f"({time.time() - t0:.0f} s)", flush=True)


def to_float(x):
    return (x.float() - OFFSET) / SCALE


# ---------------- models ----------------
SENSOR_STRIDE = 6


class TIDeepONet(nn.Module):
    def __init__(self, sensor_dim, p=128, bh=256, th=128):
        super().__init__()
        bl = [nn.Linear(sensor_dim, bh), nn.Tanh()]
        for _ in range(3):
            bl += [nn.Linear(bh, bh), nn.Tanh()]
        bl.append(nn.Linear(bh, 2 * p))
        self.branch = nn.Sequential(*bl)
        tl = [nn.Linear(2, th), nn.Tanh()]
        for _ in range(2):
            tl += [nn.Linear(th, th), nn.Tanh()]
        tl.append(nn.Linear(th, p))
        self.trunk = nn.Sequential(*tl)
        self.bias_recon = nn.Parameter(torch.zeros(1))
        self.bias_deriv = nn.Parameter(torch.zeros(1))
        x = np.linspace(0, 1.0, N, endpoint=False)
        X, Y = np.meshgrid(x, x, indexing="ij")
        self.register_buffer("coords", torch.from_numpy(np.stack([X.ravel(), Y.ravel()], -1).astype(np.float32)))

    def forward(self, u, noise=0.0):
        s = u[:, ::SENSOR_STRIDE, ::SENSOR_STRIDE].reshape(u.shape[0], -1)
        if noise > 0:
            s = s + torch.randn_like(s) * noise * s.std(dim=1, keepdim=True)
        b = self.branch(s)
        br, bd = b[:, :b.shape[1] // 2], b[:, b.shape[1] // 2:]
        t = self.trunk(self.coords)
        rec = (torch.einsum("bp,np->bn", br, t) + self.bias_recon).view(-1, N, N)
        ut = (torch.einsum("bp,np->bn", bd, t) + self.bias_deriv).view(-1, N, N)
        return rec, ut


class ConvBranch(nn.Module):
    def __init__(self, in_ch, P=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(in_ch, 64, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.GELU())
        self.head = nn.Linear(256, P)

    def forward(self, x):
        return self.head(self.enc(x).mean(dim=(-2, -1)))


class NOMAD(nn.Module):
    def __init__(self, T_in, n=128, hidden=128, n_layers=4):
        super().__init__()
        self.n = n
        self.branch = ConvBranch(T_in, n)
        layers = [nn.Linear(3 + n, hidden), nn.GELU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers.append(nn.Linear(hidden, 1))
        self.decoder = nn.Sequential(*layers)
        ys = torch.linspace(-1, 1, N)
        gy, gx = torch.meshgrid(ys, ys, indexing="ij")
        self.register_buffer("coords", torch.stack([gx.reshape(-1), gy.reshape(-1)], 1))

    def forward(self, x, delta):                       # x (B, T, N, N), delta (B,) in units of 10 min
        B = x.shape[0]
        beta = self.branch(x)
        inp = torch.cat([self.coords.unsqueeze(0).expand(B, -1, -1),
                         delta.view(B, 1, 1).expand(B, N * N, 1).to(x.dtype),
                         beta.unsqueeze(1).expand(B, N * N, self.n)], dim=-1)
        return self.decoder(inp).view(B, N, N)


def make_model():
    torch.manual_seed(args.seed)
    return (TIDeepONet((N // SENSOR_STRIDE) ** 2) if args.model == "tideeponet" else NOMAD(TIN)).to(dev)


def predict(m, u, delta):
    """tideeponet: u (B, N, N) -> one Euler step of length delta; nomad: history (B, T, N, N) -> direct prediction."""
    if args.model == "tideeponet":
        rec, ut = m(u)
        d = delta if torch.is_tensor(delta) else torch.full((u.shape[0],), float(delta), device=u.device)
        return rec + d.view(-1, 1, 1) * ut
    d = delta if torch.is_tensor(delta) else torch.full((u.shape[0],), float(delta), device=u.device)
    return m(u, d)


model = make_model()
n_params = sum(q.numel() for q in model.parameters())
print(f"{args.model}: {n_params:,} parameters, input frames {TIN}", flush=True)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
gen = torch.Generator(device=dev)
gen.manual_seed(args.seed)


def hist_at(X, t_obs):
    """X (B, T_obs_or_all, N, N) integer frames on the device, observed index t_obs (B,) or int -> model input."""
    if TIN == 1:
        return to_float(X[:, t_obs]) if isinstance(t_obs, int) else to_float(X[torch.arange(len(t_obs)), t_obs])
    return to_float(X[:, t_obs - TIN + 1:t_obs + 1])


@torch.no_grad()
def val_error(m):
    """observed frames from ORIGIN_OBS: leads 1..6 observed frames (tideeponet: chained 10-min steps; nomad: direct)."""
    se = 0.0
    for i in range(0, len(val_np), args.eval_batch):
        X = torch.from_numpy(val_np[i:i + args.eval_batch]).to(dev)
        u = hist_at(X, ORIGIN_OBS)
        for k in range(1, HORIZON_OBS + 1):
            pred = predict(m, u, 1.0) if args.model == "tideeponet" else predict(m, u, float(k))
            if args.model == "tideeponet":
                u = pred
            se += float(((pred - to_float(X[:, ORIGIN_OBS + k])) ** 2).double().sum())
    return se / (len(val_np) * HORIZON_OBS * N * N)


# ---------------- training ----------------
history, best_val, best_it, start_it, train_prev = [], float("inf"), 0, 1, 0.0
if CK is not None:
    model.load_state_dict(CK["model"]); opt.load_state_dict(CK["opt"]); sched.load_state_dict(CK["sched"])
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
ar = torch.arange(1 - TIN, 1, device=dev)
for it in range(start_it, (0 if TRAINED else args.steps) + 1):
    if over_budget():
        save_ckpt(it - 1, False)
        print(f"PAUSED at update {it - 1} (time budget), checkpoint saved", flush=True)
        raise SystemExit(0)
    k = torch.randint(1, KJ + 1, (args.batch,), device=dev, generator=gen)
    b = torch.randint(U.shape[0], (args.batch,), device=dev, generator=gen)
    s = (torch.rand(args.batch, device=dev, generator=gen) * (NT_OBS - k - (TIN - 1)).float()).long() + (TIN - 1)
    u1 = to_float(U[b, s + k])
    if args.model == "tideeponet":
        u0 = to_float(U[b, s])
        rec, ut = model(u0, noise=0.05)
        loss_r = torch.mean((rec - u0) ** 2)
        loss_s = torch.mean((rec + k.float().view(-1, 1, 1) * ut - u1) ** 2)
        loss = loss_r + 10.0 * loss_s
    else:
        u0 = to_float(U[b[:, None], s[:, None] + ar[None]])
        loss_r = loss_s = torch.mean((model(u0, k.float()) - u1) ** 2)
        loss = loss_s
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if it % args.log_every == 0 or it == 1:
        if not np.isfinite(loss.item()):
            print(f"step {it}: loss is not finite, stopping", flush=True)
            break
        mem = f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if it in (1, start_it) else ""
        print(f"step {it:6d} loss {loss.item():.4e} recon {loss_r.item():.3e} step {loss_s.item():.3e} "
              f"({time.time() - t0:.0f} s{mem})", flush=True)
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
torch.cuda.empty_cache()


# ---------------- test ----------------
def entry(se, ae, ev, n):
    cnt = n * N * N
    mse = se / cnt
    obs = (np.arange(1, HORIZON + 1) % SO) == 0
    return dict(lead_min=(DT * np.arange(1, HORIZON + 1)).tolist(), mse=mse.tolist(), mae=(ae / cnt).tolist(),
                mse_event_mean=ev.mean(0).tolist(), mse_event_se=(ev.std(0, ddof=1) / np.sqrt(len(ev))).tolist(),
                mean_all=float(mse.mean()), mean_observed_leads=float(mse[obs].mean()),
                mean_intermediate_leads=float(mse[~obs].mean()))


@torch.no_grad()
def evaluate(m, D, key):
    """key 'direct' (nomad): every lead from the observed history; key e (tideeponet, 5-min frames): q steps of e plus one
    remainder step (as evaluate_any of train_osgfno_sevir.py)."""
    se, ae, ev = np.zeros(HORIZON), np.zeros(HORIZON), []
    for i in range(0, len(D), args.eval_batch):
        X = torch.from_numpy(np.asarray(D[i:i + args.eval_batch])).to(dev)
        evb = np.zeros((X.shape[0], HORIZON))
        if key == "direct":
            h = to_float(X[:, ORIGIN - SO * (TIN - 1):ORIGIN + 1:SO])
            preds = [predict(m, h, Lf * DT / UNIT) for Lf in range(1, HORIZON + 1)]
        else:
            e = key
            chain = [to_float(X[:, ORIGIN])]
            for _ in range(HORIZON // e):
                chain.append(predict(m, chain[-1], e * DT / UNIT))
            preds = []
            for Lf in range(1, HORIZON + 1):
                q, r = divmod(Lf, e)
                preds.append(chain[q] if r == 0 else predict(m, chain[q], r * DT / UNIT))
        for Lf, pred in enumerate(preds, 1):
            d = pred - to_float(X[:, ORIGIN + Lf])
            se[Lf - 1] += float((d ** 2).double().sum()); ae[Lf - 1] += float(d.abs().double().sum())
            evb[:, Lf - 1] = (d ** 2).mean(dim=(1, 2)).cpu().numpy()
        ev.append(evb)
    return entry(se, ae, np.concatenate(ev), len(D))


final_sd = {k: v.clone() for k, v in model.state_dict().items()}
best_model = make_model()
best_model.load_state_dict(torch.load(os.path.join(out, "model_best.pt"), map_location=dev))
model.load_state_dict(final_sd)
model.eval(); best_model.eval()
keys = ["direct"] if args.model == "nomad" else [int(x) for x in args.eval_steps.split(",")]
summary = dict(name=args.name, model=args.model, params=n_params, input_frames=TIN,
               train_time_min=round(train_time / 60, 2), best_val=best_val, best_update=best_it)
for lab, m in (("best", best_model), ("final", model)):
    fn = os.path.join(out, f"test_{lab}.json")
    r = json.load(open(fn)) if (args.time_budget > 0 and os.path.exists(fn)) else \
        {"origin": ORIGIN, "obs_stride": SO, "anylead": {}}
    for key in keys:
        name = "direct" if key == "direct" else f"{key * DT:g}min"
        if name in r["anylead"]:
            continue
        if over_budget(0.6):
            print(f"PAUSED before test [{lab}] {name} (time budget)", flush=True)
            raise SystemExit(0)
        t1 = time.time()
        r["anylead"][name] = evaluate(m, test_np, key)
        json.dump(r, open(fn, "w"), indent=1)
        v = r["anylead"][name]
        print(f"test [{lab}] {name:>6} ({time.time() - t1:.0f} s): mean MSE {v['mean_all']:.4e} | "
              + " ".join(f"{L_:g}:{x:.3e}" for L_, x in zip(v["lead_min"], v["mse"])), flush=True)
    summary[lab] = {k: dict(mse=[round(x, 6) for x in v["mse"]], mean_all=v["mean_all"],
                            mean_observed_leads=v["mean_observed_leads"],
                            mean_intermediate_leads=v["mean_intermediate_leads"]) for k, v in r["anylead"].items()}
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
print("saved", out, flush=True)
