"""Long-horizon scoring (as eval_enno_long.py / eval_osg_long.py) of the saved KdV baselines, from test frame 9,
--steps steps of dt, relative L2 error (%) per step, mean over the 200 test trajectories:
  persistence                       u(t0 + k dt) = u(t0)
  kno     --method kno_o40m32_nt50  10-frame context = test frames 0..9, one-step autoregressive (eval_kno.py)
  tidon   --method tideeponet100k_b2048cos200k_nt50   RK4 steps of the learned u_t (train_tideeponet.py)
  ewsindy --method ewsindy_nt50_traj2030_nodealias   the identified PDE (summary.json) with run_ewsindy_kdv.py's Lawson RK4,
                                            10 substeps per dt, no de-aliasing
  nomad   --method nomad_n64w93_cos200k_nt50   protocol A, chained jumps of (nt_train - 1) dt plus one remainder query
Output: results/kdv/long_<method>.npz (err: seeds x steps) and the printed mean curve.

    source env_torch.sh && python kdv/eval_long_baselines.py --kind kno --method kno_o40m32_nt50
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kdv.common import MODELS, RESULTS, S0, load, rel_l2  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--kind", choices=["persistence", "kno", "tidon", "ewsindy", "nomad"], required=True)
p.add_argument("--method", default="persistence")
p.add_argument("--seeds", default="0,1,2,3,4")
p.add_argument("--steps", type=int, default=100)
p.add_argument("--o", type=int, default=40)
p.add_argument("--m", type=int, default=32)
p.add_argument("--nomad-k", type=int, default=0,
               help="NOMAD query length in dt per chained step; 0 = nt_train - 1 (default protocol), "
                    "1 = one-step autoregressive rollout (output long_<method>_k1.npz)")
a = p.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
meta, _, _, test, _ = load()
L, N, dt = meta["L"], meta["N"], meta["out_dt"]["train"]
ref = test[:, S0 + 1:S0 + 1 + a.steps]
u0 = torch.from_numpy(test[:, S0].astype(np.float32)).to(dev)


def kno_roll(s):
    sys.path.insert(0, os.path.join(ROOT, "third_party"))
    import koopmanlab as kp
    c = torch.load(os.path.join(MODELS, f"{a.method}_s{s}", "best.pt"),
                   map_location=dev, weights_only=False)
    km = kp.model.koopman(backbone="KNO1d", autoencoder="MLP", device=dev, t_in=10, o=a.o, m=a.m)
    km.compile()
    km.kernel.load_state_dict(c["model_params"]); km.kernel.eval()
    xx = torch.from_numpy(test[:, S0 - 9:S0 + 1].astype(np.float32).transpose(0, 2, 1).copy()).to(dev)
    preds = []
    for _ in range(a.steps):
        im, _ = km.kernel(xx)
        pr = im[:, :, -1]
        preds.append(pr.cpu().numpy())
        xx = torch.cat([xx[:, :, 1:], pr.unsqueeze(-1)], -1)
    return np.stack(preds, 1)


def tidon_roll(s):
    c = torch.load(os.path.join(MODELS, f"{a.method}_s{s}", "best.pt"), map_location=dev, weights_only=False)
    cf = c["config"]
    bw, bl = cf["branch_width"] or cf["width"], cf["branch_layers"] or cf["layers"]
    tw, tl = cf["trunk_width"] or cf["width"], cf["trunk_layers"] or cf["layers"]

    def mlp(sizes, last_act):
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2 or last_act:
                layers.append(nn.Tanh())
        return nn.Sequential(*layers)

    class TIDeepONet(nn.Module):                  # as train_tideeponet.py
        def __init__(self):
            super().__init__()
            self.branch = mlp([N] + [bw] * bl + [cf["p"]], last_act=False)
            self.trunk = mlp([1] + [tw] * tl + [cf["p"]], last_act=True)

        def forward(self, u):
            return self.branch(u) @ self.trunk(coords).T

    coords = torch.from_numpy(np.linspace(0, L, N, endpoint=False, dtype=np.float32)[:, None]).to(dev)
    model = TIDeepONet().to(dev)
    model.load_state_dict(c["model_state"]); model.eval()

    def rk4(u):
        k1 = model(u); k2 = model(u + 0.5 * dt * k1); k3 = model(u + 0.5 * dt * k2); k4 = model(u + dt * k3)
        return u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    u, preds = u0, []
    for _ in range(a.steps):
        u = rk4(u); preds.append(u.cpu().numpy())
    return np.stack(preds, 1)


def ewsindy_roll(s):
    sys.path.insert(0, os.path.join(ROOT, "baselines"))
    from weak_sindy_1d import library_term_names
    d = json.load(open(os.path.join(RESULTS, f"{a.method}_s{s}", "summary.json")))
    cf, ident = d["config"], d["identified"]
    assert d.get("dealias", "nodealias") == "nodealias", d.get("dealias")
    names = library_term_names(cf["poly"], cf["maxq"])
    coef = np.array([ident.get(n, 0.0) for n in names])
    dx = L / N
    k = 2 * np.pi * np.fft.rfftfreq(N, d=dx)
    lin = np.zeros(N // 2 + 1, complex); nl = {}; const = 0.0
    for j, c_ in enumerate(coef):                 # as run_ewsindy_kdv.py
        if c_ == 0:
            continue
        if j == 0:
            const = c_; continue
        pp, q = (j - 1) // (cf["maxq"] + 1) + 1, (j - 1) % (cf["maxq"] + 1)
        if pp == 1:
            lin = lin + c_ * (1j * k) ** q
        else:
            nl[pp] = nl.get(pp, 0) + c_ * (1j * k) ** q
    T = lambda x_: torch.as_tensor(x_, device=dev)
    lin_t = T(lin)
    nl_t = {pp: T(np.asarray(v, complex) * np.ones(N // 2 + 1)) for pp, v in nl.items()}

    def nonlin(vh):
        w = torch.fft.irfft(vh, n=N)
        out = torch.zeros_like(vh)
        for pp, s_ in nl_t.items():
            out = out + s_ * torch.fft.rfft(w ** pp)
        if const:
            out[..., 0] += const * N
        return out

    nsub = cf["substeps"]; h = dt / nsub
    E, E2 = torch.exp(lin_t * h / 2), torch.exp(lin_t * h)
    v = torch.fft.rfft(u0.double())
    preds = []
    for _ in range(a.steps):
        for _ in range(nsub):
            k1 = nonlin(v)
            k2 = nonlin(E * (v + 0.5 * h * k1))
            k3 = nonlin(E * v + 0.5 * h * k2)
            k4 = nonlin(E2 * v + h * E * k3)
            v = E2 * v + h / 6 * (E2 * k1 + 2 * E * (k2 + k3) + k4)
        preds.append(torch.fft.irfft(v, n=N).cpu().numpy())
    return np.stack(preds, 1)


def nomad_roll(s):
    """NOMAD (train_nomad.py, protocol A: branch = current frame) chained like OSG-FNO "direct": step n = q K + r
    is q queries at elapsed K dt (each fed back as the next branch input) and one query at r dt; K = nt_train - 1."""
    c = torch.load(os.path.join(MODELS, f"{a.method}_s{s}", "best.pt"), map_location=dev, weights_only=False)
    cf = c["config"]
    n, NT = cf["n"], cf["nt_train"]
    K = a.nomad_k if a.nomad_k > 0 else NT - 1

    def mlp(sizes):
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.GELU())
        return nn.Sequential(*layers)

    class NOMAD(nn.Module):                        # as train_nomad.py / eval_t32.py
        def __init__(self):
            super().__init__()
            self.branch = mlp([N] + [cf["width"]] * cf["layers"] + [n])
            self.decoder = mlp([2 * n] + [cf["width"]] * cf["layers"] + [1])

        def forward(self, u, y):
            b = self.branch(u)
            B_, P_ = len(u), y.shape[-2]
            yt = y.repeat(*([1] * (y.dim() - 1)), n // 2).expand(B_, P_, n)
            return self.decoder(torch.cat([yt, b.unsqueeze(1).expand(B_, P_, n)], -1)).squeeze(-1)

    model = NOMAD().to(dev)
    model.load_state_dict(c["model_state"]); model.eval()
    xn = torch.arange(N, dtype=torch.float32, device=dev) / N
    query = lambda u, k: model(u, torch.stack([torch.full_like(xn, k / NT), xn], -1))
    chain = [u0]
    for _ in range(a.steps // K):
        chain.append(query(chain[-1], K))
    preds = []
    for step in range(1, a.steps + 1):
        q, r = divmod(step, K)
        preds.append((chain[q] if r == 0 else query(chain[q], r)).cpu().numpy())
    return np.stack(preds, 1)


ROLL = dict(kno=kno_roll, tidon=tidon_roll, ewsindy=ewsindy_roll, nomad=nomad_roll)
seeds = [0] if a.kind == "persistence" else [int(x) for x in a.seeds.split(",")]
errs = []
for s in seeds:
    with torch.no_grad():
        pred = np.repeat(test[:, S0:S0 + 1], a.steps, 1) if a.kind == "persistence" else ROLL[a.kind](s)
    e = rel_l2(pred, ref).mean(0) * 100
    e = np.where(np.isfinite(e), e, np.inf)
    print(f"seed {s}: t1 {e[0]:.3f} t10 {e[9]:.3f} t50 {e[min(49, a.steps - 1)]:.3f} t{a.steps} {e[-1]:.3f}",
          flush=True)
    errs.append(e)
errs = np.array(errs)
suffix = f"_k{a.nomad_k}" if (a.kind == "nomad" and a.nomad_k > 0) else ""
np.savez(os.path.join(RESULTS, f"long_{a.method}{suffix}.npz"), err=errs)
print("MEAN", a.method, " ".join(f"{x:.3f}" for x in errs.mean(0)))
