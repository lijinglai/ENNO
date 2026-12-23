"""t_{3/2} (1.5 dt after test frame 9; reference = test_dt5e-4 frame 2 * 9 + 3) for the saved KdV runs, 5 seeds.
Two inferences where they differ:
  step    one step of dt, then the method's half step (as its t_{1/2}) of dt/2
  direct  one evaluation at 1.5 dt (flow-map / jump / query methods)
Methods (--kind):
  persistence
  enno     results/kdv/<method>_s<seed>/model.eqx (rebuilt as eval_enno_long.py; needs env_jax.sh)
  osg      results/kdv/<method>_s<seed>/model.pt (as eval_osg_long.py)
  nomad    results/kdv_models/<method>_s<seed>/best.pt (train_nomad.py), branch = frame 9, query 1.5
  tidon    results/kdv_models/<method>_s<seed>/best.pt (train_tideeponet.py), RK4 steps
  ewsindy  identified PDE from results/kdv/<method>_s<seed>/summary.json, Lawson RK4 (10 substeps per dt, 5 per
           dt/2, no de-aliasing, as run_ewsindy_kdv.py); step and direct are the same integration
Output: results/kdv/t32_<method>.json (per-seed values) and printed mean +- std.

    source env_torch.sh && python kdv/eval_t32.py --kind osg --method osgfno_A_w22m24_b512_sg1
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kdv.common import DATA, MODELS, RESULTS, S0, load, rel_l2  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--kind", choices=["persistence", "enno", "osg", "nomad", "tidon", "ewsindy"], required=True)
p.add_argument("--method", default="persistence")
p.add_argument("--seeds", default="0,1,2,3,4")
a = p.parse_args()

meta, train, _, test, _ = load()
L, N, dt = meta["L"], meta["N"], meta["out_dt"]["train"]
ref = np.load(os.path.join(DATA, "test_dt5e-4.npy"))[:, 2 * S0 + 3]           # t0 + 1.5 dt
U0 = test[:, S0].astype(np.float32)


def torch_setup():
    import torch
    return torch, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def enno_fns(s):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from enno import ENNO, spectral_features
    d = os.path.join(RESULTS, f"{a.method}_s{s}")
    c = json.load(open(os.path.join(d, "summary.json")))["config"]
    from kdv.common import load_clean
    tr_s = load_clean()[0] if c.get("clean") else train            # scales as in training
    snaps = tr_s[:, ::50].reshape(-1, N)
    snaps = snaps[np.random.default_rng(0).permutation(len(snaps))[:256]]
    feat_scale = spectral_features(snaps, L, c["rho"], c["K"]).std(axis=(0, 2))
    out_scale = float(((tr_s[:, 10:] - tr_s[:, :-10]) / (10 * dt)).std())
    sk = ENNO(L=L, N=N, d=c["d"], M=c["M"], rho=c["rho"], K=c["K"], width=c["width"], depth=c["depth"],
              activation=c["act"], phi1=c["phi1"], feat_scale=feat_scale, out_scale=out_scale, zero_out=True,
              even_param=c["even_param"], theta0=c["theta0"], freeze_theta=c["freeze_theta"],
              fixed={int(x.split("=")[0]): float(x.split("=")[1]) for x in c["fix"].split(",") if x},
              key=jax.random.PRNGKey(0))
    from kdv import latent
    model = eqx.tree_deserialise_leaves(os.path.join(d, "model.eqx"), latent.wrap(sk, c))
    adv = lambda u, tau: jax.vmap(model, in_axes=(0, None))(u[:, None], tau)[:, 0]
    u0 = jnp.asarray(U0)
    # "step": dt then dt/2, staying in the latent space between the two (identical for the plain model)
    two = jax.vmap(lambda u: latent.decode(model, latent.step(model, latent.step(model, latent.encode(model, u), dt),
                                                               0.5 * dt)))
    return dict(step=np.asarray(two(u0)), direct=np.asarray(adv(u0, 1.5 * dt)))


def osg_fns(s):
    torch, dev = torch_setup()
    sys.path.insert(0, os.path.join(ROOT, "baselines"))
    from osg_fno_1d import OSG_FNO_1d
    c = torch.load(os.path.join(RESULTS, f"{a.method}_s{s}", "model.pt"), map_location=dev, weights_only=False)
    cfg, tmin, tmax = c["config"], c["tmin"], c["tmax"]
    vmin, vmax = c["vmin"].to(dev), c["vmax"].to(dev)
    ur, um = vmax - vmin, 0.5 * (vmax + vmin)
    m = OSG_FNO_1d(cfg["modes"], cfg["width"], cfg["depth"], tmin, tmax).to(dev)
    m.load_state_dict(c["model_state"]); m.eval()

    def jump(u, tau):                              # as eval_osg_long.py
        un = 2 * (u - um) / ur
        tn = torch.full_like(un, 2 * (tau - 0.5 * (tmax + tmin)) / (tmax - tmin))
        return m(torch.stack([un, tn], -1))[..., 0] * 0.5 * ur + um

    with torch.no_grad():
        u0 = torch.from_numpy(U0).to(dev)
        return dict(step=jump(jump(u0, dt), 0.5 * dt).cpu().numpy(), direct=jump(u0, 1.5 * dt).cpu().numpy())


def mlp(nn, sizes, act, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(act())
    return nn.Sequential(*layers)


def nomad_fns(s):
    torch, dev = torch_setup()
    import torch.nn as nn
    c = torch.load(os.path.join(MODELS, f"{a.method}_s{s}", "best.pt"), map_location=dev, weights_only=False)
    cf = c["config"]
    n, NT = cf["n"], cf["nt_train"]

    class NOMAD(nn.Module):                        # as train_nomad.py
        def __init__(self):
            super().__init__()
            self.branch = mlp(nn, [N] + [cf["width"]] * cf["layers"] + [n], nn.GELU)
            self.decoder = mlp(nn, [2 * n] + [cf["width"]] * cf["layers"] + [1], nn.GELU)

        def forward(self, u, y):
            b = self.branch(u)
            B_, P_ = len(u), y.shape[-2]
            yt = y.repeat(*([1] * (y.dim() - 1)), n // 2).expand(B_, P_, n)
            return self.decoder(torch.cat([yt, b.unsqueeze(1).expand(B_, P_, n)], -1)).squeeze(-1)

    model = NOMAD().to(dev)
    model.load_state_dict(c["model_state"]); model.eval()
    xn = torch.arange(N, dtype=torch.float32, device=dev) / N
    y = torch.stack([torch.full_like(xn, 1.5 / NT), xn], -1)                   # (N, 2): elapsed 1.5 dt
    with torch.no_grad():
        out = model(torch.from_numpy(U0).to(dev), y).cpu().numpy()
    return dict(direct=out)


def tidon_fns(s):
    torch, dev = torch_setup()
    import torch.nn as nn
    c = torch.load(os.path.join(MODELS, f"{a.method}_s{s}", "best.pt"), map_location=dev, weights_only=False)
    cf = c["config"]
    bw, bl = cf["branch_width"] or cf["width"], cf["branch_layers"] or cf["layers"]
    tw, tl = cf["trunk_width"] or cf["width"], cf["trunk_layers"] or cf["layers"]
    coords = torch.from_numpy(np.linspace(0, L, N, endpoint=False, dtype=np.float32)[:, None]).to(dev)

    class TIDeepONet(nn.Module):                   # as train_tideeponet.py
        def __init__(self):
            super().__init__()
            self.branch = mlp(nn, [N] + [bw] * bl + [cf["p"]], nn.Tanh)
            self.trunk = mlp(nn, [1] + [tw] * tl + [cf["p"]], nn.Tanh, last_act=True)

        def forward(self, u):
            return self.branch(u) @ self.trunk(coords).T

    model = TIDeepONet().to(dev)
    model.load_state_dict(c["model_state"]); model.eval()

    def rk4(u, tau):
        k1 = model(u); k2 = model(u + 0.5 * tau * k1); k3 = model(u + 0.5 * tau * k2); k4 = model(u + tau * k3)
        return u + tau / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    with torch.no_grad():
        u0 = torch.from_numpy(U0).to(dev)
        return dict(step=rk4(rk4(u0, dt), 0.5 * dt).cpu().numpy(), direct=rk4(u0, 1.5 * dt).cpu().numpy())


def ewsindy_fns(s):
    torch, dev = torch_setup()
    sys.path.insert(0, os.path.join(ROOT, "baselines"))
    from weak_sindy_1d import library_term_names
    d = json.load(open(os.path.join(RESULTS, f"{a.method}_s{s}", "summary.json")))
    cf, ident = d["config"], d["identified"]
    assert d.get("dealias") == "nodealias", d.get("dealias")
    coef = np.array([ident.get(nm, 0.0) for nm in library_term_names(cf["poly"], cf["maxq"])])
    k = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)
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

    def advance(u_, tau, nsub):
        h = tau / nsub
        E, E2 = torch.exp(lin_t * h / 2), torch.exp(lin_t * h)
        v = torch.fft.rfft(u_)
        for _ in range(nsub):
            k1 = nonlin(v)
            k2 = nonlin(E * (v + 0.5 * h * k1))
            k3 = nonlin(E * v + 0.5 * h * k2)
            k4 = nonlin(E2 * v + h * E * k3)
            v = E2 * v + h / 6 * (E2 * k1 + 2 * E * (k2 + k3) + k4)
        return torch.fft.irfft(v, n=N)

    nsub = cf["substeps"]
    with torch.no_grad():
        u0 = T(U0.astype(np.float64))
        return dict(step=advance(advance(u0, dt, nsub), 0.5 * dt, nsub // 2).cpu().numpy())


FNS = dict(enno=enno_fns, osg=osg_fns, nomad=nomad_fns, tidon=tidon_fns, ewsindy=ewsindy_fns)
seeds = [0] if a.kind == "persistence" else [int(x) for x in a.seeds.split(",")]
vals = {}
for s in seeds:
    preds = dict(step=U0) if a.kind == "persistence" else FNS[a.kind](s)
    for name, pr in preds.items():
        e = float(rel_l2(np.asarray(pr, np.float64), ref).mean() * 100)
        vals.setdefault(name, []).append(e)
        print(f"{a.method} seed {s} {name}: t_3/2 {e:.3f}%", flush=True)
for name, v in vals.items():
    v = np.array(v)
    print(f"MEAN {a.method} {name}: t_3/2 {v.mean():.3f} +- {v.std(ddof=1) if len(v) > 1 else 0:.3f}  (seeds {seeds})")
json.dump(dict(method=a.method, seeds=seeds, t_3_2=vals), open(os.path.join(RESULTS, f"t32_{a.method}.json"), "w"),
          indent=1)
