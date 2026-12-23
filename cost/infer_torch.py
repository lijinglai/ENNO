"""Inference cost of the PyTorch baselines and E-WSINDy (as cost/infer_jax.py): the prediction of u(t_100) from test
frame 9 for the whole test set in one batch (KdV 200, SH 30), with the inference used for the reported tables:
  OSG-FNO      chained jumps of K dt (K = 10): 10 network calls          (eval_osg_long.py "jump", run_osgfno_sh2d.py)
  NOMAD        chained queries of (nt_train - 1) dt = 10 dt: 10 calls     (eval_long_baselines.py)
  KNO          100 autoregressive steps with a 10-frame context            (eval_long_baselines.py, run_kno_sh2d.py)
  TI-DeepONet  100 RK4 steps of the learned u_t: 400 calls                 (eval_long_baselines.py)
  E-WSINDy     the identified PDE, Lawson RK4, 10 substeps per dt, float64 (eval_long_baselines.py, run_ewsindy_sh2d.py)
Seed-0 models of the reported runs.  2 warm-up rollouts, median of 5, FLOPs of one rollout (cost/flops.py), peak
allocated device memory during a rollout.

    source env_torch.sh && python cost/infer_torch.py --method kdv_kno
Output: results/cost/infer_<method>.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flops import torch_counter  # noqa: E402

METHODS = ["kdv_osgfno", "kdv_kno", "kdv_tideeponet", "kdv_nomad", "kdv_ewsindy", "sh_osgfno", "sh_kno", "sh_ewsindy"]
p = argparse.ArgumentParser()
p.add_argument("--method", choices=METHODS, required=True)
p.add_argument("--steps", type=int, default=100)
p.add_argument("--reps", type=int, default=5)
a = p.parse_args()
dev = torch.device("cuda")
S0, H = 9, a.steps
MODELS = os.path.join(ROOT, "results", "kdv_models")
count = lambda m: int(sum(q.numel() * (2 if q.is_complex() else 1) for q in m.parameters()))


def mlp(sizes, act, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(act())
    return nn.Sequential(*layers)


def kdv_data():
    from kdv.common import RESULTS, load
    meta, _, _, test, _ = load()
    return meta, test, RESULTS


def sh_data():
    meta = json.load(open(os.path.join(ROOT, "data", "sh2d", "meta.json")))
    test = np.load(os.path.join(ROOT, "data", "sh2d", "test.npy"), mmap_mode="r")
    return meta, test, os.path.join(ROOT, "results", "sh2d_main")


# -------------------------------------------------------------------------------------------------- KdV
def kdv_osgfno():
    meta, test, RES = kdv_data()
    sys.path.insert(0, os.path.join(ROOT, "baselines"))
    from osg_fno_1d import OSG_FNO_1d
    dt = meta["out_dt"]["train"]
    c = torch.load(os.path.join(RES, "osgfno_A_w22m24_b512_sg1_s0", "model.pt"), map_location=dev, weights_only=False)
    cfg, K, tmin, tmax = c["config"], c["config"]["max_k"], c["tmin"], c["tmax"]
    vmin, vmax = c["vmin"].to(dev), c["vmax"].to(dev)
    ur, um = vmax - vmin, 0.5 * (vmax + vmin)
    m = OSG_FNO_1d(cfg["modes"], cfg["width"], cfg["depth"], tmin, tmax).to(dev)
    m.load_state_dict(c["model_state"]); m.eval()

    def jump(u, tau):
        un = 2 * (u - um) / ur
        tn = torch.full_like(un, 2 * (tau - 0.5 * (tmax + tmin)) / (tmax - tmin))
        return m(torch.stack([un, tn], -1))[..., 0] * 0.5 * ur + um

    def run(u):
        for _ in range(H // K):
            u = jump(u, K * dt)
        return jump(u, (H % K) * dt) if H % K else u
    return m, run, torch.from_numpy(test[:, S0].astype(np.float32)).to(dev), H // K + (H % K > 0)


def kdv_kno():
    meta, test, RES = kdv_data()
    sys.path.insert(0, os.path.join(ROOT, "third_party"))
    import koopmanlab as kp
    c = torch.load(os.path.join(MODELS, "kno_o40m32_nt50_s0", "best.pt"),
                   map_location=dev, weights_only=False)
    km = kp.model.koopman(backbone="KNO1d", autoencoder="MLP", device=dev, t_in=10, o=40, m=32)
    km.compile()
    km.kernel.load_state_dict(c["model_params"]); km.kernel.eval()

    def run(xx):
        for _ in range(H):
            im, _ = km.kernel(xx)
            xx = torch.cat([xx[:, :, 1:], im[:, :, -1:]], -1)
        return xx[:, :, -1]
    xx = torch.from_numpy(test[:, S0 - 9:S0 + 1].astype(np.float32).transpose(0, 2, 1).copy()).to(dev)
    return km.kernel, run, xx, H


def kdv_tideeponet():
    meta, test, RES = kdv_data()
    L, N, dt = meta["L"], meta["N"], meta["out_dt"]["train"]
    c = torch.load(os.path.join(MODELS, "tideeponet100k_b2048cos200k_nt50_s0", "best.pt"), map_location=dev,
                   weights_only=False)
    cf = c["config"]
    bw, bl = cf["branch_width"] or cf["width"], cf["branch_layers"] or cf["layers"]
    tw, tl = cf["trunk_width"] or cf["width"], cf["trunk_layers"] or cf["layers"]
    coords = torch.from_numpy(np.linspace(0, L, N, endpoint=False, dtype=np.float32)[:, None]).to(dev)

    class TIDeepONet(nn.Module):
        def __init__(self):
            super().__init__()
            self.branch = mlp([N] + [bw] * bl + [cf["p"]], nn.Tanh)
            self.trunk = mlp([1] + [tw] * tl + [cf["p"]], nn.Tanh, last_act=True)

        def forward(self, u):
            return self.branch(u) @ self.trunk(coords).T

    model = TIDeepONet().to(dev)
    model.load_state_dict(c["model_state"]); model.eval()

    def run(u):
        for _ in range(H):
            k1 = model(u); k2 = model(u + 0.5 * dt * k1); k3 = model(u + 0.5 * dt * k2); k4 = model(u + dt * k3)
            u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return u
    return model, run, torch.from_numpy(test[:, S0].astype(np.float32)).to(dev), 4 * H


def kdv_nomad():
    meta, test, RES = kdv_data()
    N = meta["N"]
    c = torch.load(os.path.join(MODELS, "nomad_n64w93_cos200k_nt50_s0", "best.pt"), map_location=dev, weights_only=False)
    cf = c["config"]
    n, NT = cf["n"], cf["nt_train"]
    K = NT - 1

    class NOMAD(nn.Module):
        def __init__(self):
            super().__init__()
            self.branch = mlp([N] + [cf["width"]] * cf["layers"] + [n], nn.GELU)
            self.decoder = mlp([2 * n] + [cf["width"]] * cf["layers"] + [1], nn.GELU)

        def forward(self, u, y):
            b = self.branch(u)
            B_, P_ = len(u), y.shape[-2]
            yt = y.repeat(*([1] * (y.dim() - 1)), n // 2).expand(B_, P_, n)
            return self.decoder(torch.cat([yt, b.unsqueeze(1).expand(B_, P_, n)], -1)).squeeze(-1)

    model = NOMAD().to(dev)
    model.load_state_dict(c["model_state"]); model.eval()
    xn = torch.arange(N, dtype=torch.float32, device=dev) / N
    query = lambda u, k: model(u, torch.stack([torch.full_like(xn, k / NT), xn], -1))

    def run(u):
        for _ in range(H // K):
            u = query(u, K)
        return query(u, H % K) if H % K else u
    return model, run, torch.from_numpy(test[:, S0].astype(np.float32)).to(dev), H // K + (H % K > 0)


def kdv_ewsindy():
    meta, test, RES = kdv_data()
    L, N, dt = meta["L"], meta["N"], meta["out_dt"]["train"]
    sys.path.insert(0, os.path.join(ROOT, "baselines"))
    from weak_sindy_1d import library_term_names
    d = json.load(open(os.path.join(RES, "ewsindy_nt50_traj2030_nodealias_s0", "summary.json")))
    cf, ident = d["config"], d["identified"]
    coef = np.array([ident.get(nm, 0.0) for nm in library_term_names(cf["poly"], cf["maxq"])])
    k = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)
    lin = np.zeros(N // 2 + 1, complex); nl = {}; const = 0.0
    for j, c_ in enumerate(coef):                     # as eval_long_baselines.py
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

    def run(u):
        v = torch.fft.rfft(u)
        for _ in range(H * nsub):
            k1 = nonlin(v); k2 = nonlin(E * (v + 0.5 * h * k1)); k3 = nonlin(E * v + 0.5 * h * k2)
            k4 = nonlin(E2 * v + h * E * k3)
            v = E2 * v + h / 6 * (E2 * k1 + 2 * E * (k2 + k3) + k4)
        return torch.fft.irfft(v, n=N)
    return None, run, T(test[:, S0].astype(np.float64)), 4 * H * nsub


# -------------------------------------------------------------------------------------------------- SH
def sh_osgfno():
    meta, test, RES = sh_data()
    sys.path.insert(0, os.path.join(ROOT, "third_party"))
    from due.networks.fno import osg_fno2d
    dt, N = meta["dt"], meta["num_points"]
    c = torch.load(os.path.join(RES, "osgfno_sg_noise5_s0", "model.pt"), map_location=dev, weights_only=False)
    vmin, vmax, tmin, tmax = c["vmin"], c["vmax"], c["tmin"], c["tmax"]
    K = int(round(tmax / dt))
    model = osg_fno2d(np.array([vmin], np.float32), np.array([vmax], np.float32), tmin, tmax, c["config"],
                      multiscale=False).to(dev)
    model.load_state_dict(c["state_dict"]); model.eval()
    mid, rng = 0.5 * (vmax + vmin), vmax - vmin
    norm_t = lambda t: 2 * (t - 0.5 * (tmax + tmin)) / (tmax - tmin)

    def full(v, tau):
        tt = torch.full((v.shape[0], N, N, 1), norm_t(tau), device=dev)
        return model(torch.cat([v[..., None], tt], dim=-1))[..., 0]

    def run(u):
        v = 2 * (u - mid) / rng
        for _ in range(H // K):
            v = full(v, K * dt)
        if H % K:
            v = full(v, (H % K) * dt)
        return v * 0.5 * rng + mid
    return model, run, torch.from_numpy(np.asarray(test[:, S0]).astype(np.float32)).to(dev), H // K + (H % K > 0)


def sh_kno():
    meta, test, RES = sh_data()
    sys.path.insert(0, os.path.join(ROOT, "third_party"))
    import koopmanlab as kp
    c = torch.load(os.path.join(RES, "kno_noise5_s0", "model.pt"), map_location=dev, weights_only=False)
    cf = c["config"]
    km = kp.model.koopman(backbone="KNO2d", autoencoder="MLP", o=cf["o"], m=cf["m"], r=cf["r"], t_in=cf["t_in"],
                          device=dev)
    km.compile()
    km.kernel.load_state_dict(c["state_dict"]); km.kernel.eval()

    def run(xx):
        for _ in range(H):
            im, _ = km.kernel(xx)
            xx = torch.cat((xx[..., 1:], im[..., -1:]), dim=-1)
        return xx[..., -1]
    xx = torch.from_numpy(np.asarray(test[:, S0 - 9:S0 + 1]).astype(np.float32)).to(dev).permute(0, 2, 3, 1)
    return km.kernel, run, xx.contiguous(), H


def sh_ewsindy():
    meta, test, RES = sh_data()
    sys.path.insert(0, os.path.join(ROOT, "baselines"))
    from weak_sindy_2d import library_term_names_2d
    dt, N, L = meta["dt"], meta["num_points"], meta["domain_extent"]
    dx = L / N
    info = json.load(open(os.path.join(RES, "ewsindy_noise5_s0", "info.json")))
    POLY, MAXQ = info["config"]["poly_order"], info["config"]["max_q"]
    names = library_term_names_2d(POLY, MAXQ)
    coef = [info["identified"].get(nm, 0.0) for nm in names]
    k1d = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    kx, ky = k1d[:, None], (2 * np.pi * np.fft.rfftfreq(N, d=dx))[None, :]
    m1d = np.abs(np.fft.fftfreq(N, d=1.0 / N))
    dealias = (m1d[:, None] <= N / 4) & (np.fft.rfftfreq(N, d=1.0 / N)[None, :] <= N / 4)
    Lsym = np.zeros((N, N // 2 + 1), complex)
    nl_sym, c_const = {}, 0.0
    for name, c in zip(names, coef):                   # as run_ewsindy_sh2d.py
        if c == 0:
            continue
        if name == "1":
            c_const = c; continue
        rest = names.index(name) - 1
        p_ = rest // ((MAXQ + 1) * (MAXQ + 2) // 2) + 1
        r = rest % ((MAXQ + 1) * (MAXQ + 2) // 2)
        qt = 0
        while r >= qt + 1:
            r -= qt + 1; qt += 1
        qx = qt - r; qy = qt - qx
        sym = (1j * kx) ** qx * (1j * ky) ** qy
        if p_ == 1:
            Lsym = Lsym + c * sym
        else:
            nl_sym[p_] = nl_sym.get(p_, 0) + c * sym
    T = lambda x: torch.as_tensor(x, device=dev)
    Lsym_t, dealias_t = T(Lsym), T(dealias.astype(np.float64))
    nl_t = {p_: T(np.asarray(s, complex) * np.ones_like(Lsym)) for p_, s in nl_sym.items()}

    def nonlin(vh):
        u = torch.fft.irfft2(vh * dealias_t, s=(N, N))
        out = torch.zeros_like(vh)
        for p_, csym in nl_t.items():
            out = out + csym * torch.fft.rfft2(u ** p_)
        out = out * dealias_t
        if c_const:
            out[..., 0, 0] += c_const * N * N
        return out

    nsub = info["config"]["substeps"]; h = dt / nsub
    E, E2 = torch.exp(Lsym_t * h / 2), torch.exp(Lsym_t * h)

    def run(u):
        v = torch.fft.rfft2(u)
        for _ in range(H * nsub):
            k1 = nonlin(v); k2 = nonlin(E * (v + 0.5 * h * k1)); k3 = nonlin(E * v + 0.5 * h * k2)
            k4 = nonlin(E2 * v + h * E * k3)
            v = E2 * v + h / 6 * (E2 * k1 + 2 * E * (k2 + k3) + k4)
        return torch.fft.irfft2(v, s=(N, N))
    return None, run, T(np.asarray(test[:, S0]).astype(np.float64)), 4 * H * nsub


model, run, u0, calls = globals()[a.method]()
with torch.no_grad():
    for _ in range(2):
        run(u0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(a.reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        run(u0)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    peak = int(torch.cuda.max_memory_allocated())
    c = torch_counter()
    with c:
        run(u0)
res = dict(method=a.method, framework="torch", params=count(model) if model is not None else None, batch=len(u0),
           steps=H, model_calls=calls, rollout_s=float(np.median(times)),
           rollout_spread=float((max(times) - min(times)) / np.median(times)), flops=c.flops, flops_by=c.by,
           peak_mem_bytes=peak, device=torch.cuda.get_device_name())
os.makedirs(os.path.join(ROOT, "results", "cost"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "results", "cost", f"infer_{a.method}.json"), "w"), indent=1)
print(f"[infer] {a.method}: {res['rollout_s'] * 1e3:.2f} ms to t_{H} (batch {res['batch']}, {calls} calls), "
      f"{c.flops / 1e9:.3f} GFLOP, peak {peak / 2**20:.1f} MiB, params {res['params']}", flush=True)
