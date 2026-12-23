"""One-step discrepancies eps_obs and eta_obs of the trained KdV and Swift-Hohenberg models on the propagated test states
(frame 9), and the two bounds of the stability theorem at the steps 3 tau, 5 tau and 10 tau (supplement, table of the
bounds on test states). Both maps have the form S_t u = exp(tA) u + t F(exp(tA) u); the reference has the coefficients
of the equation. Inner products by quadrature on finer grids. numpy only, CPU.

Input : results/analysis/weights/ (export_weights.py)
Output: results/analysis/stability_states_{kdv,sh}.json, one row per seed and step q (in units of tau); lists over the
        test states: unorm |u|, true |S u - S~ u| / t, eps, eta, rem (remainder term), bound (i), bound2 (ii), refF |F|.

    python analysis/stability_states.py kdv
    python analysis/stability_states.py sh          (about 2 GB of memory)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "analysis"
W = OUT / "weights"
QK, QS = 2048, 256                                    # quadrature points per direction for the learned nonlinearity
STEPS = (3, 5, 10)


def silu(z):
    return z / (1 + np.exp(-np.clip(z, -500, 500)))


def mlp(m, z):
    for j in range(4):
        z = z @ m[f"weight_{j}"].T + m[f"bias_{j}"]
        if j < 3:
            z = silu(z)
    return z[..., 0] * m["out_scale"]


class KdV:
    L, K, tau, omega = 10.0, 64, 1e-3, 0.0

    def __init__(self, seed):
        self.k = np.arange(-self.K, self.K + 1)
        self.kap = 2 * np.pi * self.k / self.L
        with np.load(W / f"kdv_s{seed}.npz") as z:
            self.m = {a: z[a].astype(float) for a in z.files}
        self.g = 1j * self.kap ** 3
        self.gt = sum(self.m["coefficients"][j] * (1j * self.kap) ** j for j in range(4))

    @classmethod
    def states(cls):
        u = np.load(W / "states_kdv.npy").astype(float)
        K, h = cls.K, np.fft.rfft(u, axis=-1) / 128
        c = np.zeros((len(u), 2 * K + 1), complex)
        c[:, K] = h[:, 0]
        c[:, K + 1:2 * K] = h[:, 1:K]
        c[:, 1:K] = np.conj(h[:, 1:K][:, ::-1])
        c[:, 0] = c[:, -1] = h[:, K].real / 2
        return c

    def norm(self, c):
        return np.sqrt(self.L * np.sum(np.abs(c) ** 2, axis=-1))

    def phys(self, c, n):
        p = np.zeros(c.shape[:-1] + (n,), complex)
        p[..., self.k % n] = c
        return (np.fft.ifft(p, axis=-1) * n).real

    def proj(self, v, n):
        return (np.fft.fft(v, axis=-1) / n)[..., self.k % n]

    def F(self, c):
        return -3j * self.kap * self.proj(self.phys(c, 512) ** 2, 512)

    def Ft(self, c):
        jets = np.stack([self.phys(c * (1j * self.kap) ** j, QK) / self.m["feat_scale"][j] for j in range(3)], -1)
        return self.proj(mlp(self.m, jets), QK)


class SH:
    L, K, tau, omega = 10 * np.pi, 53, 0.1, 0.7
    _g = np.stack(np.meshgrid(np.arange(-53, 54), np.arange(-53, 54), indexing="ij"), -1)
    modes = _g[(_g ** 2).sum(-1) <= 53 ** 2]

    def __init__(self, seed):
        kk = self.kk = 2 * np.pi * self.modes / self.L
        with np.load(W / f"sh_s{seed}.npz") as z:
            self.m = m = {a: z[a].astype(float) for a in z.files}
        k2 = (kk ** 2).sum(1)
        self.g = (0.7 - (1 - k2) ** 2).astype(complex)
        gt = np.zeros(len(kk), complex)
        for p, idx in zip(m["p_free"], m["free_idx"]):
            gt += p * np.prod(kk ** idx, axis=1) * (1 if int(sum(idx)) % 2 == 0 else 1j)
        gt -= np.exp(float(m["theta"])) * k2 ** 2
        mons = np.array([np.prod(kk ** idx, axis=1) for idx in m["top_idx"]])
        self.gt = gt - ((m["q"] @ mons) ** 2).sum(0)
        self.mult = np.array([np.prod((1j * kk) ** idx, axis=1) for idx in m["feat_idx"]]) / m["feat_scale"][:, None]

    @classmethod
    def states(cls):
        u = np.load(W / "states_sh.npy").astype(float)
        n = u.shape[-1]
        c = np.fft.fft2(u, axes=(-2, -1)) / n ** 2
        return c[:, cls.modes[:, 0] % n, cls.modes[:, 1] % n]

    def norm(self, c):
        return self.L * np.sqrt(np.sum(np.abs(c) ** 2, axis=-1))

    def phys(self, c, n):
        p = np.zeros(c.shape[:-1] + (n, n), complex)
        p[..., self.modes[:, 0] % n, self.modes[:, 1] % n] = c
        return (np.fft.ifft2(p, axes=(-2, -1)) * n * n).real

    def proj(self, v, n):
        return (np.fft.fft2(v, axes=(-2, -1)) / n ** 2)[..., self.modes[:, 0] % n, self.modes[:, 1] % n]

    def F(self, c):
        v = self.phys(c, 256)
        return self.proj(v ** 2 - v ** 3, 256)

    def Ft(self, c):
        r = np.empty_like(c)
        for i in range(len(c)):                       # one state at a time: memory
            jets = np.moveaxis(self.phys(c[i][None] * self.mult, QS), 0, -1)
            r[i] = self.proj(mlp(self.m, jets), QS)
        return r


def D(M, t, c):
    """(S_t - S~_t)/t in Fourier coefficients; stable for the large negative real parts of SH."""
    b = M.g - M.gt
    first = b.real <= 0
    lin = np.exp(t * np.where(first, M.gt, M.g)) * np.expm1(t * np.where(first, b, -b)) / t * np.where(first, 1, -1)
    return lin * c + M.F(np.exp(t * M.g) * c) - M.Ft(np.exp(t * M.gt) * c)


def run(cls, seeds=range(5)):
    c, h, rows = cls.states(), cls.tau, []
    fac, mult = (4 / 3, (1, -1)) if cls is KdV else (3.0, (1, -1, .5, -.5))       # constants and multiples in bound (ii)
    for s in seeds:
        t0, M = time.time(), cls(s)
        assert max(M.g.real.max(), M.gt.real.max()) <= M.omega + 1e-9, (M.g.real.max(), M.gt.real.max())
        B3 = M.norm((M.g - M.gt) ** 3 * c)
        for q in STEPS:
            m = q - 2
            true = M.norm(D(M, q * h, c))
            eps = np.zeros(len(c)); eta = np.zeros(len(c))
            for i in range(m + 1):
                y = np.exp(h * (i * M.g + (m - i) * M.gt)) * c
                d1, d0 = D(M, 2 * h, y), D(M, h, np.exp(h * M.gt) * y)
                eps = np.maximum(eps, np.maximum(M.norm(d1), M.norm(d0)))
                eta = np.maximum(eta, M.norm(d1 - d0))
            rem = m * (m + 1) / 12 * h ** 2 * np.exp(M.omega * q * h) * B3
            bound = eps + m * eta + rem
            assert (true <= bound * (1 + 1e-9)).all()
            # bound (ii): eta over the multiples t*y_a; the learned nonlinearity cancels, so no network is needed
            X, Y, eta2 = np.exp(h * M.g), np.exp(h * M.gt), np.zeros(len(c))
            for i in range(m + 1):
                y = X ** i * Y ** (m - i) * c
                for f in mult:
                    v = f * (X - Y) ** 2 / (2 * h) * y + M.F(f * X ** 2 * y) - M.F(f * X * Y * y)
                    eta2 = np.maximum(eta2, M.norm(v))
            bound2 = eps + fac * m * eta2
            assert (true <= bound2).all()
            rows.append(dict(seed=s, q=q, unorm=M.norm(c).tolist(), true=true.tolist(), eps=eps.tolist(),
                             eta=eta.tolist(), rem=rem.tolist(), bound=bound.tolist(), bound2=bound2.tolist(),
                             refF=M.norm(M.F(np.exp(q * h * M.g) * c)).tolist()))
        print(cls.__name__, "seed", s, f"{time.time() - t0:.0f}s", flush=True)
    return rows


if __name__ == "__main__":
    name = sys.argv[1]
    rows = run({"kdv": KdV, "sh": SH}[name])
    json.dump(rows, open(OUT / f"stability_states_{name}.json", "w"))
    f = lambda x: f"{np.median(x):.2f} [{x.min():.2f}, {x.max():.2f}]"
    print(name, "means over test states and seeds; ratio = bound / true, median [range]")
    for q in STEPS:
        a = {k: np.array([r[k] for r in rows if r["q"] == q]) for k in
             ("true", "eps", "eta", "rem", "bound", "bound2", "refF", "unorm")}
        print(q, {k: float(f"{v.mean():.4g}") for k, v in a.items()}, "| (i)", f(a["bound"] / a["true"]), "| (ii)",
              f(a["bound2"] / a["true"]), flush=True)
