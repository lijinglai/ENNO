"""Constants of the stability theorem for the five trained KdV and Swift-Hohenberg symbols (supplement): h omega,
h omega_-, h beta_+, h beta_I over the retained modes, and the resulting factor C of eps_obs for prediction steps below,
between and above the two training steps. numpy only.

Input: results/analysis/weights/ (export_weights.py)

    python analysis/stability_constants.py
"""
import numpy as np

import stability_states as sd

mu = lambda y: 1.0 if y == 0 else y / np.sin(y)


def a(p, rho, hb, t1b):
    cI = 1 / np.cos(t1b / 2)
    return cI * rho + mu(hb) * rho ** 2 if p == 2 else 3 * cI * rho + mu(hb) * rho ** 2 + 4 * 2 ** .5 * mu(1.5 * hb) * rho ** 3


def bound(p, x, ratio, hw, hwm, hbp, hb):
    """factor of eps_obs, tau1 = 2 tau0, delta = tau0 + x h, ratio = R/r, eta_obs <= 2 eps_obs"""
    best = np.inf
    if x >= 2:
        rho = np.exp(hw * x) / ratio
        if rho <= 1: best = 1 + 2 * a(p, rho, hb, 2 * hb) * (x - 1)
    elif x >= 1:
        rho = np.exp(hw * x + hbp * (2 - x)) / ratio
        if rho <= 1: best = 1 + 2 * a(p, rho, hb, 2 * hb) * (x - 1)
        rho = np.exp(hw * x) / ratio
        if rho <= 1: best = min(best, 1 + 4 * a(p, rho, hb, 2 * hb))
    else:
        rho = np.exp(hw + hwm * (1 - x)) / ratio
        if rho <= 1: best = 1 + 2 * a(p, rho, hb, 2 * hb) * abs(x)
        if x > 0 and rho * np.exp(hbp * x) <= 1:
            best = min(best, 1 + 2 * a(p, rho * np.exp(hbp * x), hb, 2 * hb) * (1 - x))
    return best / (1 + 2 * max(0, -x, x - 1))


def table(name, p, ratio, *q):
    for lab, lo, hi in (("0<d<=t0", -1 + 1e-9, 0), ("t0/2", -.5, -.5), ("t0<d<t1", 1e-9, 1 - 1e-9), ("t1<=d<=10t0", 1, 9)):
        v = [bound(p, x, ratio, *q) for x in np.linspace(lo, hi, 8001)]
        print(f"  {name} R/r={ratio} {lab:12s} sup C = {max(v):.4f}")


for cls, p, h in ((sd.KdV, 2, 1e-3), (sd.SH, 3, .1)):
    Ms = [cls(s) for s in range(5)]
    band = np.ones(len(Ms[0].g), bool)
    for tag in (("full",) if cls is sd.KdV else ("full", "low")):
        if tag == "low":
            band = (Ms[0].kk ** 2).sum(1) <= 4 + 1e-9
        q = []
        for M in Ms:
            g, gt = M.g[band], M.gt[band]
            q.append((h * max(0, g.real.max(), gt.real.max()), h * max(0, -g.real.min(), -gt.real.min()),
                      h * max(0, (g - gt).real.max()), h * np.abs((g - gt).imag).max()))
        q = np.array(q)
        print(cls.__name__, tag, "per seed: h omega, h omega_-, h beta_+, h beta_I\n", np.round(q, 4))
        w = q.max(0)
        print("  max over seeds", np.round(w, 4), " tau1*beta_I", round(2 * w[3], 4), " max Re gt", max(M.gt.real.max() for M in Ms))
        for ratio in ((5,) if cls is sd.KdV else (5, 10)):
            table(cls.__name__ + " " + tag, p, ratio, *w)
        print("  r e^{omega(delta-tau0)}/r at delta=10tau0:", np.exp(9 * w[0]))
    if cls is sd.KdV:
        for K in (100, 110, 120, 128, 130):
            kap = 2 * np.pi * np.arange(-K, K + 1) / 10
            b = [1j * kap ** 3 - sum(M.m["coefficients"][j] * (1j * kap) ** j for j in range(4)) for M in Ms]
            print("  K", K, "tau1*beta_I", max(2 * h * np.abs(x.imag).max() for x in b))
        print("  0.63 <-> a_2=1 real symbols:", (5 ** .5 - 1) / 2)
# largest rho with a_3 <= 1 for real symbols
rho = np.linspace(0, 1, 100001)
print("a_3(rho)=1 at rho =", rho[a(3, rho, 0, 0) <= 1].max())
