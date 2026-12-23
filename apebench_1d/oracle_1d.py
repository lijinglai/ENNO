"""Step-size rule check for the five 1D APEBench scenarios (physical interface, all other settings default).

For dt = default * r, r in {1, 0.1, 0.01} (warm-up steps scaled by 1/r so the physical warm-up is unchanged):
  (1) data accuracy: one-step relMSE between the default stepper and a 4x-substep stepper from the same states
  (2) ENNO formula with the true g and F: one-step relMSE at tau = dt and 2 dt (paper formula and phi1)
Rule: largest dt with (1) < 1e-6 and (2, phi1, tau = dt) < 1e-4.

True models (exponax conventions, checked on KdV):
  Nonlinear (burgers_sc, kdv, ks):  F = b0 u^2 + b1 u u_x + b2 (1/2) u_x^2
  Convection (ks_cons):             F = -b u u_x,  b = -convection_coef
  Polynomial (fisher):              F = sum_i p_i u^i
    source env_jax.sh && python apebench_1d/oracle_1d.py
"""
import apebench
import jax
import jax.numpy as jnp
import numpy as np

SCEN = ["phy_burgers_sc", "phy_kdv", "phy_ks", "phy_ks_cons", "phy_fisher"]


def true_F(scene, v, vx):
    if hasattr(scene, "poly_coefs"):
        return sum(c * v**i for i, c in enumerate(scene.poly_coefs))
    if hasattr(scene, "convection_coef"):
        return scene.convection_coef * v * vx                   # -b u u_x with b = -convection_coef
    b = scene.b_coefs
    return b[0] * v**2 + b[1] * v * vx + 0.5 * b[2] * vx**2


def step(scene, u, tau, phi1):
    N = u.shape[-1]
    L = float(scene.domain_extent)
    m = np.arange(N // 2 + 1)
    k = 2 * np.pi * m / L
    mask = m <= N // 3
    g = sum(a * (1j * k) ** n for n, a in enumerate(scene.a_coefs))
    vh = np.exp(tau * g) * np.fft.rfft(u, axis=-1) * mask
    v = np.fft.irfft(vh, n=N, axis=-1)
    vx = np.fft.irfft(1j * k * vh, n=N, axis=-1)
    Fh = np.fft.rfft(true_F(scene, v, vx), axis=-1) * mask
    if phi1:
        z = tau * g
        small = np.abs(z) < 1e-8
        w = tau * np.where(small, 1.0, np.expm1(z) / np.where(small, 1.0, z))
    else:
        w = tau
    return np.fft.irfft(vh + w * Fh, n=N, axis=-1)


for name in SCEN:
    base = apebench.scenarios.scenario_dict[name]()
    dt0, wu0 = float(base.dt), int(base.num_warmup_steps)
    print(f"== {name}: default dt={dt0}, warm-up {wu0} steps, L={base.domain_extent}, N={base.num_points}, "
          f"a={tuple(base.a_coefs)}", flush=True)
    for r in (1, 0.1, 0.01):
        dt = dt0 * r
        kw = dict(dt=dt, num_warmup_steps=int(round(wu0 / r)), num_train_samples=8, train_temporal_horizon=20)
        sc = apebench.scenarios.scenario_dict[name](**kw)
        raw = np.asarray(sc.get_train_data())                       # (S, T+1, 1, N)
        data = raw[:, :, 0]
        var = data.var()
        # local (one-step) data accuracy: same states, default stepper vs 4x-substep stepper. Whole-trajectory
        # comparison is meaningless for chaotic scenarios (KS), where the warm-up amplifies any difference.
        fine_stepper = apebench.scenarios.scenario_dict[name](num_substeps=4 * int(sc.num_substeps),
                                                              **kw).get_ref_stepper()
        states = jnp.asarray(raw[:, :-1].reshape(-1, *raw.shape[2:]))
        d1 = np.asarray(jax.vmap(sc.get_ref_stepper())(states))
        d4 = np.asarray(jax.vmap(fine_stepper)(states))
        conv = ((d1 - d4) ** 2).mean() / var
        res = []
        for s in (1, 2):
            x, y = data[:, :-s].reshape(-1, data.shape[-1]), data[:, s:].reshape(-1, data.shape[-1])
            res.append((((step(sc, x, s * dt, False) - y) ** 2).mean() / var,
                        ((step(sc, x, s * dt, True) - y) ** 2).mean() / var))
        pers = ((data[:, 1:] - data[:, :-1]) ** 2).mean() / var
        ok = conv < 1e-6 and res[0][1] < 1e-4
        print(f"  dt={dt:<8g} data-vs-4x {conv:.1e} | ENNO tau=dt {res[0][0]:.1e} (phi1 {res[0][1]:.1e}) "
              f"| tau=2dt {res[1][0]:.1e} (phi1 {res[1][1]:.1e}) | persistence {pers:.1e} | {'OK' if ok else '--'}",
              flush=True)
