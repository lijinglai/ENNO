"""Error floor of the ENNO one-step formula with the TRUE g and F (no learning).

For phy_ks_cons: u_t = sum_j a_j d^j u - b u u_x (exponax convention, b = -convection_coef).
Computes relative one-step MSE of  v + tau F(v)  (and the phi1 variant) against APEBench data for several
tau, at the scenario's dt and at smaller dt (data regenerated with dt / r).

    source env_jax.sh && python apebench_1d/oracle_check.py
"""
import apebench
import numpy as np


def oracle_step(u, tau, a, b, L, K, phi1):
    N = u.shape[-1]
    m = np.arange(N // 2 + 1)
    k = 2 * np.pi * m / L
    g = sum(a[n] * (1j * k) ** n for n in range(len(a)))
    uh = np.fft.rfft(u, axis=-1) * (m <= K)
    vh = np.exp(tau * g) * uh
    v = np.fft.irfft(vh, n=N, axis=-1)
    vx = np.fft.irfft(1j * k * vh, n=N, axis=-1)
    Fh = np.fft.rfft(-b * v * vx, axis=-1) * (m <= K)
    if phi1:
        z = tau * g
        w = np.where(np.abs(z) < 1e-8, tau, tau * np.expm1(z) / np.where(z == 0, 1, z))
    else:
        w = tau
    return np.fft.irfft(vh + w * Fh, n=N, axis=-1)


for r in (1, 2, 5, 10):
    scene = apebench.scenarios.scenario_dict["phy_ks_cons"](num_train_samples=20, train_temporal_horizon=30 * r,
                                                            dt=0.1 / r)
    data = np.asarray(scene.get_train_data())[:, :, 0]          # (S, T+1, N)
    a = np.asarray(scene.a_coefs, float)
    b = -float(scene.convection_coef)
    L, N, dt = float(scene.domain_extent), data.shape[-1], float(scene.dt)
    var = data.var()
    line = [f"dt={dt:.3f}:"]
    for s in (1, 2, 3):
        x, y = data[:, :-s].reshape(-1, N), data[:, s:].reshape(-1, N)
        e0 = ((oracle_step(x, s * dt, a, b, L, N // 3, False) - y) ** 2).mean() / var
        e1 = ((oracle_step(x, s * dt, a, b, L, N // 3, True) - y) ** 2).mean() / var
        line.append(f"tau={s * dt:.3f} relMSE {e0:.1e} (phi1 {e1:.1e})")
    print("  ".join(line), flush=True)
print("max|u| =", float(np.abs(data).max()), " b =", b, " a =", a)
