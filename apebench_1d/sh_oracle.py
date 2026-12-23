"""Swift-Hohenberg 2D (APEBench phy_sh defaults): ENNO one-step error floor with the TRUE g and f,
and the accuracy of the default APEBench data itself.

    u_t = r u - (kc + Laplace)^2 u + u^2 - u^3      (exponax; r = 0.7, kc = 1)
    g(k) = r - (kc - |k|^2)^2,   F(u) = u^2 - u^3

    source env_jax.sh && python apebench_1d/sh_oracle.py
"""
import apebench
import numpy as np


def sh(**kw):
    return apebench.scenarios.scenario_dict["phy_sh"](num_spatial_dims=2, num_train_samples=8,
                                                       train_temporal_horizon=12, **kw)


scene = sh()
data = np.asarray(scene.get_train_data())[:, :, 0]          # (S, T+1, N, N)
L, N, dt = float(scene.domain_extent), data.shape[-1], float(scene.dt)
r, kc = float(scene.reactivity), float(scene.critical_number)
poly = np.asarray(scene.polynomial_coefficients, float)
print(f"phy_sh: L={L:.4f} N={N} dt={dt} substeps={scene.num_substeps} r={r} kc={kc} poly={poly}; "
      f"data {data.shape}, std {data.std():.3f}, max|u| {np.abs(data).max():.3f}")

kx = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
ky = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)
K2 = kx[:, None] ** 2 + ky[None, :] ** 2
g = r - (kc - K2) ** 2
mx = np.fft.fftfreq(N, d=1 / N)
my = np.fft.rfftfreq(N, d=1 / N)
mask = np.sqrt(mx[:, None] ** 2 + my[None, :] ** 2) <= N // 2


def step(u, tau, phi1):
    vh = np.exp(tau * g) * np.fft.rfft2(u) * mask
    v = np.fft.irfft2(vh, s=(N, N))
    Fh = np.fft.rfft2(sum(c * v**i for i, c in enumerate(poly))) * mask
    w = tau * np.expm1(tau * g) / (tau * g) if phi1 else tau
    return np.fft.irfft2(vh + w * Fh, s=(N, N))


var = data.var()
for s in (1, 2, 3):
    x, y = data[:, :-s].reshape(-1, N, N), data[:, s:].reshape(-1, N, N)
    e0 = ((step(x, s * dt, False) - y) ** 2).mean() / var
    e1 = ((step(x, s * dt, True) - y) ** 2).mean() / var
    print(f"tau={s * dt:.1f}: ENNO-formula relMSE {e0:.2e}   (phi1 {e1:.2e})")

# accuracy of the default data: same ICs with 4x more internal substeps
fine = np.asarray(sh(num_substeps=4 * scene.num_substeps).get_train_data())[:, :, 0]
print(f"default data vs 4x finer solver: relMSE over trajectories {((data - fine) ** 2).mean() / var:.2e}, "
      f"one step {((data[:, 1] - fine[:, 1]) ** 2).mean() / var:.2e}")
