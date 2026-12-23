"""APEBench phy_kdv (defaults, dt = 0.001): check the exponax sign convention of the nonlinearity and the ENNO
one-step error floor with the true symbol.

Assumed exponax convention: u_t = sum_j a_j d^j u + b0 u^2 + b1 (1/2)(u^2)_x + b2 (1/2) u_x^2.
The sign of the u u_x term is decided by comparing  F = +b1 u u_x  and  F = -b1 u u_x  against the data.

    source env_jax.sh && python apebench_1d/kdv_oracle.py
"""
import apebench
import numpy as np

scene = apebench.scenarios.scenario_dict["phy_kdv"](dt=0.001, num_train_samples=10, train_temporal_horizon=20)
data = np.asarray(scene.get_train_data())[:, :, 0]
a = np.asarray(scene.a_coefs, float)
b = np.asarray(scene.b_coefs, float)
L, N, dt = float(scene.domain_extent), data.shape[-1], float(scene.dt)
print(f"phy_kdv: L={L} N={N} dt={dt} a={a} b={b}; data {data.shape}, max|u| {np.abs(data).max():.3f}")

m = np.arange(N // 2 + 1)
k = 2 * np.pi * m / L
mask = m <= N // 3
g = sum(a[n] * (1j * k) ** n for n in range(len(a)))


def step(u, tau, sign, phi1=False):
    vh = np.exp(tau * g) * np.fft.rfft(u, axis=-1) * mask
    v = np.fft.irfft(vh, n=N, axis=-1)
    vx = np.fft.irfft(1j * k * vh, n=N, axis=-1)
    F = sign * b[1] * v * vx + b[0] * v**2 + 0.5 * b[2] * vx**2
    w = tau * np.expm1(tau * g) / np.where(tau * g == 0, 1, tau * g) if phi1 else tau
    w = np.where(np.abs(tau * g) < 1e-12, tau, w) if phi1 else w
    return np.fft.irfft(vh + w * np.fft.rfft(F, axis=-1) * mask, n=N, axis=-1)


var = data.var()
for sign in (+1, -1):
    line = [f"F = {sign * b[1]:+.1f} u u_x:"]
    for s in (1, 2):
        x, y = data[:, :-s].reshape(-1, N), data[:, s:].reshape(-1, N)
        e0 = ((step(x, s * dt, sign) - y) ** 2).mean() / var
        e1 = ((step(x, s * dt, sign, True) - y) ** 2).mean() / var
        line.append(f"tau={s * dt:g} relMSE {e0:.2e} (phi1 {e1:.2e})")
    print("  ".join(line))
x, y = data[:, :-1].reshape(-1, N), data[:, 1:].reshape(-1, N)
print(f"persistence relMSE at tau=dt: {((x - y) ** 2).mean() / var:.2e}")
print(f"max tau*|Im g| on retained modes at tau=2dt: {2 * dt * np.abs(g.imag[mask]).max():.3f} (theorem needs < pi/4)")
