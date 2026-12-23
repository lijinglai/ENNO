"""Exponential-Nemytskii Neural Operator (ENNO), 1D periodic, single channel.

One step of size tau:
    v       = F^{-1}[ exp(tau g(k)) F u ]                      (exact linear flow, modes |m| <= K)
    S_tau u = v + w(tau) * f(Phi[v])                            (Nemytskii correction, filtered to |m| <= K)
with
    g(k)  = sum_{n=0}^{d} c_n (i k)^n                           (real c_n; odd orders free)
    Re g  = P(k^2), leading even term fixed to -exp(theta) k^{2M} (dissipative), lower even terms free
    Phi[v] = (v, v_x, ..., d^rho v / dx^rho), derivatives evaluated spectrally
    w(tau) = tau                     (paper, default)
           = tau * phi1(tau g(k))    (optional, exact Duhamel weight with F frozen; phi1(z) = (e^z - 1)/z)

Arrays use the APEBench layout (channels, N) with channels = 1.
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

ACTIVATIONS = {"silu": jax.nn.silu, "tanh": jnp.tanh, "gelu": jax.nn.gelu, "softplus": jax.nn.softplus}


def zero_last_layer(mlp):
    """Zero the output layer of f, so training starts from the purely linear flow (as in the paper)."""
    last = mlp.layers[-1]
    return eqx.tree_at(lambda m: (m.layers[-1].weight, m.layers[-1].bias), mlp,
                       (jnp.zeros_like(last.weight), jnp.zeros_like(last.bias)))


class ENNO(eqx.Module):
    # trainable
    c_free: jax.Array          # c_n for n in free_orders
    theta: jax.Array           # leading even coefficient = -exp(theta) (unused if M = 0)
    mlp: eqx.nn.MLP            # f: R^{rho+1} -> R
    # fixed (excluded from gradients via stop_gradient)
    feat_scale: jax.Array      # per-feature normalisation of Phi
    out_scale: jax.Array       # scale of f's output
    # static configuration
    L: float = eqx.field(static=True)
    N: int = eqx.field(static=True)
    d: int = eqx.field(static=True)
    M: int = eqx.field(static=True)
    rho: int = eqx.field(static=True)
    K: int = eqx.field(static=True)
    phi1: bool = eqx.field(static=True)
    free_orders: tuple = eqx.field(static=True)
    t_scale: float = eqx.field(static=True)    # symbol scaling: g(k) = (1/t_scale) sum chat_n (i k / k_scale)^n
    k_scale: float = eqx.field(static=True)
    even_param: str = eqx.field(static=True, default="exp")   # leading even coefficient -exp(theta) or -softplus
    freeze_theta: bool = eqx.field(static=True, default=False)  # keep theta at its initial value
    fixed: tuple = eqx.field(static=True, default=())          # ((n, physical c_n), ...) held fixed

    def __init__(self, *, L, N, d=4, M=2, rho=2, K=None, width=64, depth=3, activation="silu",
                 phi1=False, feat_scale=None, out_scale=1.0, theta0=np.log(1e-3), zero_out=False,
                 t_scale=1.0, k_scale=1.0, even_param="exp", freeze_theta=False, fixed=None, key):
        """t_scale, k_scale: trainable symbol coefficients are chat_n = c_n * t_scale * k_scale^n (dimensionless
        with t_scale = dt and k_scale = 2 pi K / L), so one learning rate fits domains of any size.
        The defaults (1, 1) give the unscaled parametrisation.
        even_param: 'exp' (default) or 'softplus' (-softplus(theta)); theta0 is the raw theta.
        freeze_theta: theta is not trained (e.g. theta0 = -30 fixes the leading even coefficient at ~0).
        fixed: {n: c_n} physical coefficients held at the given values (overrides the trained ones, including
        the constrained leading even coefficient), e.g. {3: -1.0, 2: 0.0}."""
        if even_param not in ("exp", "softplus"):
            raise ValueError(even_param)
        self.even_param, self.freeze_theta = even_param, bool(freeze_theta)
        self.fixed = tuple(sorted((int(n), float(v)) for n, v in (fixed or {}).items()))
        if any(not 0 <= n <= d for n, _ in self.fixed):
            raise ValueError(f"fixed orders must lie in 0..{d}: {self.fixed}")
        if 2 * M > d:
            raise ValueError("highest even order 2M must not exceed d")
        self.L, self.N, self.d, self.M, self.rho = float(L), int(N), int(d), int(M), int(rho)
        self.K = int(N // 3 if K is None else K)          # default: 2/3 de-aliasing rule
        self.phi1 = bool(phi1)
        self.t_scale, self.k_scale = float(t_scale), float(k_scale)
        self.free_orders = tuple(n for n in range(d + 1) if not (M > 0 and n == 2 * M))
        self.c_free = jnp.zeros(len(self.free_orders))
        self.theta = jnp.asarray(float(theta0))
        mlp = eqx.nn.MLP(rho + 1, "scalar", width, depth, activation=ACTIVATIONS[activation], key=key)
        self.mlp = zero_last_layer(mlp) if zero_out else mlp
        self.feat_scale = jnp.ones(rho + 1) if feat_scale is None else jnp.asarray(feat_scale)
        self.out_scale = jnp.asarray(float(out_scale))

    # ---- linear part -------------------------------------------------------
    def scaled_coefficients(self) -> jax.Array:
        """Trainable (dimensionless) coefficients chat_0..chat_d."""
        c = jnp.zeros(self.d + 1).at[jnp.array(self.free_orders)].set(self.c_free)
        if self.M > 0:
            # chat_{2M} (ik)^{2M} = chat_{2M} (-1)^M k^{2M} must equal -exp(theta) k^{2M} (or -softplus(theta))
            th = jax.lax.stop_gradient(self.theta) if self.freeze_theta else self.theta
            pos = jax.nn.softplus(th) if self.even_param == "softplus" else jnp.exp(th)
            c = c.at[2 * self.M].set((-1.0) ** (self.M + 1) * pos)
        for n, v in self.fixed:
            c = c.at[n].set(v * self.t_scale * self.k_scale**n)
        return c

    def coefficients(self) -> jax.Array:
        """Physical coefficient vector c_0..c_d of g(k) = sum c_n (ik)^n."""
        n = jnp.arange(self.d + 1)
        return self.scaled_coefficients() / (self.t_scale * self.k_scale**n)

    def wavenumbers(self):
        m = jnp.arange(self.N // 2 + 1)
        return 2 * jnp.pi * m / self.L, (m <= self.K)

    def symbol(self, k):
        c = self.scaled_coefficients()
        ik = 1j * k / self.k_scale
        return sum(c[n] * ik**n for n in range(self.d + 1)) / self.t_scale

    # ---- one step ----------------------------------------------------------
    def features(self, v_hat, k):
        ik = 1j * k
        feats = jnp.stack([jnp.fft.irfft(ik**j * v_hat, n=self.N) for j in range(self.rho + 1)])
        return feats / jax.lax.stop_gradient(self.feat_scale)[:, None]

    def __call__(self, u, tau):
        k, mask = self.wavenumbers()
        g = self.symbol(k)
        u_hat = jnp.fft.rfft(u[0]) * mask
        v_hat = jnp.exp(tau * g) * u_hat
        phi = self.features(v_hat, k)                                  # (rho+1, N)
        f_val = jax.vmap(self.mlp, in_axes=1)(phi) * jax.lax.stop_gradient(self.out_scale)
        f_hat = jnp.fft.rfft(f_val) * mask
        if self.phi1:
            z = tau * g
            small = jnp.abs(z) < 1e-4
            z_safe = jnp.where(small, 1.0, z)
            w = tau * jnp.where(small, 1 + z / 2 + z**2 / 6, jnp.expm1(z_safe) / z_safe)
        else:
            w = tau
        return jnp.fft.irfft(v_hat + w * f_hat, n=self.N)[None]

    def nonlinear(self, u):
        """f(Phi[u]) on the grid (no propagation), for diagnostics."""
        k, mask = self.wavenumbers()
        phi = self.features(jnp.fft.rfft(u[0]) * mask, k)
        return jax.vmap(self.mlp, in_axes=1)(phi) * self.out_scale


def spectral_features(u, L, rho, K=None):
    """Raw (unscaled) features (u, u_x, ..., d^rho u) of a batch u: (..., N) -> (..., rho+1, N)."""
    N = u.shape[-1]
    K = N // 3 if K is None else K
    m = np.arange(N // 2 + 1)
    k = 2 * np.pi * m / L
    u_hat = np.fft.rfft(u, axis=-1) * (m <= K)
    return np.stack([np.fft.irfft((1j * k) ** j * u_hat, n=N, axis=-1) for j in range(rho + 1)], axis=-2)
