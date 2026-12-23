"""ENNO on a periodic box in n = 1, 2 or 3 dimensions, single channel (APEBench layout (1, N, ..., N)).

One step:  v = F^{-1}[exp(tau g) F u],   S_tau u = v + w(tau) f(Phi[v])     (modes with |m| <= K, Euclidean)

Symbol  g(k) = P(k) + i Q(k), with real polynomials
    P(k) = sum_{|n| even, |n| < 2M} p_n k^n  +  P_2M(k),     P_2M(k) = -exp(theta) |k|^{2M} - sum_r q_r(k)^2
    Q(k) = sum_{|n| odd, |n| <= d} p_n k^n
P_2M is negative definite, so sup_k Re g < inf; lower even terms (anti-diffusion, mixed k1 k2) are free.
q_r are homogeneous of degree M with free coefficients (one q_r per degree-M monomial), initialised at 0.
In the (ik)^n convention of the paper, c_n = (-1)^{|n|/2} p_n for even |n| and c_n = (-1)^{(|n|-1)/2} p_n for odd |n|.

Phi[v] = all distinct partial derivatives of v through order rho (including v), evaluated spectrally.
w(tau) = tau (paper) or tau * phi1(tau g) (option).
"""
from __future__ import annotations

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .model import ACTIVATIONS, zero_last_layer


def multi_indices(n_dims, max_order, exact=None):
    out = []
    for order in range(max_order + 1) if exact is None else [exact]:
        for idx in itertools.product(range(order + 1), repeat=n_dims):
            if sum(idx) == order:
                out.append(idx)
    return out


class ENNOnd(eqx.Module):
    p_free: jax.Array            # coefficients of the free monomials (lower even orders + all odd orders up to d)
    theta: jax.Array
    q: jax.Array                 # (R, R) coefficients of the SOS terms q_r (rows) on degree-M monomials (cols)
    mlp: eqx.nn.MLP
    feat_scale: jax.Array
    out_scale: jax.Array
    L: float = eqx.field(static=True)
    N: int = eqx.field(static=True)
    n_dims: int = eqx.field(static=True)
    d: int = eqx.field(static=True)
    M: int = eqx.field(static=True)
    rho: int = eqx.field(static=True)
    K: float = eqx.field(static=True)
    phi1: bool = eqx.field(static=True)
    sos: bool = eqx.field(static=True)
    free_idx: tuple = eqx.field(static=True)
    top_idx: tuple = eqx.field(static=True)
    feat_idx: tuple = eqx.field(static=True)
    t_scale: float = eqx.field(static=True)    # g(k) = (1/t_scale) * polynomial in k / k_scale (see ENNO)
    k_scale: float = eqx.field(static=True)
    pos_enc: bool = eqx.field(static=True)     # option: f also gets (sin, cos)(2 pi x_j / L) for each direction j

    def __init__(self, *, L, N, n_dims, d=4, M=2, rho=2, K=None, width=64, depth=3, activation="silu",
                 phi1=False, sos=True, feat_scale=None, out_scale=1.0, theta0=np.log(1e-3), zero_out=False,
                 t_scale=1.0, k_scale=1.0, pos_enc=False, key):
        self.t_scale, self.k_scale = float(t_scale), float(k_scale)
        self.pos_enc = bool(pos_enc)
        if 2 * M > d:
            raise ValueError("highest even order 2M must not exceed d")
        self.L, self.N, self.n_dims, self.d, self.M, self.rho = float(L), int(N), int(n_dims), int(d), int(M), int(rho)
        self.K = float(N // 3 if K is None else K)
        self.phi1, self.sos = bool(phi1), bool(sos and M > 0)
        # free: all odd orders <= d, and even orders below 2M (even orders >= 2M would break the bound)
        # (M = 0: Re g is the constant c_0 only)
        free = [n for n in multi_indices(n_dims, d) if sum(n) % 2 == 1 or sum(n) < max(2 * M, 1)]
        self.free_idx = tuple(free)
        self.top_idx = tuple(multi_indices(n_dims, M, exact=M)) if M > 0 else tuple()
        self.feat_idx = tuple(multi_indices(n_dims, rho))
        self.p_free = jnp.zeros(len(free))
        self.theta = jnp.asarray(float(theta0))
        R = len(self.top_idx)
        self.q = jnp.zeros((max(R, 1), max(R, 1)))
        n_in = len(self.feat_idx) + (2 * self.n_dims if self.pos_enc else 0)
        mlp = eqx.nn.MLP(n_in, "scalar", width, depth, activation=ACTIVATIONS[activation], key=key)
        self.mlp = zero_last_layer(mlp) if zero_out else mlp
        self.feat_scale = jnp.ones(len(self.feat_idx)) if feat_scale is None else jnp.asarray(feat_scale)
        self.out_scale = jnp.asarray(float(out_scale))

    # ---- grids ---------------------------------------------------------------
    def grids(self):
        """Wavenumber arrays k_j (rfft layout) and the |m| <= K mask."""
        n = self.n_dims
        full = np.fft.fftfreq(self.N, d=1.0 / self.N)
        half = np.fft.rfftfreq(self.N, d=1.0 / self.N)
        axes = [full] * (n - 1) + [half]
        mesh = np.meshgrid(*axes, indexing="ij")
        mask = np.sqrt(sum(m**2 for m in mesh)) <= self.K
        ks = [jnp.asarray(2 * np.pi * m / self.L) for m in mesh]
        return ks, jnp.asarray(mask)

    @staticmethod
    def monomial(ks, idx):
        out = 1.0
        for k, e in zip(ks, idx):
            if e:
                out = out * k**e
        return out

    def symbol(self, ks):
        """Physical symbol g(k); internally a polynomial in k / k_scale divided by t_scale."""
        return self.scaled_symbol([k / self.k_scale for k in ks]) / self.t_scale

    def scaled_symbol(self, ks):
        P = 0.0
        Q = 0.0
        for c, idx in zip(self.p_free, self.free_idx):
            if sum(idx) % 2 == 0:
                P = P + c * self.monomial(ks, idx)
            else:
                Q = Q + c * self.monomial(ks, idx)
        if self.M > 0:
            k2 = sum(k**2 for k in ks)
            P = P - jnp.exp(self.theta) * k2**self.M
            if self.sos:
                mons = jnp.stack([self.monomial(ks, idx) * jnp.ones_like(k2) for idx in self.top_idx])
                qr = jnp.tensordot(self.q, mons, axes=1)            # (R, ...)
                P = P - jnp.sum(qr**2, axis=0)
        return P + 1j * Q

    # ---- one step -------------------------------------------------------------
    def features(self, v_hat, ks):
        axes = tuple(range(-self.n_dims, 0))
        feats = []
        for idx in self.feat_idx:
            mult = self.monomial([1j * k for k in ks], idx)
            feats.append(jnp.fft.irfftn(mult * v_hat, s=(self.N,) * self.n_dims, axes=axes))
        phi = jnp.stack(feats) / jax.lax.stop_gradient(self.feat_scale).reshape((-1,) + (1,) * self.n_dims)
        if self.pos_enc:                       # periodic position code, consistent with the periodic box
            ang = 2 * np.pi * np.arange(self.N) / self.N
            mesh = np.meshgrid(*([ang] * self.n_dims), indexing="ij")
            pos = np.stack([fn(a) for a in mesh for fn in (np.sin, np.cos)]).astype(np.float32)
            phi = jnp.concatenate([phi, jnp.asarray(pos)], axis=0)
        return phi

    def apply_f(self, phi):
        flat = phi.reshape(phi.shape[0], -1)
        return jax.vmap(self.mlp, in_axes=1)(flat).reshape(phi.shape[1:])

    def __call__(self, u, tau):
        ks, mask = self.grids()
        g = self.symbol(ks)
        axes = tuple(range(-self.n_dims, 0))
        u_hat = jnp.fft.rfftn(u[0], axes=axes) * mask
        v_hat = jnp.exp(tau * g) * u_hat
        f_val = self.apply_f(self.features(v_hat, ks)) * jax.lax.stop_gradient(self.out_scale)
        f_hat = jnp.fft.rfftn(f_val, axes=axes) * mask
        if self.phi1:
            z = tau * g
            small = jnp.abs(z) < 1e-4
            z_safe = jnp.where(small, 1.0, z)
            w = tau * jnp.where(small, 1 + z / 2 + z**2 / 6, jnp.expm1(z_safe) / z_safe)
        else:
            w = tau
        return jnp.fft.irfftn(v_hat + w * f_hat, s=(self.N,) * self.n_dims, axes=axes)[None]

    def nonlinear(self, u):
        ks, mask = self.grids()
        axes = tuple(range(-self.n_dims, 0))
        return self.apply_f(self.features(jnp.fft.rfftn(u[0], axes=axes) * mask, ks)) * self.out_scale

    # ---- diagnostics ------------------------------------------------------------
    def coefficients(self):
        """Expanded coefficients c_n in the (ik)^n convention, as {multi-index string: value}."""
        idxs = multi_indices(self.n_dims, max(self.d, 2 * self.M))
        # fit in the scaled variable (well conditioned), then convert to physical units
        rng = np.random.default_rng(0)
        pts = rng.uniform(-1.5, 1.5, size=(4 * len(idxs), self.n_dims))
        ks = [jnp.asarray(pts[:, j]) for j in range(self.n_dims)]
        g = np.asarray(self.scaled_symbol(ks))
        A = np.stack([np.prod(pts ** np.asarray(idx), axis=1) for idx in idxs], axis=1)
        p_re = np.linalg.lstsq(A, g.real, rcond=None)[0]
        p_im = np.linalg.lstsq(A, g.imag, rcond=None)[0]
        out = {}
        for idx, a, b in zip(idxs, p_re, p_im):
            o = sum(idx)
            c = (-1) ** (o // 2) * (a if o % 2 == 0 else b)
            out["".join(map(str, idx))] = float(c / (self.t_scale * self.k_scale**o))
        return out


def spectral_features_nd(u, L, rho, K=None):
    """Raw features of snapshots u: (B, N, ..., N) -> (B, n_feat, N, ..., N), numpy."""
    n = u.ndim - 1
    N = u.shape[-1]
    K = N // 3 if K is None else K
    full = np.fft.fftfreq(N, d=1.0 / N)
    half = np.fft.rfftfreq(N, d=1.0 / N)
    mesh = np.meshgrid(*([full] * (n - 1) + [half]), indexing="ij")
    mask = np.sqrt(sum(m**2 for m in mesh)) <= K
    ks = [2 * np.pi * m / L for m in mesh]
    axes = tuple(range(1, n + 1))
    uh = np.fft.rfftn(u, axes=axes) * mask
    feats = []
    for idx in multi_indices(n, rho):
        mult = np.ones_like(ks[0], dtype=complex)
        for k, e in zip(ks, idx):
            mult = mult * (1j * k) ** e
        feats.append(np.fft.irfftn(mult * uh, s=(N,) * n, axes=axes))
    return np.stack(feats, axis=1)
