"""ENNO for M coupled fields w = (w^1, ..., w^M) on a periodic box, layout (M, N, ..., N): one step of the latent fields.

One step:  v^m = F^{-1}[exp(tau g) F w^m],   S_tau w = v + w(tau) f(Phi[v^1], ..., Phi[v^M])

g is one scalar symbol for all fields, as in ENNOnd (model_nd.py); f: R^{M n_feat} -> R^M reads the features of all fields
at a point and returns one value per field. With an f whose m-th output depends on Phi[v^m] only, through the same
function for every m, this is ENNOnd applied to each field (independent latent fields).
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from .model import ACTIVATIONS, zero_last_layer
from .model_nd import ENNOnd


class CoupledENNOnd(ENNOnd):
    n_fields: int = eqx.field(static=True)

    def __init__(self, *, n_fields, width=64, depth=3, activation="silu", zero_out=False, key, **kwargs):
        super().__init__(width=width, depth=depth, activation=activation, zero_out=zero_out, key=key, **kwargs)
        if self.pos_enc:
            raise ValueError("pos_enc is not implemented for coupled fields")
        self.n_fields = int(n_fields)
        mlp = eqx.nn.MLP(self.n_fields * len(self.feat_idx), self.n_fields, width, depth,
                         activation=ACTIVATIONS[activation], key=key)
        self.mlp = zero_last_layer(mlp) if zero_out else mlp

    def apply_f(self, phi):                                   # (M, n_feat, N, ..., N) -> (M, N, ..., N)
        flat = phi.reshape(self.n_fields * len(self.feat_idx), -1)
        return jax.vmap(self.mlp, in_axes=1, out_axes=1)(flat).reshape((self.n_fields,) + phi.shape[2:])

    def __call__(self, w, tau):                               # (M, N, ..., N) -> (M, N, ..., N)
        ks, mask = self.grids()
        g = self.symbol(ks)
        axes = tuple(range(-self.n_dims, 0))
        v_hat = jnp.exp(tau * g) * jnp.fft.rfftn(w, axes=axes) * mask
        phi = jax.vmap(lambda vh: self.features(vh, ks))(v_hat)
        f_hat = jnp.fft.rfftn(self.apply_f(phi) * jax.lax.stop_gradient(self.out_scale), axes=axes) * mask
        if self.phi1:
            z = tau * g
            small = jnp.abs(z) < 1e-4
            z_safe = jnp.where(small, 1.0, z)
            weight = tau * jnp.where(small, 1 + z / 2 + z**2 / 6, jnp.expm1(z_safe) / z_safe)
        else:
            weight = tau
        return jnp.fft.irfftn(v_hat + weight * f_hat, s=(self.N,) * self.n_dims, axes=axes)

    def nonlinear(self, w):
        ks, mask = self.grids()
        axes = tuple(range(-self.n_dims, 0))
        v_hat = jnp.fft.rfftn(w, axes=axes) * mask
        return self.apply_f(jax.vmap(lambda vh: self.features(vh, ks))(v_hat)) * self.out_scale
