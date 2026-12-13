"""JAX likelihoods. The uniform prior supplies the box restriction."""

import math

import jax
import jax.numpy as jnp
from banana_mixture import SIGMA, Mixture
from jax.scipy.special import logsumexp


class BananaLikelihood:
    def __init__(self, model: Mixture):
        a, b, self.location = (jnp.asarray(v, dtype=jnp.float64) for v in model)
        k, d = a.shape
        self.a, self.b = a, b
        self.log_k = math.log(k)
        # Triangular Jacobian with diagonal (a[0], sigma, ..., sigma).
        self.constant = (
            -0.5 * d * math.log(2 * math.pi)
            - jnp.log(jnp.abs(a[:, 0]))
            - (d - 1) * math.log(SIGMA)
        )
        # Unconditioned component moments using E[t^2]=1 and Var(t^2)=2.
        self.mean = self.location + b
        variance = (a**2 + 2 * b**2).at[:, 1:].add(SIGMA**2)
        self.precision = 1 / variance
        self.approx_constant = -0.5 * jnp.log(2 * jnp.pi * variance).sum(axis=-1)

    def components(self, x: jax.Array) -> jax.Array:
        """Return log component densities, shape (..., K) for points (..., D)."""
        delta = x[..., None, :] - self.location
        t = delta[..., 0] / self.a[:, 0]
        u = t[..., None]
        residual = (delta[..., 1:] - self.a[:, 1:] * u - self.b[:, 1:] * u**2) / SIGMA
        return self.constant - 0.5 * (t**2 + jnp.sum(residual**2, axis=-1))

    def loglike_single(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        value = logsumexp(self.components(x)) - self.log_k
        return value, jnp.empty((0,), dtype=value.dtype)

    def approximate(self, x: jax.Array) -> jax.Array:
        quad = jnp.sum((x - self.mean) ** 2 * self.precision, axis=-1)
        return logsumexp(self.approx_constant - 0.5 * quad) - self.log_k
