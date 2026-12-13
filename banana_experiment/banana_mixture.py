"""Fixed banana geometry and independent samples conditional on the prior box."""

from typing import NamedTuple

import numpy as np

SIGMA = 0.21


class Mixture(NamedTuple):
    linear: np.ndarray
    quadratic: np.ndarray
    location: np.ndarray


def geometry(dim: int, count: int, low: float, high: float) -> Mixture:
    """Place the same central contours as bananas10.py. These are not support limits."""
    if dim < 2 or count not in (1, 2, 3):
        raise ValueError("Require dimension >= 2 and one to three components.")
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("Require finite increasing prior bounds.")
    rng = np.random.default_rng(42)
    components = []
    for _ in range(count):
        theta = np.r_[0, rng.permutation(np.arange(1, dim))] * np.pi / dim
        sign = rng.choice([-1.0, 1.0], dim)
        a = sign * 2.75 * np.cos(theta)
        b = sign * 1.32 * np.sin(theta)
        # Exact extrema on the central latent interval, including interior vertices.
        vertex = np.divide(-a, 2 * b, out=np.zeros_like(a), where=b != 0)
        t = np.stack(
            [np.full(dim, -2.45), np.full(dim, 2.45), vertex.clip(-2.45, 2.45)]
        )
        values = a * t + b * t**2
        pad = np.full(dim, 3.5 * SIGMA)
        pad[0] = 0.0
        left = low - values.min(0) + pad
        right = high - values.max(0) - pad
        if np.any(left > right):
            raise ValueError(
                "Box too narrow for fixed banana geometry. Use [-10,10] or wider."
            )
        components.append((a, b, rng.uniform(left, right)))
    return Mixture(*np.stack(components, axis=1))


def reference_samples(model: Mixture, n: int, low: float, high: float) -> np.ndarray:
    """Reject from the entire equal-weight mixture, preserving conditional masses."""
    if n < 2:
        raise ValueError("At least two reference draws are required.")
    rng = np.random.default_rng(123)
    k, dim = model.linear.shape
    samples = np.empty((n, dim))
    filled = 0
    while filled < n:
        size = min(n - filled, 65536)
        ids = rng.integers(k, size=size)
        z = rng.standard_normal((size, dim))
        t = z[:, :1]
        x = model.location[ids] + model.linear[ids] * t + model.quadratic[ids] * t**2
        x[:, 1:] += SIGMA * z[:, 1:]
        accepted = x[((x >= low) & (x <= high)).all(axis=1)]
        samples[filled : filled + len(accepted)] = accepted
        filled += len(accepted)
    return samples
