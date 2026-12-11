"""Noise generation and its random state.

Noise is addressed by an explicit key instead of being drawn from a long-lived
stream.  That makes the value for a given step reproducible no matter which
worker or shard asks for it, and makes retry behaviour explicit.
"""
import numpy as np

from .numpy_compat import seed_sequence


def generator(seed: int, key: int):
    return np.random.Generator(np.random.PCG64(seed_sequence(seed, key)))


def noise_vector(seed: int, key: int, size: int) -> np.ndarray:
    """Standard normal vector addressed by (seed, key)."""
    return generator(seed, key).standard_normal(int(size))


def noise_for_range(seed: int, key: int, size: int, start: int, stop: int) -> np.ndarray:
    """A parameter slice of the same keyed vector (shard invariant)."""
    return noise_vector(seed, key, size)[start:stop]


def released_noise_std(sigma: float, clip: float, batch: int) -> float:
    """Std of the noise on the *averaged* release for sensitivity clip/batch."""
    if batch <= 0:
        raise ValueError("batch must be positive")
    return float(sigma) * float(clip) / float(batch)


def sum_noise_std(sigma: float, clip: float) -> float:
    """Std of the noise when the released quantity is the clipped sum."""
    return float(sigma) * float(clip)
