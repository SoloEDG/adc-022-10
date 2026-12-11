"""Cross-parameter per-sample norm and clipping factors."""
import numpy as np


def norm_sq(grad: np.ndarray) -> float:
    g = np.asarray(grad, dtype=np.float64)
    return float(np.dot(g, g))


def norm(grad: np.ndarray) -> float:
    return float(np.sqrt(norm_sq(grad)))


def clip_factor(norm_value: float, clip: float) -> float:
    if clip <= 0.0:
        raise ValueError("clip must be positive")
    if norm_value <= clip:
        return 1.0
    return float(clip / norm_value)


def clip_factors(grads: np.ndarray, clip: float) -> np.ndarray:
    """Factors for a (batch, params) gradient matrix."""
    g = np.asarray(grads, dtype=np.float64)
    sq = np.einsum("ij,ij->i", g, g)
    n = np.sqrt(np.maximum(sq, 0.0))
    return np.where(n <= clip, 1.0, clip / np.maximum(n, 1e-300))


def shard_norm_sq_partials(grad_shard: np.ndarray) -> np.ndarray:
    """Squared norm of each sample's local parameter shard."""
    g = np.asarray(grad_shard, dtype=np.float64)
    return np.einsum("ij,ij->i", g, g)


def combine_shard_norms_sq(parts) -> np.ndarray:
    """Correct global squared norm from per-shard squared norms."""
    if not parts:
        raise ValueError("no shard norms")
    total = np.array(parts[0], dtype=np.float64, copy=True)
    for p in parts[1:]:
        total += np.asarray(p, dtype=np.float64)
    return total
