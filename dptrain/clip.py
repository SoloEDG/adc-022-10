"""Clipping and accumulation of per-sample contributions.

The logical step is the privacy unit.  A physical micro-batch is only an
execution detail: splitting a step must not change how much each sample
contributes.

Clipping is per *parameter group* (see :mod:`dptrain.groups`): each sample's
weight-matrix block and bias block are clipped against their own bounds.  A
group that is spread over several parameter shards is still clipped exactly
once, using the norm reduced across all shards that own part of it.
"""
from typing import List, Sequence, Tuple

import numpy as np

from . import groups as groups_mod
from .norms import clip_factors, norm_sq


def chunk_bounds(n: int, chunk_size: int) -> List[Tuple[int, int]]:
    if n < 0:
        raise ValueError("negative count")
    if chunk_size <= 0:
        return [(0, n)] if n else []
    return [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]


def clipped_sum(grads: np.ndarray, factors: np.ndarray) -> np.ndarray:
    g = np.asarray(grads, dtype=np.float64)
    f = np.asarray(factors, dtype=np.float64)
    return np.sum(g * f[:, None], axis=0)


def mean_of_chunk_means(chunk_sums: Sequence[np.ndarray], counts: Sequence[int]) -> np.ndarray:
    """Average the per-chunk means (baseline accumulation convention)."""
    means = [np.asarray(s, dtype=np.float64) / float(c) for s, c in zip(chunk_sums, counts) if c]
    if not means:
        return np.zeros_like(np.asarray(chunk_sums[0])) if chunk_sums else np.zeros(0)
    return np.mean(np.stack(means, axis=0), axis=0)


def mean_of_sum(chunk_sums: Sequence[np.ndarray], counts: Sequence[int]) -> np.ndarray:
    """Correct accumulated mean over all samples in the logical step."""
    if not chunk_sums:
        return np.zeros(0)
    total = np.zeros_like(np.asarray(chunk_sums[0], dtype=np.float64))
    n = 0
    for s, c in zip(chunk_sums, counts):
        total += np.asarray(s, dtype=np.float64)
        n += int(c)
    if n == 0:
        return total
    return total / float(n)


def clip_and_chunk_mean(grads: np.ndarray, clip: float) -> Tuple[np.ndarray, float]:
    """Clip each sample and return the mean of the chunk plus its size."""
    g = np.asarray(grads, dtype=np.float64)
    factors = clip_factors(g, clip)
    total = clipped_sum(g, factors)
    return total / float(g.shape[0]), float(g.shape[0])


def sample_weight(count: int, total: int) -> float:
    """Weight a sample receives under the current accumulation convention."""
    return 1.0 / float(total)


def contribution_norm_sq(grads: np.ndarray) -> np.ndarray:
    g = np.asarray(grads, dtype=np.float64)
    return np.einsum("ij,ij->i", g, g)


# ----------------------------------------------------------------------
# per-group clipping (group-level, shard-agnostic)
# ----------------------------------------------------------------------
def group_norms_sq(grads: np.ndarray, groups: Sequence) -> np.ndarray:
    """Squared per-sample norm for every group, shape ``(batch, groups)``."""
    return groups_mod.sample_norms_sq(grads, groups)


def group_clip_factors(grads: np.ndarray, groups: Sequence) -> np.ndarray:
    """Per-sample factors ``(batch, groups)`` using each group's own bound."""
    return groups_mod.group_factors(grads, groups)


def clipped_group_sum(grads: np.ndarray, factors: np.ndarray,
                      groups: Sequence) -> np.ndarray:
    """Sum of group-clipped samples over the full flat vector."""
    return groups_mod.clipped_sum(grads, factors, groups)


def clipped_group_mean(grads: np.ndarray, groups: Sequence,
                       count: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """Clip a micro-batch per group and return ``(mean, factors)``.

    ``mean`` is over all samples in the micro-batch (``count`` defaults to the
    batch size).  This is the single clipping site: callers must pass every
    column of a group here together, never one shard at a time.
    """
    g = np.asarray(grads, dtype=np.float64)
    if g.ndim != 2:
        raise ValueError("grads must be a (batch, params) matrix")
    factors = group_clip_factors(g, groups)
    n = int(g.shape[0] if count is None else count)
    if n <= 0:
        return np.zeros(g.shape[1], dtype=np.float64), factors
    return groups_mod.clipped_sum(g, factors, groups) / float(n), factors
