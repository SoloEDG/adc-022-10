"""Cross-process contribution merge.

Workers return immutable :class:`Contribution` messages.  Merging is the only
place where partial results become one logical-step update, so it is also the
place that must decide what a duplicate, a stale or an out-of-order message
means.
"""
from typing import Iterable

import numpy as np

from .types import Contribution


def merge_sum(contributions: Iterable[Contribution], size: int) -> np.ndarray:
    """Sum all contributions (baseline merge)."""
    total = np.zeros(int(size), dtype=np.float64)
    any_seen = False
    for c in contributions:
        any_seen = True
        total += np.asarray(c.values, dtype=np.float64)
    if not any_seen:
        return total
    return total


def merge_replica_means(contributions: Iterable[Contribution]) -> np.ndarray:
    """Average the per-worker means (baseline replica convention)."""
    values = [np.asarray(c.values, dtype=np.float64) for c in contributions]
    if not values:
        return np.zeros(0)
    return np.mean(np.stack(values, axis=0), axis=0)


def merge_replica_sum(contributions: Iterable[Contribution]) -> np.ndarray:
    values = [np.asarray(c.values, dtype=np.float64) for c in contributions]
    if not values:
        return np.zeros(0)
    return np.sum(np.stack(values, axis=0), axis=0)
