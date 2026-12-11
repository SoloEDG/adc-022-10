"""Explicit parameter groups for per-group clipping and noise.

The flat parameter layout is defined by :mod:`dptrain.grads`: the weight matrix
is stored first (``classes * dim`` values, row major) and the bias vector last
(``classes`` values).  A :class:`ParamGroup` is a contiguous half-open range of
that flat vector together with its own clipping bound and noise multiplier.

Clipping and noise are *group* operations, never *shard* operations.  When a
group is spread over several parameter shards the per-sample norm is reduced
across every shard that owns a piece of the group and exactly one clip factor
and one noise vector are produced for the whole group.  Splitting a group into
independently clipped/noised pieces would multiply its sensitivity by the
number of pieces.
"""
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional, Sequence, Tuple

import numpy as np

# Token used to keep the noise of different groups independent while still
# being reproducible from (seed, step).
GROUP_KEY_STRIDE = 16


@dataclass(frozen=True)
class ParamGroup:
    """One contiguous parameter range with its own clip bound and sigma."""

    name: str
    start: int
    stop: int
    clip: float
    sigma: float = 0.0

    @property
    def size(self) -> int:
        return int(self.stop - self.start)

    def slice(self) -> slice:
        return slice(int(self.start), int(self.stop))

    def contains(self, index: int) -> bool:
        return self.start <= int(index) < self.stop

    def __post_init__(self):
        if self.start < 0 or self.stop < self.start:
            raise ValueError("invalid group bounds for %r" % (self.name,))
        if not (self.clip > 0.0):
            raise ValueError("group %r needs a positive clip bound" % (self.name,))
        if not (self.sigma >= 0.0):
            raise ValueError("group %r needs a non-negative sigma" % (self.name,))


def weight_bias_groups(classes: int, dim: int, clip_w: float, clip_b: float,
                       sigma_w: float = 0.0, sigma_b: float = 0.0) -> Tuple[ParamGroup, ...]:
    """The two business groups: weight matrix first, then the bias column."""
    classes = int(classes)
    dim = int(dim)
    if classes < 1 or dim < 1:
        raise ValueError("classes and dim must be positive")
    nw = classes * dim
    return (
        ParamGroup("weights", 0, nw, float(clip_w), float(sigma_w)),
        ParamGroup("bias", nw, nw + classes, float(clip_b), float(sigma_b)),
    )


def validate_groups(groups: Sequence[ParamGroup], size: int) -> None:
    """Groups must partition ``range(size)`` exactly once, in order."""
    if not groups:
        raise ValueError("at least one parameter group is required")
    cursor = 0
    seen = set()
    for g in groups:
        if g.name in seen:
            raise ValueError("duplicate group name %r" % (g.name,))
        seen.add(g.name)
        if g.start != cursor:
            raise ValueError("groups must be contiguous and ordered")
        cursor = g.stop
    if cursor != int(size):
        raise ValueError("groups cover %d of %d parameters" % (cursor, size))


def group_index(groups: Sequence[ParamGroup], position: int) -> int:
    """Index of the group owning a flat parameter position."""
    for i, g in enumerate(groups):
        if g.start <= position < g.stop:
            return i
    raise IndexError("parameter %d is not covered by any group" % (position,))


def overlaps(groups: Sequence[ParamGroup], start: int, stop: int
             ) -> Iterator[Tuple[int, ParamGroup, int, int]]:
    """Yield ``(group_index, group, local_start, local_stop)`` for a shard.

    ``local_start``/``local_stop`` are offsets inside the requested shard range,
    so ``grads[:, local_start:local_stop]`` can be clipped with the factor of
    the corresponding group.
    """
    start = int(start)
    stop = int(stop)
    for i, g in enumerate(groups):
        lo = max(start, g.start)
        hi = min(stop, g.stop)
        if lo < hi:
            yield i, g, lo - start, hi - start


# ----------------------------------------------------------------------
# per-sample group quantities
# ----------------------------------------------------------------------
def sample_norms_sq(grads: np.ndarray, groups: Sequence[ParamGroup]) -> np.ndarray:
    """Squared per-sample L2 norm inside each group: shape ``(batch, groups)``."""
    g = np.asarray(grads, dtype=np.float64)
    out = np.empty((g.shape[0], len(groups)), dtype=np.float64)
    for j, grp in enumerate(groups):
        block = g[:, grp.start:grp.stop]
        out[:, j] = np.einsum("ij,ij->i", block, block)
    return out


def sample_norms(grads: np.ndarray, groups: Sequence[ParamGroup]) -> np.ndarray:
    return np.sqrt(np.maximum(sample_norms_sq(grads, groups), 0.0))


def factors_from_norms(norms: np.ndarray, groups: Sequence[ParamGroup]) -> np.ndarray:
    """Per-sample, per-group clipping factors ``min(1, clip/norm)``.

    Each column uses exactly one bound: the bound of that parameter group.
    """
    n = np.asarray(norms, dtype=np.float64)
    clips = np.asarray([g.clip for g in groups], dtype=np.float64)
    if n.ndim == 1:
        n = n[:, None]
    if n.shape[1] != clips.size:
        raise ValueError("norm columns do not match groups")
    safe = np.maximum(n, 1e-300)
    return np.where(n <= clips[None, :], 1.0, clips[None, :] / safe)


def group_factors(grads: np.ndarray, groups: Sequence[ParamGroup]) -> np.ndarray:
    """Factors computed directly from a per-sample gradient matrix."""
    return factors_from_norms(sample_norms(grads, groups), groups)


def clipped_sum(grads: np.ndarray, factors: np.ndarray,
                groups: Sequence[ParamGroup]) -> np.ndarray:
    """Sum clipped per-sample gradients over the batch (full vector)."""
    g = np.asarray(grads, dtype=np.float64)
    f = np.asarray(factors, dtype=np.float64)
    if f.ndim == 1:
        f = f[:, None]
    out = np.zeros(g.shape[1], dtype=np.float64)
    for j, grp in enumerate(groups):
        out[grp.start:grp.stop] = np.einsum("ij,i->j", g[:, grp.start:grp.stop], f[:, j])
    return out


def clipped_sum_local(grads: np.ndarray, factors: np.ndarray,
                      groups: Sequence[ParamGroup], start: int, stop: int) -> np.ndarray:
    """Clipped sum restricted to a shard ``[start, stop)`` of the flat vector."""
    g = np.asarray(grads, dtype=np.float64)
    f = np.asarray(factors, dtype=np.float64)
    if f.ndim == 1:
        f = f[:, None]
    out = np.zeros(int(stop) - int(start), dtype=np.float64)
    for j, _grp, lo, hi in overlaps(groups, start, stop):
        out[lo:hi] = np.einsum("ij,i->j", g[:, start + lo:start + hi], f[:, j])
    return out


def group_means(grads: np.ndarray, factors: np.ndarray,
                groups: Sequence[ParamGroup], count: int) -> np.ndarray:
    """Mean clipped gradient per group, concatenated into the flat layout."""
    if count <= 0:
        return np.zeros(grads.shape[1], dtype=np.float64)
    return clipped_sum(grads, factors, groups) / float(count)


def group_norm_of(vector: np.ndarray, groups: Sequence[ParamGroup]) -> np.ndarray:
    """L2 norm of each group inside an already flat vector."""
    v = np.asarray(vector, dtype=np.float64)
    out = np.empty(len(groups), dtype=np.float64)
    for j, grp in enumerate(groups):
        block = v[grp.start:grp.stop]
        out[j] = float(np.sqrt(np.dot(block, block)))
    return out


def noise_scales(groups: Sequence[ParamGroup], count: int) -> np.ndarray:
    """Std of the noise added to each group of the released *mean*.

    The released quantity is the mean of ``count`` clipped gradients, so its
    sensitivity in a group is ``clip / count``.  A Gaussian mechanism with
    multiplier ``sigma`` therefore uses std ``sigma * clip / count``.  This is
    the convention the accountant charges for.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    return np.asarray([g.sigma * g.clip / float(count) for g in groups], dtype=np.float64)


def group_noise(seed: int, key: int, groups: Sequence[ParamGroup]) -> np.ndarray:
    """One standard-normal draw per group, concatenated into the flat layout.

    Every group gets a single keyed vector; shards receive slices of that
    vector.  A group is never noised twice.
    """
    from .noise import noise_vector

    total = groups[-1].stop if groups else 0
    out = np.zeros(total, dtype=np.float64)
    for j, grp in enumerate(groups):
        out[grp.start:grp.stop] = noise_vector(
            int(seed), int(key) * GROUP_KEY_STRIDE + j, grp.size
        )
    return out


def scaled_group_noise(seed: int, key: int, groups: Sequence[ParamGroup],
                       count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(raw_noise, scaled_noise)`` for the released group means."""
    raw = group_noise(seed, key, groups)
    scales = noise_scales(groups, count)
    scaled = raw.copy()
    for j, grp in enumerate(groups):
        scaled[grp.start:grp.stop] *= scales[j]
    return raw, scaled


def from_config(size: int, classes: int, dim: int, clip: float,
                clip_w: Optional[float], clip_b: Optional[float],
                sigma: float, sigma_w: Optional[float],
                sigma_b: Optional[float]) -> Optional[Tuple[ParamGroup, ...]]:
    """Build groups from engine configuration.

    ``None`` for both group clips means "legacy global clipping" and returns
    ``None``.  Supplying either bound switches to per-group semantics; a
    missing bound falls back to the global one.
    """
    if clip_w is None and clip_b is None:
        return None
    groups = weight_bias_groups(
        classes, dim,
        float(clip if clip_w is None else clip_w),
        float(clip if clip_b is None else clip_b),
        float(sigma if sigma_w is None else sigma_w),
        float(sigma if sigma_b is None else sigma_b),
    )
    validate_groups(groups, size)
    return groups
