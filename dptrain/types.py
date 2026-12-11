"""Immutable message types shared by the training stages."""
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class SampleRef:
    """Identity of one sample contribution inside one logical step."""

    step: int
    epoch: int
    local_step: int
    record: int
    slot: int

    @property
    def key(self) -> str:
        return "%d:%d" % (self.step, self.record)


@dataclass(frozen=True)
class StepPlan:
    """The samples included in one logical (privacy) step."""

    step: int
    epoch: int
    local_step: int
    q: float
    samples: Tuple[SampleRef, ...]

    def __len__(self) -> int:
        return len(self.samples)

    def records(self) -> Tuple[int, ...]:
        return tuple(s.record for s in self.samples)

    def shard(self, workers: int, worker: int) -> Tuple[SampleRef, ...]:
        """Deterministic data partition; order is preserved for each worker."""
        if workers < 1:
            raise ValueError("workers must be positive")
        return tuple(s for i, s in enumerate(self.samples) if i % workers == worker)


@dataclass
class Contribution:
    """One worker's partial result for one logical step."""

    step: int
    worker: int
    version: int
    start: int
    stop: int
    values: np.ndarray
    sample_count: int
    norm_sq: Optional[np.ndarray] = None

    def copy(self) -> "Contribution":
        return Contribution(
            step=self.step,
            worker=self.worker,
            version=self.version,
            start=self.start,
            stop=self.stop,
            values=self.values.copy(),
            sample_count=self.sample_count,
            norm_sq=None if self.norm_sq is None else self.norm_sq.copy(),
        )


@dataclass
class StepResult:
    step: int
    batch: int
    loss: float
    grad: np.ndarray
    update: np.ndarray
    noise: np.ndarray
    clip_factors: np.ndarray
    epsilon: float
    params_norm: float
    committed: bool = True


@dataclass
class LedgerEntry:
    step: int
    q: float
    sigma: float
    noise_std: float
    clip: float
    batch: int
    committed_at: str = ""

    def as_dict(self) -> dict:
        return {
            "step": self.step,
            "q": self.q,
            "sigma": self.sigma,
            "noise_std": self.noise_std,
            "clip": self.clip,
            "batch": self.batch,
            "committed_at": self.committed_at,
        }
