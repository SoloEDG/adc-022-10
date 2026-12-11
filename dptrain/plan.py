"""Sampling plans and sample identity.

A logical step is the unit of privacy accounting.  Every sample that takes part
in the step carries an explicit identity, so a contribution can be traced back
to the record and the step even after physical micro-batching or a process
retry.  The baseline sampler draws *fixed-size shuffled batches*; the per-step
inclusion probability is only approximately q=batch/n and the last batch of an
epoch is short.
"""
from dataclasses import dataclass
from typing import List

import numpy as np

from .types import SampleRef, StepPlan


class FixedBatchSampler:
    """Shuffle-and-split sampler (baseline)."""

    def __init__(self, n, batch_size, seed, drop_last=False):
        if batch_size < 1 or batch_size > n:
            raise ValueError("batch_size must be in [1, n]")
        self.n = int(n)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._rng = np.random.default_rng(self.seed)
        self._perm = None
        self._epoch = -1
        self._pos = 0
        self._local = 0

    # -- state -----------------------------------------------------------
    def state(self) -> dict:
        return {
            "n": self.n,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "epoch": self._epoch,
            "pos": self._pos,
            "local": self._local,
            "rng": self._rng.bit_generator.state,
            "perm": None if self._perm is None else self._perm.tolist(),
        }

    def load_state(self, state) -> None:
        self.n = int(state["n"])
        self.batch_size = int(state["batch_size"])
        self.seed = int(state["seed"])
        self._epoch = int(state["epoch"])
        self._pos = int(state["pos"])
        self._local = int(state["local"])
        self._rng = np.random.default_rng()
        self._rng.bit_generator.state = state["rng"]
        self._perm = None if state["perm"] is None else np.asarray(state["perm"], dtype=np.int64)

    def _new_epoch(self) -> None:
        self._epoch += 1
        self._perm = self._rng.permutation(self.n).astype(np.int64)
        self._pos = 0
        self._local = 0

    def plan(self, step: int) -> StepPlan:
        if self._perm is None:
            self._new_epoch()
        if self._pos >= self.n:
            self._new_epoch()
        take = min(self.batch_size, self.n - self._pos)
        if take == 0:
            self._new_epoch()
            take = min(self.batch_size, self.n)
        ids = self._perm[self._pos : self._pos + take]
        samples = tuple(
            SampleRef(step=step, epoch=self._epoch, local_step=self._local, record=int(r), slot=i)
            for i, r in enumerate(ids)
        )
        plan = StepPlan(
            step=step,
            epoch=self._epoch,
            local_step=self._local,
            q=float(take) / float(self.n),
            samples=samples,
        )
        self._pos += take
        self._local += 1
        return plan


@dataclass
class PlanHistory:
    """Small helper used by tests and audits to replay a sampler."""

    plans: List[StepPlan]

    def records_per_step(self):
        return [p.records() for p in self.plans]

    def all_records(self):
        out = []
        for p in self.plans:
            out.extend(p.records())
        return out
