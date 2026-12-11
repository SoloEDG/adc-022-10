"""Optimizer state and commit.

A logical step becomes visible only when the optimizer commits it.  The
baseline mutates the live parameter vector immediately; a later failure in the
same step therefore leaves a partially-advanced model behind.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class SGDState:
    params: np.ndarray
    momentum: np.ndarray
    step: int
    version: int
    lr: float
    beta: float


class SGD:
    def __init__(self, params: np.ndarray, lr=0.5, beta=0.0, step=0):
        self.params = np.asarray(params, dtype=np.float64).copy()
        self.momentum = np.zeros_like(self.params)
        self.lr = float(lr)
        self.beta = float(beta)
        self.step = int(step)
        self.version = 0

    def apply(self, update: np.ndarray) -> np.ndarray:
        """Baseline: mutate live state immediately."""
        u = np.asarray(update, dtype=np.float64)
        if self.beta:
            self.momentum = self.beta * self.momentum + u
        else:
            self.momentum = u.copy()
        self.params = self.params - self.lr * self.momentum
        self.step += 1
        self.version += 1
        return self.params.copy()

    def snapshot(self) -> SGDState:
        return SGDState(
            params=self.params.copy(),
            momentum=self.momentum.copy(),
            step=self.step,
            version=self.version,
            lr=self.lr,
            beta=self.beta,
        )

    def restore(self, state: SGDState) -> None:
        self.params = state.params.copy()
        self.momentum = state.momentum.copy()
        self.step = state.step
        self.version = state.version
        self.lr = state.lr
        self.beta = state.beta
