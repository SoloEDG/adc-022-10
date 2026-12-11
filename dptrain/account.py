"""RDP privacy accounting for the sampled Gaussian mechanism.

The accountant is deliberately small: it exposes the per-order RDP of one
Poisson-sampled Gaussian release and the standard conversion to (epsilon,
delta).  Composition is expressed as a number of releases.
"""
import math
from typing import Iterable, Optional, Sequence

import numpy as np

DEFAULT_ORDERS = tuple(range(2, 65))


def log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0)


def logsumexp(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return -math.inf
    m = max(vals)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(v - m) for v in vals))


def rdp_single(q: float, sigma: float, alpha: int) -> float:
    """RDP at integer order alpha for one Poisson-sampled Gaussian release."""
    if sigma <= 0:
        return math.inf
    if alpha <= 1:
        raise ValueError("alpha must be >= 2")
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return float(alpha) / (2.0 * sigma * sigma)
    terms = []
    for k in range(alpha + 1):
        terms.append(
            log_comb(alpha, k)
            + k * math.log(q)
            + (alpha - k) * math.log1p(-q)
            + (k * k - k) / (2.0 * sigma * sigma)
        )
    return logsumexp(terms) / (alpha - 1.0)


def rdp_vector(q: float, sigma: float, orders: Sequence[int] = DEFAULT_ORDERS) -> np.ndarray:
    return np.asarray([rdp_single(q, sigma, int(a)) for a in orders], dtype=np.float64)


def epsilon_from_rdp(rdp: np.ndarray, delta: float, orders: Sequence[int] = DEFAULT_ORDERS) -> float:
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0,1)")
    alphas = np.asarray(orders, dtype=np.float64)
    vals = rdp + math.log(1.0 / delta) / (alphas - 1.0)
    return float(np.min(vals))


def epsilon_fixed(q: float, sigma: float, steps: int, delta: float,
                  orders: Sequence[int] = DEFAULT_ORDERS) -> float:
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if steps == 0:
        return 0.0
    return epsilon_from_rdp(rdp_vector(q, sigma, orders) * float(steps), delta, orders)


class Accountant:
    """Baseline accountant: one default q, a count of attempted charges."""

    def __init__(self, delta=1e-5, sigma=0.1, q_default=0.1,
                 orders: Sequence[int] = DEFAULT_ORDERS):
        self.delta = float(delta)
        self.sigma = float(sigma)
        self.q_default = float(q_default)
        self.orders = tuple(int(a) for a in orders)
        self.attempted = 0
        self.last_q = float(q_default)

    def charge(self, q: float) -> None:
        self.attempted += 1
        self.last_q = float(q)

    def epsilon(self) -> float:
        return epsilon_fixed(self.q_default, self.sigma, self.attempted, self.delta, self.orders)

    def report(self) -> dict:
        return {
            "attempted_steps": self.attempted,
            "q_default": self.q_default,
            "sigma": self.sigma,
            "delta": self.delta,
            "epsilon": self.epsilon(),
            "orders": list(self.orders),
        }

    def snapshot(self) -> dict:
        return {
            "attempted": self.attempted,
            "q_default": self.q_default,
            "sigma": self.sigma,
            "delta": self.delta,
            "spent_epsilon": self.epsilon(),
        }

    def restore(self, state: dict) -> None:
        self.attempted = int(state.get("attempted", 0))
        self.q_default = float(state.get("q_default", self.q_default))
        self.sigma = float(state.get("sigma", self.sigma))
        self.delta = float(state.get("delta", self.delta))
