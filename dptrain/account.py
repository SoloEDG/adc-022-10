"""RDP privacy accounting for the sampled Gaussian mechanism.

The accountant is deliberately small: it exposes the per-order RDP of one
Poisson-sampled Gaussian release and the standard conversion to (epsilon,
delta).  Composition is expressed as a number of releases.
"""
import math
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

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


# ----------------------------------------------------------------------
# per-group accounting
# ----------------------------------------------------------------------
# Release conventions for combining the independent per-group mechanisms that
# make up one published step.  ``rdp`` composes the raw RDP curves (the
# tightest valid option for mechanisms on the same records); ``epsilon_sum``
# is the classic basic-composition upper bound.  ``rdp`` is the default because
# it matches the actual release: one step is one vector, and the accountant
# charges the composed guarantee rather than the sum of separate guarantees.
RELEASE_RDP = "rdp"
RELEASE_EPSILON_SUM = "epsilon_sum"
RELEASE_CONVENTIONS = (RELEASE_RDP, RELEASE_EPSILON_SUM)


@dataclass(frozen=True)
class GroupRelease:
    """One charged release of one parameter group."""

    name: str
    q: float
    sigma: float
    clip: float
    steps: int = 1

    def rdp(self, orders: Sequence[int] = DEFAULT_ORDERS) -> np.ndarray:
        return rdp_vector(self.q, self.sigma, orders) * float(self.steps)

    def epsilon(self, delta: float, orders: Sequence[int] = DEFAULT_ORDERS) -> float:
        return epsilon_from_rdp(self.rdp(orders), delta, orders)


class GroupAccountant:
    """Privacy ledger for independent per-group mechanisms.

    Every parameter group carries its own sampling rate, noise multiplier and
    clipping bound.  The total guarantee is computed from the *observed* per-
    step releases for every group, so a group that is charged ``n`` times
    contributes ``n`` steps of its own RDP curve and nothing is silently
    dropped or double counted.

    The combination convention must mirror how the groups are actually
    published.  With :data:`RELEASE_RDP` the per-order RDP curves are summed
    before the (epsilon, delta) conversion; with :data:`RELEASE_EPSILON_SUM`
    the per-group epsilons are added.
    """

    def __init__(self, delta=1e-5, q_default=0.1, convention: str = RELEASE_RDP,
                 orders: Sequence[int] = DEFAULT_ORDERS):
        if convention not in RELEASE_CONVENTIONS:
            raise ValueError("unknown release convention: %r" % (convention,))
        self.delta = float(delta)
        self.q_default = float(q_default)
        self.convention = convention
        self.orders = tuple(int(a) for a in orders)
        self.releases: List[GroupRelease] = []
        self.attempted = 0

    def charge_group(self, name: str, q: float, sigma: float, clip: float,
                     steps: int = 1) -> None:
        if steps < 0:
            raise ValueError("steps must be non-negative")
        self.releases.append(GroupRelease(str(name), float(q), float(sigma),
                                          float(clip), int(steps)))
        self.attempted += int(steps)

    def charge_step(self, groups: Iterable, q: float) -> None:
        """Charge one published step for every group in ``groups``.

        ``groups`` only needs ``.name``, ``.sigma`` and ``.clip`` attributes;
        :class:`dptrain.groups.ParamGroup` qualifies.
        """
        for grp in groups:
            self.charge_group(grp.name, q, grp.sigma, grp.clip, 1)

    def charges_for(self, name: str) -> Tuple[GroupRelease, ...]:
        return tuple(r for r in self.releases if r.name == name)

    def group_epsilon(self, name: str,
                      orders: Optional[Sequence[int]] = None) -> float:
        orders = self.orders if orders is None else orders
        total = np.zeros(len(orders), dtype=np.float64)
        for release in self.charges_for(name):
            total += release.rdp(orders)
        return epsilon_from_rdp(total, self.delta, orders)

    def epsilon(self, orders: Optional[Sequence[int]] = None) -> float:
        orders = self.orders if orders is None else orders
        if not self.releases:
            return 0.0
        if self.convention == RELEASE_EPSILON_SUM:
            names = list(dict.fromkeys(r.name for r in self.releases))
            return float(sum(self.group_epsilon(n, orders) for n in names))
        total = np.zeros(len(orders), dtype=np.float64)
        for release in self.releases:
            total += release.rdp(orders)
        return epsilon_from_rdp(total, self.delta, orders)

    def report(self) -> dict:
        names = list(dict.fromkeys(r.name for r in self.releases))
        per_group = {}
        for name in names:
            charges = self.charges_for(name)
            per_group[name] = {
                "releases": len(charges),
                "steps": int(sum(r.steps for r in charges)),
                "sigma": charges[-1].sigma if charges else None,
                "clip": charges[-1].clip if charges else None,
                "epsilon": self.group_epsilon(name),
            }
        return {
            "convention": self.convention,
            "delta": self.delta,
            "epsilon": self.epsilon(),
            "groups": per_group,
            "orders": list(self.orders),
        }

    def snapshot(self) -> dict:
        return {
            "delta": self.delta,
            "q_default": self.q_default,
            "convention": self.convention,
            "releases": [
                {"name": r.name, "q": r.q, "sigma": r.sigma,
                 "clip": r.clip, "steps": r.steps}
                for r in self.releases
            ],
            "spent_epsilon": self.epsilon(),
        }

    def restore(self, state: dict) -> None:
        self.delta = float(state.get("delta", self.delta))
        self.q_default = float(state.get("q_default", self.q_default))
        self.convention = str(state.get("convention", self.convention))
        self.releases = [
            GroupRelease(r["name"], r["q"], r["sigma"], r["clip"], int(r.get("steps", 1)))
            for r in state.get("releases", [])
        ]
        self.attempted = int(sum(r.steps for r in self.releases))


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
