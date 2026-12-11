"""Independent reference computations.

These oracles are intentionally *slow and direct* and are used by tests and by
acceptance probes to check the engine stages.  They only cover semantics that
already exist in the baseline; they are not an implementation of any planned
feature.
"""
import math
from decimal import Decimal, getcontext
from typing import Sequence

import numpy as np

from . import grads as grads_mod
from . import norms as norms_mod
from .data import Dataset
from .types import StepPlan


def dense_clipped_mean(plan: StepPlan, params: np.ndarray, data: Dataset, clip: float,
                       classes: int, dim: int) -> np.ndarray:
    """Mean of per-sample clipped gradients, computed in one dense pass."""
    p = grads_mod.unflatten(params, classes, dim)
    x = data.x[np.asarray([s.record for s in plan.samples], dtype=np.int64)]
    y = data.y[np.asarray([s.record for s in plan.samples], dtype=np.int64)]
    g, _ = grads_mod.per_sample_grads(p, x, y)
    sq = np.einsum("ij,ij->i", g, g)
    n = np.sqrt(sq)
    f = np.where(n <= clip, 1.0, clip / np.maximum(n, 1e-300))
    return np.sum(g * f[:, None], axis=0) / float(g.shape[0])


def dense_sample_norms(plan: StepPlan, params: np.ndarray, data: Dataset,
                       classes: int, dim: int) -> np.ndarray:
    p = grads_mod.unflatten(params, classes, dim)
    x = data.x[np.asarray([s.record for s in plan.samples], dtype=np.int64)]
    y = data.y[np.asarray([s.record for s in plan.samples], dtype=np.int64)]
    g, _ = grads_mod.per_sample_grads(p, x, y)
    return np.sqrt(np.einsum("ij,ij->i", g, g))


def sample_gradient(record: int, params: np.ndarray, data: Dataset, classes: int, dim: int) -> np.ndarray:
    p = grads_mod.unflatten(params, classes, dim)
    return grads_mod.loss_and_grad_single(p, data.x[record], int(data.y[record]))[1]


def finite_difference(record: int, params: np.ndarray, data: Dataset,
                      classes: int, dim: int, eps: float = 1e-6) -> np.ndarray:
    p = grads_mod.unflatten(params, classes, dim)
    base = np.asarray(params, dtype=np.float64)
    out = np.empty(base.size, dtype=np.float64)
    x = data.x[record]
    y = int(data.y[record])
    for j in range(base.size):
        plus = base.copy()
        minus = base.copy()
        plus[j] += eps
        minus[j] -= eps
        lp = grads_mod.loss_and_grad_single(grads_mod.unflatten(plus, classes, dim), x, y)[0]
        lm = grads_mod.loss_and_grad_single(grads_mod.unflatten(minus, classes, dim), x, y)[0]
        out[j] = (lp - lm) / (2.0 * eps)
    return out


# ----------------------------------------------------------------------
# high-precision RDP oracle (Decimal, independent from account.py)
# ----------------------------------------------------------------------
def rdp_decimal(q: float, sigma: float, alpha: int, digits: int = 60) -> float:
    getcontext().prec = digits
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return float(Decimal(alpha) / (Decimal(2) * Decimal(str(sigma)) ** 2))
    qd = Decimal(repr(float(q)))
    sd = Decimal(repr(float(sigma)))
    one = Decimal(1)
    logs = []
    for k in range(alpha + 1):
        logc = Decimal(math.lgamma(alpha + 1) - math.lgamma(k + 1) - math.lgamma(alpha - k + 1))
        term = (
            logc
            + Decimal(k) * qd.ln()
            + Decimal(alpha - k) * (one - qd).ln()
            + (Decimal(k) * Decimal(k) - Decimal(k)) / (Decimal(2) * sd * sd)
        )
        logs.append(term)
    m = max(logs)
    total = sum((t - m).exp() for t in logs)
    log_a = m + total.ln()
    return float(log_a / Decimal(alpha - 1))


def epsilon_decimal(q: float, sigma: float, steps: int, delta: float,
                    orders: Sequence[int] = tuple(range(2, 65))) -> float:
    if steps == 0:
        return 0.0
    best = None
    for a in orders:
        val = steps * rdp_decimal(q, sigma, int(a)) + math.log(1.0 / delta) / (a - 1.0)
        best = val if best is None else min(best, val)
    return float(best)


def noise_std_for_release(sigma: float, clip: float, batch: int) -> float:
    return float(sigma) * float(clip) / float(batch)


# ----------------------------------------------------------------------
# independent per-group oracles
# ----------------------------------------------------------------------
def dense_group_norms(plan: StepPlan, params: np.ndarray, data: Dataset,
                      classes: int, dim: int) -> np.ndarray:
    """Per-sample L2 norm of the weight block and of the bias block.

    Computed in one dense pass from the full gradient matrix, independently of
    the engine's sharded norm reduction.  Returns shape ``(batch, 2)`` with
    column 0 = weights and column 1 = bias.
    """
    p = grads_mod.unflatten(params, classes, dim)
    idx = np.asarray([s.record for s in plan.samples], dtype=np.int64)
    g, _ = grads_mod.per_sample_grads(p, data.x[idx], data.y[idx])
    nw = int(classes) * int(dim)
    w_sq = np.einsum("ij,ij->i", g[:, :nw], g[:, :nw])
    b_sq = np.einsum("ij,ij->i", g[:, nw:], g[:, nw:])
    return np.stack([np.sqrt(np.maximum(w_sq, 0.0)), np.sqrt(np.maximum(b_sq, 0.0))], axis=1)


def dense_group_clip_factors(plan: StepPlan, params: np.ndarray, data: Dataset,
                             classes: int, dim: int, clip_w: float,
                             clip_b: float) -> np.ndarray:
    """Independent per-group clip factors ``min(1, clip_g / norm_g)``.

    Written with an explicit Python loop and no shared helper, so it does not
    reuse the engine's vectorised factor code.
    """
    norms = dense_group_norms(plan, params, data, classes, dim)
    clips = (float(clip_w), float(clip_b))
    out = np.empty_like(norms)
    for i in range(norms.shape[0]):
        for j in range(2):
            n = float(norms[i, j])
            out[i, j] = 1.0 if n <= clips[j] else clips[j] / n
    return out


def dense_group_clipped_mean(plan: StepPlan, params: np.ndarray, data: Dataset,
                             classes: int, dim: int, clip_w: float,
                             clip_b: float) -> np.ndarray:
    """Dense mean of per-group clipped gradients (full flat vector)."""
    p = grads_mod.unflatten(params, classes, dim)
    idx = np.asarray([s.record for s in plan.samples], dtype=np.int64)
    g, _ = grads_mod.per_sample_grads(p, data.x[idx], data.y[idx])
    factors = dense_group_clip_factors(plan, params, data, classes, dim, clip_w, clip_b)
    nw = int(classes) * int(dim)
    out = np.zeros(g.shape[1], dtype=np.float64)
    for i in range(g.shape[0]):
        out[:nw] += g[i, :nw] * factors[i, 0]
        out[nw:] += g[i, nw:] * factors[i, 1]
    return out / float(g.shape[0])


def group_epsilon_decimal(releases: Sequence[dict], delta: float,
                          orders: Sequence[int] = tuple(range(2, 65)),
                          convention: str = "rdp") -> float:
    """High-precision total epsilon for per-group releases.

    ``releases`` is a sequence of ``{"q", "sigma", "steps"}`` records, one per
    charged group.  ``convention="rdp"`` sums the Decimal RDP curves of every
    release before the ``(epsilon, delta)`` conversion (matching the engine's
    actual joint release); ``"epsilon_sum"`` adds the per-group epsilons.
    """
    getcontext().prec = 70
    log_delta = math.log(1.0 / delta)
    if convention == "epsilon_sum":
        names = list(dict.fromkeys(r.get("name", i) for i, r in enumerate(releases)))
        total = 0.0
        for name in names:
            per = [r for i, r in enumerate(releases) if r.get("name", i) == name]
            best = None
            for a in orders:
                acc = 0.0
                for r in per:
                    acc += float(r["steps"]) * rdp_decimal(r["q"], r["sigma"], int(a))
                val = acc + log_delta / (a - 1.0)
                best = val if best is None else min(best, val)
            total += float(best)
        return total
    best = None
    for a in orders:
        acc = Decimal(0)
        for r in releases:
            # Decimal curve, then scale by the integer step count.
            acc += Decimal(repr(float(r["steps"]))) * Decimal(
                repr(rdp_decimal(r["q"], r["sigma"], int(a)))
            )
        val = float(acc) + log_delta / (a - 1.0)
        best = val if best is None else min(best, val)
    return float(best)


def moment_update(update: np.ndarray, momentum: np.ndarray, params: np.ndarray,
                  lr: float, beta: float):
    m = beta * momentum + update if beta else update.copy()
    return params - lr * m, m
