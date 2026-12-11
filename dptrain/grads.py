"""Model parameters and per-sample gradients.

The baseline model is multinomial logistic regression.  A *per-sample* gradient
is a flat float64 vector in a fixed layout (weight matrix followed by bias) so
the same vector can be sharded, clipped and merged by later stages.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Params:
    w: np.ndarray  # (classes, dim)
    b: np.ndarray  # (classes,)

    def flat(self) -> np.ndarray:
        return np.concatenate([self.w.ravel(), self.b.ravel()])

    @property
    def size(self) -> int:
        return int(self.w.size + self.b.size)

    def copy(self) -> "Params":
        return Params(self.w.copy(), self.b.copy())


def unflatten(vec, classes, dim) -> Params:
    vec = np.asarray(vec, dtype=np.float64)
    nw = classes * dim
    return Params(vec[:nw].reshape(classes, dim).copy(), vec[nw:].copy())


def init_params(classes, dim, seed=0, scale=0.05) -> Params:
    rng = np.random.default_rng(seed)
    return Params(
        w=rng.normal(scale=scale, size=(classes, dim)).astype(np.float64),
        b=np.zeros(classes, dtype=np.float64),
    )


def logits(params: Params, x: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return x @ params.w.T + params.b


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z, axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def cross_entropy(prob: np.ndarray, y: int) -> float:
    p = float(prob[y])
    return float(-np.log(max(p, 1e-300)))


def loss_and_grad_single(params: Params, x: np.ndarray, y: int):
    """Loss and gradient of one record; closed form, float64."""
    with np.errstate(all="ignore"):
        z = params.w @ x + params.b
    p = softmax(z)
    loss = cross_entropy(p, y)
    d = p.copy()
    d[y] -= 1.0
    gw = np.outer(d, x)
    gb = d
    grad = np.concatenate([gw.ravel(), gb.ravel()])
    return loss, grad


def per_sample_grads(params: Params, x: np.ndarray, y: np.ndarray):
    """Per-sample gradient matrix, shape (batch, num_params)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    out = np.empty((x.shape[0], params.size), dtype=np.float64)
    losses = np.empty(x.shape[0], dtype=np.float64)
    for i in range(x.shape[0]):
        loss, grad = loss_and_grad_single(params, x[i], int(y[i]))
        out[i] = grad
        losses[i] = loss
    return out, losses


def batch_loss(params: Params, x: np.ndarray, y: np.ndarray) -> float:
    z = logits(params, x)
    p = softmax(z)
    rows = np.arange(x.shape[0])
    return float(-np.mean(np.log(np.maximum(p[rows, y], 1e-300))))


def net_norm_sq(grad: np.ndarray) -> float:
    """Squared L2 norm of one flat per-sample gradient."""
    g = np.asarray(grad, dtype=np.float64)
    return float(np.dot(g, g))


def finite_difference(params: Params, x, y, eps=1e-6) -> np.ndarray:
    """Central differences, used only by the independent reference."""
    base = params.flat()
    out = np.empty(base.size, dtype=np.float64)
    for j in range(base.size):
        plus = base.copy()
        minus = base.copy()
        plus[j] += eps
        minus[j] -= eps
        lp = loss_and_grad_single(unflatten(plus, params.w.shape[0], params.w.shape[1]), x, y)[0]
        lm = loss_and_grad_single(unflatten(minus, params.w.shape[0], params.w.shape[1]), x, y)[0]
        out[j] = (lp - lm) / (2.0 * eps)
    return out
