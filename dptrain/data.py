"""Synthetic dataset with reproducible teacher labels.

No real personal data is used.  Records are immutable once generated; the
dataset file carries the generator parameters so a run can be audited.
"""
import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Dataset:
    x: np.ndarray  # (n, dim) float64
    y: np.ndarray  # (n,) int64
    classes: int
    dim: int
    meta: dict

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def batch(self, records):
        idx = np.asarray(records, dtype=np.int64)
        return self.x[idx], self.y[idx]

    def save(self, path) -> None:
        np.savez(
            path,
            x=self.x,
            y=self.y,
            classes=np.int64(self.classes),
            dim=np.int64(self.dim),
            meta=np.asarray(json.dumps(self.meta, sort_keys=True)),
        )

    @classmethod
    def load(cls, path) -> "Dataset":
        with np.load(path, allow_pickle=False) as z:
            return cls(
                x=np.asarray(z["x"], dtype=np.float64),
                y=np.asarray(z["y"], dtype=np.int64),
                classes=int(z["classes"]),
                dim=int(z["dim"]),
                meta=json.loads(str(z["meta"])),
            )


def synthetic(n=1024, dim=8, classes=16, seed=3, noise=0.35, scale=1.0):
    """Gaussian features with labels from a fixed random teacher."""
    rng = np.random.default_rng(seed)
    teacher = rng.normal(size=(classes, dim))
    x = rng.normal(size=(n, dim)) * scale
    # Apple Accelerate may set spurious FP status flags for matmul; the
    # surrounding errstate keeps warnings from masking real numeric errors.
    with np.errstate(all="ignore"):
        logits = x @ teacher.T
        logits = logits + rng.normal(scale=noise, size=logits.shape)
    y = np.argmax(logits, axis=1).astype(np.int64)
    meta = {
        "kind": "synthetic-teacher",
        "n": n,
        "dim": dim,
        "classes": classes,
        "seed": seed,
        "noise": noise,
        "scale": scale,
    }
    return Dataset(x=x, y=y, classes=classes, dim=dim, meta=meta)
