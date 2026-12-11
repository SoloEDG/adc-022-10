"""Checkpoint persistence.

Version 1 stores the parameter vector, the optimizer step and the epsilon that
the old accountant reported.  It does not store sampler state, optimizer
momentum or a per-step ledger.
"""
import json
import os
import tempfile
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1


def save(path, params, step, spent_epsilon, extra=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": FORMAT_VERSION,
        "step": int(step),
        "spent_epsilon": float(spent_epsilon),
        "extra": extra or {},
    }
    fd, tmp_name = tempfile.mkstemp(prefix=".dptrain-", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    try:
        np.savez(
            tmp_name,
            params=np.asarray(params, dtype=np.float64),
            meta=np.asarray(json.dumps(meta, sort_keys=True)),
        )
        os.replace(tmp_name, str(path))
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def load(path) -> dict:
    with np.load(str(path), allow_pickle=False) as z:
        params = np.asarray(z["params"], dtype=np.float64)
        meta = json.loads(str(z["meta"]))
    version = int(meta.get("version", 0))
    if version != FORMAT_VERSION:
        raise ValueError("unsupported checkpoint version: %r" % (version,))
    return {
        "version": version,
        "params": params,
        "step": int(meta["step"]),
        "spent_epsilon": float(meta.get("spent_epsilon", 0.0)),
        "extra": meta.get("extra", {}),
    }
