"""Reproducible same-semantics baseline measurements (JSON on stdout)."""
import argparse
import json
import os
import statistics
import sys
import tempfile
import time
import tracemalloc
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dptrain import grads as grads_mod  # noqa: E402
from dptrain.account import epsilon_fixed  # noqa: E402
from dptrain.data import synthetic  # noqa: E402
from dptrain.engine import Engine, EngineConfig  # noqa: E402
from dptrain.state import load, save  # noqa: E402

warnings.filterwarnings("ignore")

DATA = dict(n=2048, dim=32, classes=256, seed=12)


def timed(fn, repeat=5):
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    data = synthetic(**DATA)
    params = grads_mod.init_params(DATA["classes"], DATA["dim"], seed=5)
    x = data.x[: args.batch]
    y = data.y[: args.batch]

    tracemalloc.start()
    grads_mod.per_sample_grads(params, x, y)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    out = {
        "env": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": sys.platform,
        },
        "load": {"batch": args.batch, **DATA},
        "grad_loop_ms": 1000.0 * timed(lambda: grads_mod.per_sample_grads(params, x, y), args.repeat),
        "grad_peak_mb": peak / 1e6,
        "rdp_1000_steps_ms": 1000.0 * timed(lambda: epsilon_fixed(0.125, 1.1, 1000, 1e-5), args.repeat),
    }

    engine = Engine(data, params.flat(), EngineConfig(
        batch=args.batch, sigma=0.1, clip=1.0, lr=0.5, seed=7, steps=3
    ))
    plans = [engine.next_plan() for _ in range(3)]

    def three_steps():
        e = Engine(data, params.flat(), EngineConfig(
            batch=args.batch, sigma=0.1, clip=1.0, lr=0.5, seed=7, steps=3
        ))
        for p in plans:
            e.run_step(p)

    tracemalloc.start()
    three_steps()
    _, step_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out["step3_ms"] = 1000.0 * timed(three_steps, args.repeat)
    out["step_peak_mb"] = step_peak / 1e6

    # Per-group (weights/bias) path: same load, separate bounds and budgets.
    def three_grouped_steps():
        e = Engine(data, params.flat(), EngineConfig(
            batch=args.batch, sigma=0.1, clip=1.0, clip_w=1.0, clip_b=0.1,
            lr=0.5, seed=7, steps=3,
        ))
        for p in plans:
            e.run_step(p)

    tracemalloc.start()
    three_grouped_steps()
    _, group_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    grouped_ms = 1000.0 * timed(three_grouped_steps, args.repeat)
    out["group_step3_ms"] = grouped_ms
    out["group_step_peak_mb"] = group_peak / 1e6
    out["group_step3_ratio"] = grouped_ms / out["step3_ms"]
    out["group_step_peak_ratio"] = group_peak / step_peak

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ckpt.npz")
        out["ckpt_save_ms"] = 1000.0 * timed(
            lambda: save(path, params.flat(), 100, 2.5), args.repeat
        )
        out["ckpt_load_ms"] = 1000.0 * timed(lambda: load(path), args.repeat)

    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
