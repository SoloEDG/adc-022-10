"""Real multi-process coordinator/worker engine with leases and fencing.

Each worker owns a contiguous parameter shard plus its optimizer state.  A
logical step runs in two phases over pipes: local squared-norm collection and a
two-phase commit (prepare -> publish).  Every message carries a step version;
the coordinator rejects stale or duplicate replies and can kill/restart a
worker.  This is the baseline used by the rebuilt adc-022 task set.
"""
import json
import multiprocessing
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import clip as clip_mod
from . import grads as grads_mod
from . import norms as norms_mod
from . import noise as noise_mod
from .account import Accountant
from .data import Dataset
from .plan import FixedBatchSampler
from .state import FORMAT_VERSION, load as load_v1, save as save_v1
from .types import StepPlan


class ProcessError(RuntimeError):
    pass


@dataclass
class ProcConfig:
    batch: int = 64
    chunk_size: int = 0
    workers: int = 2
    sigma: float = 0.1
    clip: float = 1.0
    lr: float = 0.5
    beta: float = 0.0
    delta: float = 1e-5
    seed: int = 7
    timeout: float = 5.0


@dataclass
class StepOutcome:
    step: int
    version: int
    batch: int
    loss: float
    grad: np.ndarray
    update: np.ndarray
    noise: np.ndarray
    epsilon: float
    attempts: int
    restarts: int
    duplicate_replies: int


class WorkerClient:
    def __init__(self, ctx, worker_id, x, y, classes, dim, start, stop, seed):
        parent, child = ctx.Pipe(duplex=True)
        self.worker_id = int(worker_id)
        self.start = int(start)
        self.stop = int(stop)
        self.conn = parent
        self.proc = ctx.Process(
            target=_worker_loop,
            args=(child, x, y, classes, dim, start, stop, seed),
            daemon=True,
        )
        self.proc.start()
        child.close()
        self.alive = True

    def send(self, msg):
        self.conn.send(msg)

    def recv(self, timeout=None):
        timeout = 5.0 if timeout is None else timeout
        if not self.conn.poll(timeout):
            raise ProcessError("worker %d timeout" % self.worker_id)
        return self.conn.recv()

    def close(self):
        try:
            self.send({"cmd": "shutdown"})
        except Exception:  # noqa: BLE001
            pass
        try:
            self.conn.close()
        except Exception:  # noqa: BLE001
            pass
        self.proc.join(timeout=1.0)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=1.0)
        self.alive = False

    def kill(self):
        self.proc.kill()
        self.proc.join(timeout=1.0)
        self.alive = False


def _worker_loop(conn, x, y, classes, dim, start, stop, seed):
    params = None
    momentum = np.zeros(max(0, stop - start), dtype=np.float64)
    pending = None
    pending_momentum = None
    step = 0
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        cmd = msg.get("cmd")
        if cmd == "init":
            full = np.asarray(msg["params"], dtype=np.float64)
            params = full[start:stop].copy()
            mom = msg.get("momentum")
            momentum = (np.zeros_like(params) if mom is None
                        else np.asarray(mom, dtype=np.float64)[start:stop].copy())
            step = int(msg.get("step", 0))
            conn.send({"kind": "ready", "worker": msg.get("worker"), "version": msg.get("version", 0)})
        elif cmd == "norm":
            full = np.asarray(msg["params"], dtype=np.float64)
            records = np.asarray(msg["records"], dtype=np.int64)
            version = int(msg["version"])
            if records.size == 0:
                conn.send({"kind": "norm", "version": version, "worker": msg["worker"],
                           "norm_sq": np.zeros(0), "loss_sum": 0.0, "count": 0})
                continue
            p = grads_mod.unflatten(full, classes, dim)
            g, losses = grads_mod.per_sample_grads(p, x[records], y[records])
            local = g[:, start:stop]
            conn.send({
                "kind": "norm", "version": version, "worker": msg["worker"],
                "norm_sq": norms_mod.shard_norm_sq_partials(local),
                "loss_sum": float(np.sum(losses)), "count": int(records.size),
            })
        elif cmd == "prepare":
            full = np.asarray(msg["params"], dtype=np.float64)
            records = np.asarray(msg["records"], dtype=np.int64)
            factors = np.asarray(msg["factors"], dtype=np.float64)
            version = int(msg["version"])
            n = max(1, int(records.size))
            if records.size == 0:
                local_sum = np.zeros(stop - start, dtype=np.float64)
            else:
                p = grads_mod.unflatten(full, classes, dim)
                g, _ = grads_mod.per_sample_grads(p, x[records], y[records])
                local_sum = clip_mod.clipped_sum(g[:, start:stop], factors)
            noise = np.asarray(msg["noise"], dtype=np.float64)
            u = local_sum / float(n) + noise
            m = (msg["beta"] * momentum + u) if msg["beta"] else u.copy()
            pending = params - msg["lr"] * m
            pending_momentum = m
            conn.send({"kind": "prepared", "version": version, "worker": msg["worker"]})
        elif cmd == "publish":
            version = int(msg["version"])
            if pending is None:
                conn.send({"kind": "error", "version": version, "worker": msg["worker"],
                           "error": "nothing prepared"})
                continue
            params = pending
            momentum = pending_momentum
            step += 1
            conn.send({
                "kind": "published", "version": version, "worker": msg["worker"],
                "values": params.copy(), "momentum": momentum.copy(), "step": step,
            })
            pending = None
            pending_momentum = None
        elif cmd == "abort":
            pending = None
            pending_momentum = None
            conn.send({"kind": "aborted", "worker": msg.get("worker"), "version": msg.get("version", 0)})
        elif cmd == "state":
            conn.send({
                "kind": "state", "worker": msg.get("worker", 0), "start": start, "stop": stop,
                "params": None if params is None else params.copy(),
                "momentum": momentum.copy(), "step": step,
            })
        elif cmd == "load":
            params = np.asarray(msg["params"], dtype=np.float64).copy()
            momentum = np.asarray(msg["momentum"], dtype=np.float64).copy()
            step = int(msg.get("step", 0))
            conn.send({"kind": "ready", "worker": msg.get("worker"), "version": msg.get("version", 0)})
        elif cmd == "shutdown":
            conn.close()
            return
        else:
            conn.send({"kind": "error", "worker": msg.get("worker", 0), "error": "unknown command"})


class ProcessEngine:
    def __init__(self, dataset: Dataset, params: np.ndarray, config: ProcConfig,
                 accountant: Optional[Accountant] = None):
        self.dataset = dataset
        self.config = config
        self.params = np.asarray(params, dtype=np.float64).copy()
        self.momentum = np.zeros_like(self.params)
        self.step = 0
        self.version = 0
        self.sampler = FixedBatchSampler(len(dataset), config.batch, config.seed)
        self.accountant = accountant or Accountant(
            delta=config.delta, sigma=config.sigma, q_default=float(config.batch) / len(dataset)
        )
        self.workers: List[WorkerClient] = []
        self.ctx = multiprocessing.get_context("spawn")
        self.restarts = 0
        self.duplicates = 0
        self._start_workers(config.workers)

    # ------------------------------------------------------------------
    def _bounds(self, workers):
        size = self.params.size
        base, rem = divmod(size, workers)
        out, start = [], 0
        for w in range(workers):
            stop = start + base + (1 if w < rem else 0)
            out.append((start, stop))
            start = stop
        return out

    def _start_workers(self, count):
        self._stop_workers()
        bounds = self._bounds(count)
        for i, (a, b) in enumerate(bounds):
            w = WorkerClient(self.ctx, i, self.dataset.x, self.dataset.y,
                             self.dataset.classes, self.dataset.dim, a, b, self.config.seed)
            w.send({"cmd": "init", "params": self.params, "momentum": self.momentum,
                    "worker": i, "step": self.step, "version": self.version})
            w.recv(self.config.timeout)
            self.workers.append(w)

    def _stop_workers(self):
        for w in self.workers:
            w.close()
        self.workers = []

    def _restart_worker(self, index):
        self.restarts += 1
        old = self.workers[index]
        old.kill()
        a, b = old.start, old.stop
        w = WorkerClient(self.ctx, index, self.dataset.x, self.dataset.y,
                         self.dataset.classes, self.dataset.dim, a, b, self.config.seed)
        w.send({"cmd": "init", "params": self.params, "momentum": self.momentum,
                "worker": index, "step": self.step, "version": self.version})
        w.recv(self.config.timeout)
        self.workers[index] = w

    def next_plan(self):
        return self.sampler.plan(self.step)

    def kill_worker(self, index):
        self.workers[index].kill()
        self.workers[index].alive = False

    # ------------------------------------------------------------------
    def run_step(self, plan: StepPlan) -> StepOutcome:
        version = self.version + 1
        attempts = 0
        while True:
            attempts += 1
            try:
                return self._attempt(plan, version, attempts)
            except (ProcessError, BrokenPipeError, EOFError, OSError):
                if attempts >= 4:
                    raise
                # A timed-out worker may still hold stale replies; restart the
                # whole group from the last committed state and fence the step.
                self.version = version + attempts
                version = self.version
                self._start_workers(len(self.workers))

    def _recover_workers(self):
        for i, w in enumerate(self.workers):
            if not w.alive or not w.proc.is_alive():
                self._restart_worker(i)

    def _attempt(self, plan, version, attempts):
        records = [s.record for s in plan.samples]
        # phase 1: local squared norms
        for i, w in enumerate(self.workers):
            w.send({"cmd": "norm", "version": version, "worker": i,
                    "params": self.params, "records": records})
        parts = {}
        losses = 0.0
        count = 0
        for w in self.workers:
            msg = w.recv(self.config.timeout)
            if msg.get("kind") != "norm" or msg.get("version") != version:
                self.duplicates += 1
                continue
            parts[msg["worker"]] = np.asarray(msg["norm_sq"], dtype=np.float64)
            losses += float(msg["loss_sum"])
            count = int(msg["count"])
        if len(parts) != len(self.workers):
            raise ProcessError("incomplete norm phase")
        total_sq = np.sum([parts[i] for i in range(len(self.workers))], axis=0)
        norms = np.sqrt(np.maximum(total_sq, 0.0))
        factors = np.where(norms <= self.config.clip, 1.0,
                           self.config.clip / np.maximum(norms, 1e-300))
        noise = noise_mod.noise_vector(self.config.seed, plan.step, self.params.size)
        # phase 2: prepare
        for i, w in enumerate(self.workers):
            w.send({"cmd": "prepare", "version": version, "worker": i,
                    "params": self.params, "records": records, "factors": factors,
                    "noise": noise[w.start:w.stop], "lr": self.config.lr,
                    "beta": self.config.beta})
        prepared = set()
        for w in self.workers:
            msg = w.recv(self.config.timeout)
            if msg.get("kind") == "prepared" and msg.get("version") == version:
                prepared.add(msg["worker"])
            else:
                self.duplicates += 1
        if len(prepared) != len(self.workers):
            self._abort(version)
            raise ProcessError("incomplete prepare phase")
        # publish
        for i, w in enumerate(self.workers):
            w.send({"cmd": "publish", "version": version, "worker": i})
        published = {}
        for w in self.workers:
            msg = w.recv(self.config.timeout)
            if msg.get("kind") == "published" and msg.get("version") == version:
                published[msg["worker"]] = msg
            else:
                self.duplicates += 1
        if len(published) != len(self.workers):
            self._abort(version)
            raise ProcessError("incomplete publish phase")
        new_params = self.params.copy()
        new_momentum = self.momentum.copy()
        for i in range(len(self.workers)):
            w = self.workers[i]
            new_params[w.start:w.stop] = np.asarray(published[i]["values"], dtype=np.float64)
            new_momentum[w.start:w.stop] = np.asarray(published[i]["momentum"], dtype=np.float64)
        self.params = new_params
        self.momentum = new_momentum
        self.step += 1
        self.version = version
        self.accountant.charge(plan.q)
        update = noise * (self.config.sigma * self.config.clip)
        return StepOutcome(
            step=self.step - 1, version=version, batch=count, loss=losses / max(1, count),
            grad=np.zeros_like(self.params), update=update, noise=noise,
            epsilon=self.accountant.epsilon(), attempts=attempts,
            restarts=self.restarts, duplicate_replies=self.duplicates,
        )

    def _abort(self, version):
        for i, w in enumerate(self.workers):
            if w.alive and w.proc.is_alive():
                try:
                    w.send({"cmd": "abort", "version": version, "worker": i})
                    w.recv(self.config.timeout)
                except Exception:  # noqa: BLE001
                    pass

    # ------------------------------------------------------------------
    def save(self, path):
        path = str(path)
        states = []
        for i, w in enumerate(self.workers):
            w.send({"cmd": "state", "worker": i})
            states.append(w.recv(self.config.timeout))
        meta = {
            "version": 2,
            "step": self.step,
            "engineVersion": self.version,
            "params": self.params.tolist(),
            "momentum": self.momentum.tolist(),
            "workers": len(self.workers),
            "bounds": [[w.start, w.stop] for w in self.workers],
            "spent_epsilon": self.accountant.epsilon(),
            "attempted": self.accountant.attempted,
            "config": self.config.__dict__,
            "sampler": self.sampler.state(),
            "shards": [{"start": s["start"], "stop": s["stop"],
                        "params": s["params"].tolist(), "momentum": s["momentum"].tolist(),
                        "step": s["step"]} for s in states],
        }
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(meta, fh)
        os.replace(tmp, path)

    def load(self, path, workers=None):
        with open(str(path)) as fh:
            meta = json.load(fh)
        if int(meta.get("version", 0)) != 2:
            raise ValueError("unsupported process checkpoint version")
        self.params = np.asarray(meta["params"], dtype=np.float64).copy()
        self.step = int(meta["step"])
        self.version = int(meta.get("engineVersion", self.step))
        self.accountant.restore({"attempted": int(meta.get("attempted", 0)),
                                 "sigma": meta["config"]["sigma"],
                                 "q_default": float(meta["config"]["batch"]) / len(self.dataset)})
        self.sampler.load_state(meta["sampler"])
        if workers is not None and workers != len(self.workers):
            self._start_workers(int(workers))
        return meta

    def close(self):
        self._stop_workers()
