"""End-to-end DP training step orchestration and real worker processes.

Two clipping semantics live here:

* legacy *global* clipping, where the whole flat gradient shares one bound;
* *per-group* clipping (``clip_w``/``clip_b``), where the weight matrix and the
  bias column each have their own bound, their own per-sample norm, their own
  clip factor and their own noise draw.  A group is clipped once for the whole
  logical step even when its columns are spread over several parameter shards.

In both modes the accounting matches the release: the legacy accountant
charges one global release per step; the group accountant charges every group
separately and composes the guarantees.
"""
import multiprocessing
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

from . import clip as clip_mod
from . import grads as grads_mod
from . import groups as groups_mod
from . import merge as merge_mod
from . import noise as noise_mod
from . import norms as norms_mod
from .account import Accountant, GroupAccountant, RELEASE_RDP
from .commit import SGD
from .data import Dataset
from .plan import FixedBatchSampler
from .state import load as load_checkpoint_file
from .state import save as save_checkpoint_file
from .types import Contribution, StepPlan, StepResult


class InjectedFailure(RuntimeError):
    """Raised by the fault-injection hook; not a training error."""


@dataclass
class EngineConfig:
    steps: int = 8
    batch: int = 64
    chunk_size: int = 0
    workers: int = 1
    mode: str = "replica"  # replica | shard
    sigma: float = 0.1
    clip: float = 1.0
    lr: float = 0.5
    beta: float = 0.0
    delta: float = 1e-5
    seed: int = 7
    # Per-group overrides.  ``None``/``None`` keeps legacy global clipping;
    # supplying either bound switches to per-group clipping.  A missing bound
    # or sigma falls back to the global ``clip``/``sigma``.
    clip_w: Optional[float] = None
    clip_b: Optional[float] = None
    sigma_w: Optional[float] = None
    sigma_b: Optional[float] = None
    release_convention: str = RELEASE_RDP


class Engine:
    def __init__(self, dataset: Dataset, params: np.ndarray, config: EngineConfig,
                 accountant=None):
        self.dataset = dataset
        self.config = config
        self.optimizer = SGD(params, lr=config.lr, beta=config.beta, step=0)
        self.sampler = FixedBatchSampler(len(dataset), config.batch, config.seed)
        self.groups = groups_mod.from_config(
            self.optimizer.params.size, dataset.classes, dataset.dim,
            config.clip, config.clip_w, config.clip_b,
            config.sigma, config.sigma_w, config.sigma_b,
        )
        if accountant is None:
            if self.groups is None:
                accountant = Accountant(
                    delta=config.delta, sigma=config.sigma,
                    q_default=float(config.batch) / len(dataset),
                )
            else:
                accountant = GroupAccountant(
                    delta=config.delta, q_default=float(config.batch) / len(dataset),
                    convention=getattr(config, "release_convention", RELEASE_RDP),
                )
        self.accountant = accountant

    # ------------------------------------------------------------------
    # plans and workers
    # ------------------------------------------------------------------
    def next_plan(self) -> StepPlan:
        return self.sampler.plan(self.optimizer.step)

    def _group_spec(self):
        if self.groups is None:
            return None
        return [
            {"name": g.name, "start": g.start, "stop": g.stop,
             "clip": g.clip, "sigma": g.sigma}
            for g in self.groups
        ]

    def _replica_payloads(self, plan: StepPlan, workers: int):
        payloads = []
        spec = self._group_spec()
        for w in range(workers):
            refs = plan.shard(workers, w)
            payloads.append({
                "records": np.asarray([s.record for s in refs], dtype=np.int64),
                "positions": np.asarray([s.slot for s in refs], dtype=np.int64),
                "params": self.optimizer.params,
                "x": self.dataset.x,
                "y": self.dataset.y,
                "classes": self.dataset.classes,
                "dim": self.dataset.dim,
                "clip": self.config.clip,
                "groups": spec,
                "chunk_size": self.config.chunk_size,
            })
        return payloads

    def _shard_bounds(self, workers: int):
        size = self.optimizer.params.size
        base = size // workers
        rem = size % workers
        bounds = []
        start = 0
        for w in range(workers):
            stop = start + base + (1 if w < rem else 0)
            bounds.append((start, stop))
            start = stop
        return bounds

    # ------------------------------------------------------------------
    # one logical step
    # ------------------------------------------------------------------
    def run_step(self, plan: StepPlan, workers: Optional[int] = None,
                 mode: Optional[str] = None, failpoint: Optional[str] = None) -> StepResult:
        workers = int(workers or self.config.workers)
        mode = mode or self.config.mode
        if workers < 1:
            raise ValueError("workers must be positive")
        if mode == "replica":
            result = self._step_replica(plan, workers)
        elif mode == "shard":
            if workers > self.optimizer.params.size:
                raise ValueError("too many shards for the parameter vector")
            result = self._step_shard(plan, workers)
        else:
            raise ValueError("unknown mode: %r" % (mode,))
        return self._commit(plan, result, failpoint)

    def _step_replica(self, plan: StepPlan, workers: int):
        payloads = self._replica_payloads(plan, workers)
        if workers == 1:
            outs = [_replica_worker(payloads[0])]
        else:
            ctx = multiprocessing.get_context("spawn")
            with ctx.Pool(processes=workers) as pool:
                outs = pool.map(_replica_worker, payloads)
        batch = int(sum(o["count"] for o in outs))
        loss_sum = sum(o["loss_sum"] for o in outs)
        if self.groups is not None:
            # Every worker reports the sum of its own *group-clipped* samples
            # and the per-sample factors in plan-slot order.  The step mean is
            # the total clipped sum over every sample, not the mean of the
            # per-worker means (which would weight unequal shards wrongly).
            grad = np.zeros(self.optimizer.params.size, dtype=np.float64)
            factors = np.zeros((batch, len(self.groups)), dtype=np.float64)
            for o in outs:
                if o["count"] == 0:
                    continue
                grad += np.asarray(o["sum"], dtype=np.float64)
                factors[np.asarray(o["positions"], dtype=np.int64)] = np.asarray(
                    o["factors"], dtype=np.float64
                )
            if batch:
                grad = grad / float(batch)
            return {
                "grad": grad,
                "noise": None,
                "loss": float(loss_sum) / float(max(1, batch)),
                "batch": batch,
                "clip_factors": factors,
            }
        means = [o["mean"] for o in outs if o["count"] > 0]
        grad = merge_mod.merge_replica_means(
            [Contribution(plan.step, i, 0, 0, 0, m, 0) for i, m in enumerate(means)]
        )
        return {
            "grad": grad,
            "noise": None,
            "loss": float(loss_sum) / float(max(1, batch)),
            "batch": batch,
            "clip_factors": np.asarray([], dtype=np.float64),
        }

    def _shard_payload(self, plan, records, start, stop, phase, factors=None):
        return {
            "records": records,
            "params": self.optimizer.params,
            "x": self.dataset.x,
            "y": self.dataset.y,
            "classes": self.dataset.classes,
            "dim": self.dataset.dim,
            "clip": self.config.clip,
            "groups": self._group_spec(),
            "start": start,
            "stop": stop,
            "phase": phase,
            "factors": factors,
            "seed": self.config.seed,
            "key": plan.local_step,
            "size": self.optimizer.params.size,
            "sigma": self.config.sigma,
        }

    def _reduce_group_norms(self, outs):
        """Sum each group's local squared norm over all shards owning a piece.

        A group's columns may be split across several shards; the coordinator
        adds those partial squared norms *before* taking the square root, so
        the factor for (sample, group) is a single group-level factor.
        """
        totals = [None] * len(self.groups)
        for o in outs:
            for j, part in o["group_norm_sq"].items():
                arr = np.asarray(part, dtype=np.float64)
                totals[j] = arr if totals[j] is None else totals[j] + arr
        for j, total in enumerate(totals):
            if total is None:
                raise RuntimeError(
                    "group %r was not covered by any shard" % (self.groups[j].name,)
                )
        norms = np.stack([np.sqrt(np.maximum(t, 0.0)) for t in totals], axis=1)
        return groups_mod.factors_from_norms(norms, self.groups)

    def _step_shard(self, plan: StepPlan, workers: int):
        """Parameter-sharded execution: every worker sees all records but only
        owns one contiguous parameter slice.

        Per-group mode: each worker reports the local squared norm of *every
        group overlapping its slice*.  The coordinator reduces those partials
        and produces one factor per (sample, group); a group split over several
        shards is still clipped exactly once.  Noise is added once at commit by
        the coordinator, never by a shard.
        """
        bounds = self._shard_bounds(workers)
        all_records = np.asarray([s.record for s in plan.samples], dtype=np.int64)
        phase1 = []
        for w in range(workers):
            start, stop = bounds[w]
            phase1.append(self._shard_payload(plan, all_records, start, stop, 1))
        if workers == 1:
            outs1 = [_shard_worker(phase1[0])]
        else:
            ctx = multiprocessing.get_context("spawn")
            with ctx.Pool(processes=workers) as pool:
                outs1 = pool.map(_shard_worker, phase1)
        if self.groups is not None:
            factors = self._reduce_group_norms(outs1)
        else:
            # norm_sq is the per-sample squared norm of each shard's slice;
            # summing the shard partials gives the per-sample global norm.
            parts = [np.asarray(o["norm_sq"], dtype=np.float64) for o in outs1]
            global_norm_sq = np.sum(parts, axis=0)
            norms = np.sqrt(np.maximum(global_norm_sq, 0.0))
            factors = np.where(
                norms <= self.config.clip,
                1.0,
                self.config.clip / np.maximum(norms, 1e-300),
            )
        phase2 = []
        for w in range(workers):
            start, stop = bounds[w]
            phase2.append(self._shard_payload(plan, all_records, start, stop, 2, factors))
        if workers == 1:
            outs2 = [_shard_worker(phase2[0])]
        else:
            with ctx.Pool(processes=workers) as pool:
                outs2 = pool.map(_shard_worker, phase2)
        full = np.zeros(self.optimizer.params.size, dtype=np.float64)
        for o in outs2:
            full[int(o["start"]) : int(o["stop"])] += np.asarray(o["values"], dtype=np.float64)
        batch = int(outs1[0]["count"])
        loss_sum = float(outs1[0]["loss_sum"])
        return {
            "grad": full,
            "noise": None,
            # Legacy shard path adds noise inside each worker; group mode adds
            # it exactly once at commit.
            "noise_included": self.groups is None,
            "loss": loss_sum / float(max(1, batch)),
            "batch": batch,
            "clip_factors": factors,
        }

    def _commit(self, plan: StepPlan, result, failpoint):
        count = int(result["batch"])
        if self.groups is not None:
            # Exactly one keyed noise vector per group, per logical step.  It is
            # scaled for the released per-group mean (sensitivity clip/count)
            # and added once, here, so no shard adds its own noise.
            noise, scaled = groups_mod.scaled_group_noise(
                self.config.seed, plan.step, self.groups, max(1, count)
            )
            update = result["grad"] + scaled
            self.accountant.charge_step(self.groups, plan.q)
        elif result.get("noise_included"):
            # Legacy shard workers already added the scaled noise; reconstruct
            # the same keyed vector so the step result still reports it.
            noise = noise_mod.noise_vector(
                self.config.seed, plan.local_step, self.optimizer.params.size
            )
            update = result["grad"]
            self.accountant.charge(plan.q)
        else:
            noise = noise_mod.noise_vector(
                self.config.seed, plan.local_step, self.optimizer.params.size
            )
            # Baseline release convention: noise is scaled for the clipped sum
            # and then added to the averaged gradient.
            update = result["grad"] + noise * (self.config.sigma * self.config.clip)
            self.accountant.charge(plan.q)
        if failpoint == "after_charge":
            raise InjectedFailure("injected after charge")
        if failpoint == "before_apply":
            raise InjectedFailure("injected before apply")
        self.optimizer.apply(update)
        if failpoint == "after_apply":
            raise InjectedFailure("injected after apply")
        return StepResult(
            step=plan.step,
            batch=int(result["batch"]),
            loss=float(result["loss"]),
            grad=np.asarray(result["grad"], dtype=np.float64),
            update=update,
            noise=noise,
            clip_factors=result["clip_factors"],
            epsilon=self.accountant.epsilon(),
            params_norm=float(np.linalg.norm(self.optimizer.params)),
        )

    # ------------------------------------------------------------------
    # checkpoint / report
    # ------------------------------------------------------------------
    def save(self, path) -> None:
        save_checkpoint_file(
            path,
            params=self.optimizer.params,
            step=self.optimizer.step,
            spent_epsilon=self.accountant.epsilon(),
            extra={
                "seed": self.config.seed,
                "batch": self.config.batch,
                "accountant": self.accountant.snapshot(),
            },
        )

    def load(self, path) -> dict:
        state = load_checkpoint_file(path)
        self.optimizer.params = np.asarray(state["params"], dtype=np.float64).copy()
        self.optimizer.step = int(state["step"])
        self.optimizer.version += 1
        saved = (state.get("extra") or {}).get("accountant")
        if saved and hasattr(self.accountant, "restore"):
            self.accountant.restore(saved)
        return state

    def report(self) -> dict:
        rep = self.accountant.report()
        rep.update({
            "step": self.optimizer.step,
            "params_norm": float(np.linalg.norm(self.optimizer.params)),
            "sampler_epoch": self.sampler._epoch,
            "sampler_pos": self.sampler._pos,
        })
        return rep


# ----------------------------------------------------------------------
# top-level worker functions (spawn-safe)
# ----------------------------------------------------------------------
def _group_objects(spec):
    if spec is None:
        return None
    return tuple(
        groups_mod.ParamGroup(g["name"], int(g["start"]), int(g["stop"]),
                              float(g["clip"]), float(g.get("sigma", 0.0)))
        for g in spec
    )


def _replica_worker(payload):
    params = grads_mod.unflatten(payload["params"], payload["classes"], payload["dim"])
    records = np.asarray(payload["records"], dtype=np.int64)
    groups = _group_objects(payload.get("groups"))
    if records.size == 0:
        if groups is None:
            return {"mean": np.zeros(payload["params"].size, dtype=np.float64),
                    "count": 0, "loss_sum": 0.0}
        return {"sum": np.zeros(payload["params"].size, dtype=np.float64),
                "factors": np.zeros((0, len(groups)), dtype=np.float64),
                "positions": np.zeros(0, dtype=np.int64),
                "count": 0, "loss_sum": 0.0}
    x = payload["x"][records]
    y = payload["y"][records]
    g, losses = grads_mod.per_sample_grads(params, x, y)
    if groups is not None:
        # One clipping decision per (sample, group).  Chunking a replica does
        # not change the factors because the norm is computed over the whole
        # group block for the whole replica; no group is split here.
        factors = groups_mod.group_factors(g, groups)
        total = groups_mod.clipped_sum(g, factors, groups)
        return {
            "sum": total,
            "factors": factors,
            "positions": np.asarray(payload["positions"], dtype=np.int64),
            "count": int(g.shape[0]),
            "loss_sum": float(np.sum(losses)),
        }
    chunk_sums = []
    counts = []
    for start, stop in clip_mod.chunk_bounds(g.shape[0], payload["chunk_size"]):
        gg = g[start:stop]
        if gg.shape[0] == 0:
            continue
        factors = norms_mod.clip_factors(gg, payload["clip"])
        chunk_sums.append(clip_mod.clipped_sum(gg, factors))
        counts.append(gg.shape[0])
    return {
        "mean": clip_mod.mean_of_chunk_means(chunk_sums, counts),
        "count": int(g.shape[0]),
        "loss_sum": float(np.sum(losses)),
    }


def _shard_worker(payload):
    params = grads_mod.unflatten(payload["params"], payload["classes"], payload["dim"])
    records = np.asarray(payload["records"], dtype=np.int64)
    start = int(payload["start"])
    stop = int(payload["stop"])
    groups = _group_objects(payload.get("groups"))
    if records.size == 0:
        empty = {"norm_sq": np.zeros(0, dtype=np.float64), "count": 0, "loss_sum": 0.0,
                 "values": np.zeros(max(0, stop - start), dtype=np.float64),
                 "start": start, "stop": stop}
        if groups is not None:
            empty["group_norm_sq"] = {j: np.zeros(0, dtype=np.float64)
                                      for j, _g, _lo, _hi in groups_mod.overlaps(groups, start, stop)}
        return empty
    x = payload["x"][records]
    y = payload["y"][records]
    g, losses = grads_mod.per_sample_grads(params, x, y)
    local = g[:, start:stop]
    if payload["phase"] == 1:
        out = {
            "norm_sq": norms_mod.shard_norm_sq_partials(local),
            "count": int(g.shape[0]),
            "loss_sum": float(np.sum(losses)),
            "values": None,
            "start": start,
            "stop": stop,
        }
        if groups is not None:
            # Report the *local* squared norm for each group overlapping this
            # slice.  The coordinator sums partials across shards; a worker
            # never computes a factor on its own.
            out["group_norm_sq"] = {
                j: np.einsum("ij,ij->i", g[:, start + lo:start + hi],
                             g[:, start + lo:start + hi])
                for j, _grp, lo, hi in groups_mod.overlaps(groups, start, stop)
            }
        return out
    factors = np.asarray(payload["factors"], dtype=np.float64)
    if groups is not None:
        # The factor matrix is (samples, groups); each group's columns are
        # clipped with their own factor, and no noise is added per shard.
        local_sum = groups_mod.clipped_sum_local(g, factors, groups, start, stop)
        values = local_sum / float(max(1, int(records.size)))
    else:
        local_sum = clip_mod.clipped_sum(local, factors)
        noise = noise_mod.noise_for_range(
            int(payload["seed"]), int(payload["key"]), int(payload["size"]), start, stop
        )
        values = local_sum / float(max(1, int(records.size))) + noise * (
            float(payload["sigma"]) * float(payload["clip"])
        )
    return {
        "norm_sq": None,
        "count": int(g.shape[0]),
        "loss_sum": float(np.sum(losses)),
        "values": values,
        "start": start,
        "stop": stop,
    }
