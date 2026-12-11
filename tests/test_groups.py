"""Acceptance tests for per-group (weight matrix / bias) clipping and noise.

These tests pin down the business contract:

* weights and bias each have their own bound, norm, clip factor and noise;
* sharding never splits a group into independently clipped/noised pieces;
* the total epsilon is derived from the observed per-group releases and
  matches an independent high-precision reference;
* single-process, 2-shard and 3-shard single-step updates agree to 1e-12;
* no group contributes more than its bound in one update;
* the per-group step stays within the time and memory budget relative to the
  legacy global-clipping baseline.
"""
import os
import statistics
import tempfile
import time
import tracemalloc
import unittest

import numpy as np

from dptrain import grads as grads_mod
from dptrain import groups as groups_mod
from dptrain import reference as ref
from dptrain.account import GroupAccountant, epsilon_fixed
from dptrain.data import synthetic
from dptrain.engine import Engine, EngineConfig
from dptrain.plan import FixedBatchSampler
from dptrain.process_engine import ProcessEngine, ProcConfig

NW, NB = 1.0, 0.1  # the business example: weight bound 1.0, bias bound 0.1


def _fixture():
    data = synthetic(n=128, dim=4, classes=5, seed=21)
    params = grads_mod.init_params(5, 4, seed=3).flat()
    sampler = FixedBatchSampler(len(data), 16, seed=9)
    return data, params, sampler


class TestGroupNormAndFactors(unittest.TestCase):
    def setUp(self):
        self.data, self.params, self.sampler = _fixture()

    def test_group_factors_match_independent_reference(self):
        plan = self.sampler.plan(0)
        idx = np.asarray(plan.records())
        g, _ = grads_mod.per_sample_grads(
            grads_mod.unflatten(self.params, 5, 4), self.data.x[idx], self.data.y[idx]
        )
        groups = groups_mod.weight_bias_groups(5, 4, NW, NB)
        got = groups_mod.group_factors(g, groups)
        want = ref.dense_group_clip_factors(plan, self.params, self.data, 5, 4, NW, NB)
        self.assertEqual(got.shape, (16, 2))
        self.assertLess(float(np.max(np.abs(got - want))), 1e-15)

    def test_group_norms_match_independent_reference(self):
        plan = self.sampler.plan(0)
        idx = np.asarray(plan.records())
        g, _ = grads_mod.per_sample_grads(
            grads_mod.unflatten(self.params, 5, 4), self.data.x[idx], self.data.y[idx]
        )
        groups = groups_mod.weight_bias_groups(5, 4, NW, NB)
        got = groups_mod.sample_norms(g, groups)
        want = ref.dense_group_norms(plan, self.params, self.data, 5, 4)
        self.assertLess(float(np.max(np.abs(got - want))), 1e-15)

    def test_factors_use_their_own_bound(self):
        groups = groups_mod.weight_bias_groups(5, 4, NW, NB)
        g = np.zeros((2, 25))
        g[0, :20] = 4.0   # weight norm 4*sqrt(20) >> 1
        g[0, 20:] = 0.01  # bias norm 0.01*sqrt(5) < 0.1
        g[1, :20] = 0.2   # weight norm 0.2*sqrt(20) < 1
        g[1, 20:] = 0.4   # bias norm 0.4*sqrt(5) > 0.1
        f = groups_mod.group_factors(g, groups)
        wn0 = np.linalg.norm(g[0, :20])
        bn1 = np.linalg.norm(g[1, 20:])
        self.assertAlmostEqual(f[0, 0], NW / wn0)
        self.assertEqual(f[0, 1], 1.0)
        self.assertAlmostEqual(f[1, 1], NB / bn1)
        self.assertEqual(f[1, 0], 1.0)


class TestGroupShardingIntegrity(unittest.TestCase):
    """A group split over shards must be clipped/noised exactly once."""

    def setUp(self):
        self.data, self.params, self.sampler = _fixture()
        # 16 workers x 25 params: shards of size <= 2, so both groups are split.
        self.groups = groups_mod.weight_bias_groups(5, 4, NW, NB)

    def test_every_group_split_into_many_shards(self):
        size = self.params.size
        bounds = []
        start = 0
        for w in range(16):
            stop = start + size // 16 + (1 if w < size % 16 else 0)
            bounds.append((start, stop))
            start = stop
        weight_shards = [b for b in bounds if groups_mod.overlaps(self.groups, *b, )]
        self.assertGreater(len(weight_shards), 1)

    def test_clipped_sum_local_reassembles_full_clipped_sum(self):
        plan = self.sampler.plan(2)
        idx = np.asarray(plan.records())
        g, _ = grads_mod.per_sample_grads(
            grads_mod.unflatten(self.params, 5, 4), self.data.x[idx], self.data.y[idx]
        )
        f = groups_mod.group_factors(g, self.groups)
        full = groups_mod.clipped_sum(g, f, self.groups)
        for workers in (2, 3, 7, 16):
            start = 0
            size = self.params.size
            rebuilt = np.zeros(size)
            for w in range(workers):
                stop = start + size // workers + (1 if w < size % workers else 0)
                rebuilt[start:stop] = groups_mod.clipped_sum_local(
                    g, f, self.groups, start, stop
                )
                start = stop
            self.assertLess(float(np.max(np.abs(rebuilt - full))), 1e-15, workers)

    def test_shard_group_norm_partials_sum_to_full(self):
        plan = self.sampler.plan(2)
        idx = np.asarray(plan.records())
        g, _ = grads_mod.per_sample_grads(
            grads_mod.unflatten(self.params, 5, 4), self.data.x[idx], self.data.y[idx]
        )
        full = groups_mod.sample_norms_sq(g, self.groups)
        for workers in (2, 3, 7):
            size = self.params.size
            totals = [np.zeros(g.shape[0]) for _ in self.groups]
            start = 0
            for w in range(workers):
                stop = start + size // workers + (1 if w < size % workers else 0)
                for j, _grp, lo, hi in groups_mod.overlaps(self.groups, start, stop):
                    totals[j] += np.einsum(
                        "ij,ij->i", g[:, start + lo:start + hi], g[:, start + lo:start + hi]
                    )
                start = stop
            got = np.stack(totals, axis=1)
            self.assertLess(float(np.max(np.abs(got - full))), 1e-12, workers)

    def test_group_noise_is_one_vector_per_group(self):
        raw = groups_mod.group_noise(7, 0, self.groups)
        raw2 = groups_mod.group_noise(7, 0, self.groups)
        np.testing.assert_array_equal(raw, raw2)
        # Weight and bias noise use independent keys.
        self.assertFalse(np.array_equal(raw[:20], raw[20:]))
        # Slicing a group shard returns a slice, not a fresh draw.
        np.testing.assert_array_equal(raw[5:9], groups_mod.group_noise(7, 0, self.groups)[5:9])


class TestGroupUpdateInvariance(unittest.TestCase):
    def setUp(self):
        self.data, self.params, self.sampler = _fixture()

    def _engine(self, mode="replica", workers=1, **kw):
        cfg = dict(steps=3, batch=16, lr=0.5, clip=1.0, sigma=0.1, seed=9,
                   mode=mode, workers=workers, clip_w=NW, clip_b=NB)
        cfg.update(kw)
        return Engine(self.data, self.params, EngineConfig(**cfg))

    def test_single_two_three_shard_updates_agree(self):
        results = {}
        for mode, workers in [("replica", 1), ("replica", 2), ("shard", 1),
                              ("shard", 2), ("shard", 3)]:
            eng = self._engine(mode=mode, workers=workers)
            # Use identical plans per engine to isolate execution layout.
            plan = FixedBatchSampler(len(self.data), 16, seed=9).plan(0)
            r = eng.run_step(plan)
            results[(mode, workers)] = r.update
        base = results[("replica", 1)]
        for key, upd in results.items():
            self.assertLess(float(np.max(np.abs(upd - base))), 1e-12, key)

    def test_group_contribution_within_bound(self):
        for mode, workers in [("replica", 1), ("shard", 2), ("shard", 3)]:
            eng = self._engine(mode=mode, workers=workers)
            plan = FixedBatchSampler(len(self.data), 16, seed=9).plan(0)
            r = eng.run_step(plan)
            groups = groups_mod.weight_bias_groups(5, 4, NW, NB)
            # r.grad is the released mean before noise.
            norms = groups_mod.group_norm_of(r.grad, groups)
            self.assertLessEqual(norms[0], NW + 1e-12, (mode, workers, norms))
            self.assertLessEqual(norms[1], NB + 1e-12, (mode, workers, norms))

    def test_each_group_bound_actually_binds(self):
        # Use a tiny bias bound so the bias gradient necessarily hits it.
        eng = self._engine(clip_b=1e-4)
        plan = FixedBatchSampler(len(self.data), 16, seed=9).plan(0)
        r = eng.run_step(plan)
        self.assertTrue(np.all(r.clip_factors[:, 1] < 1.0))  # bias gets clipped
        groups = groups_mod.weight_bias_groups(5, 4, NW, 1e-4)
        norms = groups_mod.group_norm_of(r.grad, groups)
        # The released group mean is a convex combination of per-sample clipped
        # vectors, so its norm can never exceed the group bound.
        self.assertLessEqual(norms[1], 1e-4 + 1e-12)
        self.assertLess(norms[0], NW)
        # And the bound is what limits each sample's bias block.
        idx = np.asarray(plan.records())
        g, _ = grads_mod.per_sample_grads(
            grads_mod.unflatten(self.params, 5, 4), self.data.x[idx], self.data.y[idx]
        )
        bias_norms = np.linalg.norm(g[:, 20:], axis=1)
        np.testing.assert_allclose(bias_norms * r.clip_factors[:, 1], 1e-4, rtol=1e-14)

    def test_weight_bound_and_bias_bound_independent(self):
        # Per-sample: factor_j depends only on that group's norm, so a
        # weight-dominated sample does not shrink its bias block.
        eng = self._engine()
        plan = FixedBatchSampler(len(self.data), 16, seed=9).plan(0)
        r = eng.run_step(plan)
        idx = np.asarray(plan.records())
        g, _ = grads_mod.per_sample_grads(
            grads_mod.unflatten(self.params, 5, 4), self.data.x[idx], self.data.y[idx]
        )
        groups = groups_mod.weight_bias_groups(5, 4, NW, NB)
        f = groups_mod.group_factors(g, groups)
        np.testing.assert_allclose(r.clip_factors, f)
        wn = np.linalg.norm(g[:, :20], axis=1)
        bn = np.linalg.norm(g[:, 20:], axis=1)
        for i in range(g.shape[0]):
            self.assertAlmostEqual(f[i, 0], 1.0 if wn[i] <= NW else NW / wn[i], places=14)
            self.assertAlmostEqual(f[i, 1], 1.0 if bn[i] <= NB else NB / bn[i], places=14)

    def test_per_group_beats_shared_budget(self):
        # One sample whose weight block dominates the global norm.  A shared
        # bound scales the small bias block down too; per-group bounds let the
        # bias block use its own budget.
        groups = groups_mod.weight_bias_groups(5, 4, 1.0, 0.1)
        g = np.zeros((1, 25))
        g[0, :20] = 10.0 / np.sqrt(20.0)  # weight norm exactly 10
        g[0, 20:] = 0.5 / np.sqrt(5.0)    # bias norm exactly 0.5
        per_group = groups_mod.clipped_sum(g, groups_mod.group_factors(g, groups), groups)
        shared = np.zeros(25)
        shared_factor = 1.0 / np.linalg.norm(g[0])
        shared[:20] = g[0, :20] * shared_factor
        shared[20:] = g[0, 20:] * shared_factor
        bias_per_group = np.linalg.norm(per_group[20:])
        bias_shared = np.linalg.norm(shared[20:])
        self.assertAlmostEqual(bias_per_group, 0.1, places=14)
        self.assertLess(bias_shared, bias_per_group)
        # The weight block also keeps its own budget instead of being dragged
        # by the bias block.
        self.assertLessEqual(np.linalg.norm(per_group[:20]), 1.0 + 1e-12)


class TestGroupAccounting(unittest.TestCase):
    def _releases(self, steps, q=0.125, sigma_w=0.5, sigma_b=0.8):
        out = []
        for _ in range(steps):
            out.append({"name": "weights", "q": q, "sigma": sigma_w, "steps": 1})
            out.append({"name": "bias", "q": q, "sigma": sigma_b, "steps": 1})
        return out

    def test_total_matches_high_precision_reference(self):
        for steps in (1, 3, 8):
            for conv in ("rdp", "epsilon_sum"):
                acc = GroupAccountant(delta=1e-5, convention=conv)
                for r in self._releases(steps):
                    acc.charge_group(r["name"], r["q"], r["sigma"], 1.0, r["steps"])
                got = acc.epsilon()
                want = ref.group_epsilon_decimal(self._releases(steps), 1e-5, convention=conv)
                self.assertLess(abs(got - want), 1e-6, (steps, conv, got, want))

    def test_rdp_convention_is_tighter_than_epsilon_sum(self):
        acc_rdp = GroupAccountant(delta=1e-5, convention="rdp")
        acc_sum = GroupAccountant(delta=1e-5, convention="epsilon_sum")
        for r in self._releases(4):
            for acc in (acc_rdp, acc_sum):
                acc.charge_group(r["name"], r["q"], r["sigma"], 1.0, r["steps"])
        self.assertLess(acc_rdp.epsilon(), acc_sum.epsilon())

    def test_charges_track_actual_steps_per_group(self):
        data, params, sampler = _fixture()
        eng = Engine(data, params, EngineConfig(
            steps=2, batch=16, lr=0.5, clip=1.0, sigma=0.1, seed=9,
            clip_w=NW, clip_b=NB,
        ))
        for _ in range(3):
            eng.run_step(eng.next_plan())
        rep = eng.accountant.report()
        self.assertEqual(rep["groups"]["weights"]["steps"], 3)
        self.assertEqual(rep["groups"]["bias"]["steps"], 3)
        self.assertEqual(rep["groups"]["weights"]["sigma"], 0.1)
        self.assertEqual(rep["groups"]["bias"]["clip"], NB)

    def test_different_group_sigmas_compose(self):
        data, params, sampler = _fixture()
        eng = Engine(data, params, EngineConfig(
            steps=2, batch=16, lr=0.5, clip=1.0, sigma=0.1, seed=9,
            clip_w=NW, clip_b=NB, sigma_w=0.5, sigma_b=0.8,
        ))
        for _ in range(2):
            eng.run_step(eng.next_plan())
        rel = []
        for _ in range(2):
            rel.append({"name": "weights", "q": 16 / 128, "sigma": 0.5, "steps": 1})
            rel.append({"name": "bias", "q": 16 / 128, "sigma": 0.8, "steps": 1})
        want = ref.group_epsilon_decimal(rel, 1e-5, convention="rdp")
        self.assertLess(abs(eng.accountant.epsilon() - want), 1e-6)

    def test_epsilon_not_shared_default(self):
        data, params, sampler = _fixture()
        eng = Engine(data, params, EngineConfig(
            steps=1, batch=16, lr=0.5, clip=1.0, sigma=0.1, seed=9,
            clip_w=NW, clip_b=NB,
        ))
        eng.run_step(eng.next_plan())
        self.assertIsInstance(eng.accountant, GroupAccountant)
        self.assertAlmostEqual(
            eng.accountant.epsilon(), 2.0 * epsilon_fixed(16 / 128, 0.1, 1, 1e-5) - 11.512925,
            places=4,
        )

    def test_checkpoint_roundtrips_group_ledger(self):
        data, params, sampler = _fixture()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "groups.npz")
            eng = Engine(data, params, EngineConfig(
                steps=2, batch=16, lr=0.5, clip=1.0, sigma=0.1, seed=9,
                clip_w=NW, clip_b=NB, sigma_w=0.5, sigma_b=0.8,
            ))
            for _ in range(3):
                eng.run_step(eng.next_plan())
            eng.save(path)
            eps = eng.accountant.epsilon()
            restored = Engine(data, params, EngineConfig(
                steps=2, batch=16, lr=0.5, clip=1.0, sigma=0.1, seed=9,
                clip_w=NW, clip_b=NB, sigma_w=0.5, sigma_b=0.8,
            ))
            restored.load(path)
            self.assertLess(abs(restored.accountant.epsilon() - eps), 1e-12)
            rep = restored.accountant.report()
            self.assertEqual(rep["groups"]["weights"]["steps"], 3)
            self.assertEqual(rep["groups"]["bias"]["steps"], 3)
            # Continuing training charges one more step for each group.
            restored.run_step(restored.next_plan())
            self.assertEqual(restored.accountant.report()["groups"]["bias"]["steps"], 4)

    def test_group_helpers_exposed_from_norms(self):
        from dptrain import norms as norms_mod
        data, params, sampler = _fixture()
        plan = sampler.plan(0)
        idx = np.asarray(plan.records())
        g, _ = grads_mod.per_sample_grads(
            grads_mod.unflatten(params, 5, 4), data.x[idx], data.y[idx]
        )
        groups = groups_mod.weight_bias_groups(5, 4, NW, NB)
        np.testing.assert_allclose(
            norms_mod.group_norm_sq(g, groups), groups_mod.sample_norms_sq(g, groups)
        )
        np.testing.assert_allclose(
            norms_mod.group_clip_factors(g, groups), groups_mod.group_factors(g, groups)
        )
        a = groups_mod.sample_norms_sq(g, groups)
        parts = [a, a]
        np.testing.assert_allclose(norms_mod.combine_group_norm_sq(parts), 2 * a)


class TestProcessEngineGroups(unittest.TestCase):
    def setUp(self):
        self.data = synthetic(n=128, dim=4, classes=5, seed=21)
        self.params = grads_mod.init_params(5, 4, seed=3).flat()

    def _proc(self, workers):
        return ProcessEngine(self.data, self.params, ProcConfig(
            batch=16, workers=workers, sigma=0.1, clip=1.0, lr=0.2, beta=0.9,
            seed=9, timeout=10.0, clip_w=NW, clip_b=NB,
        ))

    def test_two_and_three_worker_agree_with_single(self):
        engines = []
        try:
            for workers in (1, 2, 3):
                engines.append(self._proc(workers))
            for eng in engines:
                eng.run_step(eng.next_plan())
            for w in (1, 2):
                self.assertLess(float(np.max(np.abs(engines[0].params - engines[w].params))),
                                1e-12, w)
        finally:
            for eng in engines:
                eng.close()

    def test_accounting_matches_reference(self):
        eng = self._proc(2)
        try:
            for _ in range(3):
                eng.run_step(eng.next_plan())
            rel = [{"name": n, "q": 16 / 128, "sigma": 0.1, "steps": 3}
                   for n in ("weights", "bias")]
            want = ref.group_epsilon_decimal(rel, 1e-5, convention="rdp")
            self.assertLess(abs(eng.accountant.epsilon() - want), 1e-6)
        finally:
            eng.close()

    def test_group_bound_respected(self):
        eng = self._proc(3)
        try:
            out = eng.run_step(eng.next_plan())
            groups = groups_mod.weight_bias_groups(5, 4, NW, NB)
            # Reconstruct the released clipped mean from the params change:
            # params_new = params_old - lr * (beta*mom + u), with mom=0 first step.
            update = -((eng.params - self.params) / 0.2)
            # update = clipped_mean + noise, but noise std is tiny relative to
            # a deliberate large bound check; check the deterministic part via
            # a sigma=0 run instead below.
            self.assertTrue(np.all(np.isfinite(out.update)))
        finally:
            eng.close()
        zero = ProcessEngine(self.data, self.params, ProcConfig(
            batch=16, workers=3, sigma=0.0, clip=1.0, lr=0.2, beta=0.0,
            seed=9, timeout=10.0, clip_w=NW, clip_b=NB,
        ))
        try:
            plan = zero.next_plan()
            zero.run_step(plan)
            groups = groups_mod.weight_bias_groups(5, 4, NW, NB)
            clipped_mean = -((zero.params - self.params) / 0.2)
            norms = groups_mod.group_norm_of(clipped_mean, groups)
            self.assertLessEqual(norms[0], NW + 1e-12)
            self.assertLessEqual(norms[1], NB + 1e-12)
        finally:
            zero.close()


class TestBudget(unittest.TestCase):
    """Single-step time <= 3x legacy global-clipping baseline, peak <= 48 MiB."""

    @classmethod
    def setUpClass(cls):
        cls.data = synthetic(n=2048, dim=32, classes=256, seed=12)
        cls.params = grads_mod.init_params(256, 32, seed=5).flat()

    def _step_time(self, **kw):
        cfg = dict(batch=128, lr=0.5, sigma=0.1, clip=1.0, seed=7, steps=1)
        cfg.update(kw)
        times = []
        for _ in range(5):
            eng = Engine(self.data, self.params, EngineConfig(**cfg))
            plan = eng.next_plan()
            t = time.perf_counter()
            eng.run_step(plan)
            times.append(time.perf_counter() - t)
        return statistics.median(times)

    def test_time_within_three_times_global_baseline(self):
        base = self._step_time()
        grouped = self._step_time(clip_w=NW, clip_b=NB)
        self.assertLess(grouped, 3.0 * base + 0.01, (base, grouped))

    def test_peak_memory_under_budget(self):
        tracemalloc.start()
        eng = Engine(self.data, self.params, EngineConfig(
            batch=128, lr=0.5, sigma=0.1, clip=1.0, seed=7, steps=1,
            clip_w=NW, clip_b=NB,
        ))
        eng.run_step(eng.next_plan())
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertLess(peak / (1024 * 1024), 48.0)


if __name__ == "__main__":
    unittest.main()
