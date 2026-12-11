import math
import os
import tempfile
import unittest

import numpy as np

from dptrain import clip as clip_mod
from dptrain import grads as grads_mod
from dptrain import merge as merge_mod
from dptrain import noise as noise_mod
from dptrain import norms as norms_mod
from dptrain import reference as ref
from dptrain.account import Accountant, epsilon_fixed, rdp_single
from dptrain.commit import SGD
from dptrain.data import synthetic
from dptrain.engine import Engine, EngineConfig, InjectedFailure
from dptrain.plan import FixedBatchSampler
from dptrain.state import load, save
from dptrain.types import Contribution


class TestPlan(unittest.TestCase):
    def test_epoch_covers_every_record_once(self):
        sampler = FixedBatchSampler(103, 16, seed=5)
        seen = []
        for step in range(7):
            plan = sampler.plan(step)
            seen.extend(plan.records())
        self.assertEqual(len(seen), 103)
        self.assertEqual(sorted(seen), list(range(103)))

    def test_short_last_batch(self):
        sampler = FixedBatchSampler(10, 4, seed=1)
        sizes = [len(sampler.plan(i)) for i in range(3)]
        self.assertEqual(sizes, [4, 4, 2])

    def test_shard_partition_is_disjoint(self):
        sampler = FixedBatchSampler(20, 10, seed=2)
        plan = sampler.plan(0)
        parts = [plan.shard(3, w) for w in range(3)]
        ids = [s.record for p in parts for s in p]
        self.assertEqual(sorted(ids), sorted(plan.records()))


class TestGradients(unittest.TestCase):
    def setUp(self):
        self.data = synthetic(n=32, dim=5, classes=6, seed=11)
        self.params = grads_mod.init_params(6, 5, seed=2)
        self.flat = self.params.flat()

    def test_analytic_matches_finite_difference(self):
        for record in (0, 3, 9):
            a = ref.sample_gradient(record, self.flat, self.data, 6, 5)
            b = ref.finite_difference(record, self.flat, self.data, 6, 5)
            self.assertLess(float(np.max(np.abs(a - b))), 1e-7)

    def test_clip_factors(self):
        g = np.asarray([[3.0, 4.0], [0.3, 0.4], [0.0, 0.0]])
        f = norms_mod.clip_factors(g, 1.0)
        self.assertAlmostEqual(f[0], 0.2)
        self.assertEqual(f[1], 1.0)
        self.assertEqual(f[2], 1.0)

    def test_dense_clipped_mean_matches_manual(self):
        sampler = FixedBatchSampler(32, 8, seed=3)
        plan = sampler.plan(0)
        direct = ref.dense_clipped_mean(plan, self.flat, self.data, 0.7, 6, 5)
        g, _ = grads_mod.per_sample_grads(
            self.params, self.data.x[np.asarray(plan.records())], self.data.y[np.asarray(plan.records())]
        )
        f = norms_mod.clip_factors(g, 0.7)
        manual = np.sum(g * f[:, None], axis=0) / 8.0
        self.assertLess(float(np.max(np.abs(direct - manual))), 1e-14)


class TestAccumulation(unittest.TestCase):
    def test_mean_of_chunk_means_weights_unequal_chunks_differently(self):
        sums = [np.asarray([3.0]), np.asarray([1.0])]
        counts = [3, 1]
        self.assertAlmostEqual(float(clip_mod.mean_of_sum(sums, counts)[0]), 1.0)
        self.assertAlmostEqual(float(clip_mod.mean_of_chunk_means(sums, counts)[0]), (1.0 + 1.0) / 2.0)

    def test_clip_and_chunk_mean(self):
        g = np.asarray([[3.0, 4.0], [0.0, 0.0]])
        mean, n = clip_mod.clip_and_chunk_mean(g, 1.0)
        self.assertEqual(n, 2.0)
        self.assertAlmostEqual(float(mean[0]), 0.3)


class TestNoise(unittest.TestCase):
    def test_keyed_noise_is_reproducible(self):
        a = noise_mod.noise_vector(7, 3, 8)
        b = noise_mod.noise_vector(7, 3, 8)
        c = noise_mod.noise_vector(7, 4, 8)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_slice_matches_full_vector(self):
        full = noise_mod.noise_vector(7, 3, 16)
        part = noise_mod.noise_for_range(7, 3, 16, 4, 9)
        np.testing.assert_array_equal(part, full[4:9])

    def test_release_std(self):
        self.assertAlmostEqual(noise_mod.released_noise_std(1.5, 2.0, 8), 0.375)


class TestMerge(unittest.TestCase):
    def test_merge_sum(self):
        a = Contribution(0, 0, 1, 0, 2, np.asarray([1.0, 2.0]), 2)
        b = Contribution(0, 1, 1, 0, 2, np.asarray([3.0, 4.0]), 2)
        np.testing.assert_allclose(merge_mod.merge_sum([a, b], 2), [4.0, 6.0])

    def test_merge_replica_means(self):
        a = Contribution(0, 0, 1, 0, 0, np.asarray([1.0]), 2)
        b = Contribution(0, 1, 1, 0, 0, np.asarray([3.0]), 2)
        np.testing.assert_allclose(merge_mod.merge_replica_means([a, b]), [2.0])


class TestOptimizer(unittest.TestCase):
    def test_sgd_momentum(self):
        opt = SGD(np.asarray([1.0, 2.0]), lr=0.1, beta=0.9)
        opt.apply(np.asarray([1.0, -1.0]))
        np.testing.assert_allclose(opt.momentum, [1.0, -1.0])
        np.testing.assert_allclose(opt.params, [0.9, 2.1])
        opt.apply(np.asarray([1.0, 1.0]))
        np.testing.assert_allclose(opt.momentum, [1.9, 0.1])
        self.assertEqual(opt.step, 2)


class TestAccounting(unittest.TestCase):
    def test_gaussian_full_batch_limit(self):
        self.assertAlmostEqual(rdp_single(1.0, 2.0, 8), 8.0 / (2.0 * 4.0))

    def test_float_matches_decimal(self):
        for alpha in (2, 4, 9, 16, 33, 64):
            a = rdp_single(0.1, 1.1, alpha)
            b = ref.rdp_decimal(0.1, 1.1, alpha)
            self.assertLess(abs(a - b), 1e-9, (alpha, a, b))

    def test_epsilon_increases_with_steps(self):
        a = epsilon_fixed(0.1, 1.1, 10, 1e-5)
        b = epsilon_fixed(0.1, 1.1, 20, 1e-5)
        self.assertGreater(b, a)
        self.assertGreater(a, 0.0)

    def test_accountant_uses_default_q(self):
        acc = Accountant(delta=1e-5, sigma=1.1, q_default=0.1)
        acc.charge(0.2)
        acc.charge(0.2)
        self.assertAlmostEqual(acc.epsilon(), epsilon_fixed(0.1, 1.1, 2, 1e-5))


class TestCheckpoint(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ckpt.npz")
            save(path, np.asarray([1.0, 2.0]), step=3, spent_epsilon=0.25)
            state = load(path)
            np.testing.assert_allclose(state["params"], [1.0, 2.0])
            self.assertEqual(state["step"], 3)
            self.assertAlmostEqual(state["spent_epsilon"], 0.25)

    def test_rejects_unknown_version(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bad.npz")
            np.savez(path, params=np.zeros(2), meta=np.asarray('{"version": 99}'))
            with self.assertRaises(ValueError):
                load(path)


class TestEngine(unittest.TestCase):
    def setUp(self):
        self.data = synthetic(n=128, dim=4, classes=5, seed=21)
        self.params = grads_mod.init_params(5, 4, seed=3).flat()

    def _engine(self, **kw):
        base = dict(steps=3, batch=16, lr=0.5, clip=0.5, sigma=0.0, seed=9)
        base.update(kw)
        return Engine(self.data, self.params, EngineConfig(**base))

    def test_single_worker_training_reduces_loss(self):
        eng = self._engine()
        losses = []
        for _ in range(10):
            plan = eng.next_plan()
            r = eng.run_step(plan)
            losses.append(r.loss)
        self.assertLess(losses[-1], losses[0])

    def test_equal_worker_partition_matches_single(self):
        a = self._engine()
        b = self._engine(workers=2)
        for _ in range(2):
            ra = a.run_step(a.next_plan())
            rb = b.run_step(b.next_plan())
            self.assertLess(float(np.max(np.abs(ra.update - rb.update))), 1e-12)

    def test_shard_matches_replica(self):
        a = self._engine()
        b = self._engine(mode="shard", workers=2, sigma=0.1)
        c = self._engine(workers=1, sigma=0.1)
        for _ in range(2):
            r1 = a.run_step(a.next_plan())
            r2 = b.run_step(b.next_plan())
            r3 = c.run_step(c.next_plan())
            self.assertLess(float(np.max(np.abs(r2.update - r3.update))), 1e-12)

    def test_shard_mode_runs(self):
        eng = self._engine(mode="shard", workers=2)
        r = eng.run_step(eng.next_plan())
        self.assertEqual(r.step, 0)
        self.assertTrue(np.all(np.isfinite(r.update)))

    def test_net_norm_sq(self):
        g = np.asarray([1.0, 2.0, 2.0])
        self.assertEqual(grads_mod.net_norm_sq(g), 9.0)

    def test_injected_failure_raises(self):
        eng = self._engine()
        with self.assertRaises(InjectedFailure):
            eng.run_step(eng.next_plan(), failpoint="after_apply")


if __name__ == "__main__":
    unittest.main()
