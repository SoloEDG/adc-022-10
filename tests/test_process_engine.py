import unittest
import numpy as np

from dptrain import grads
from dptrain.data import synthetic
from dptrain.process_engine import ProcessEngine, ProcConfig


class TestProcessEngine(unittest.TestCase):
    def setUp(self):
        self.data = synthetic(n=128, dim=4, classes=5, seed=21)
        self.params = grads.init_params(5, 4, seed=3).flat()

    def _engine(self, **kw):
        base = dict(batch=16, workers=2, sigma=0.0, lr=0.2, beta=0.9, seed=9, timeout=10.0)
        base.update(kw)
        return ProcessEngine(self.data, self.params, ProcConfig(**base))

    def test_runs_two_real_workers(self):
        eng = self._engine()
        try:
            out = eng.run_step(eng.next_plan())
            self.assertEqual(out.step, 0)
            self.assertEqual(out.attempts, 1)
            self.assertTrue(np.all(np.isfinite(eng.params)))
        finally:
            eng.close()

    def test_kill_and_retry_is_numerically_equal(self):
        a = self._engine()
        b = self._engine()
        try:
            a.run_step(a.next_plan())
            a.run_step(a.next_plan())
            b.run_step(b.next_plan())
            b.kill_worker(0)
            out = b.run_step(b.next_plan())
            self.assertEqual(out.attempts, 2)
            self.assertLess(float(np.max(np.abs(a.params - b.params))), 1e-12)
        finally:
            a.close(); b.close()

    def test_checkpoint_roundtrip_metadata(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.ck")
            a = self._engine()
            try:
                for _ in range(2):
                    a.run_step(a.next_plan())
                a.save(path)
                step = a.step
            finally:
                a.close()
            b = self._engine(workers=3)
            try:
                meta = b.load(path, workers=2)
                self.assertEqual(meta["version"], 2)
                self.assertEqual(b.step, step)
                self.assertEqual(b.sampler._pos, 2 * 16)
            finally:
                b.close()


if __name__ == "__main__":
    unittest.main()
