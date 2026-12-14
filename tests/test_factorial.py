import unittest
from pathlib import Path

import jax
import numpy as np

from experiments.factorial import HISTORY_DIR, checkpoint_comparisons, factorial
from src.optimize import DPSOConfig, dpso_run
from src.utils._functions import BENCHMARKS


class FactorialTests(unittest.TestCase):
    def test_multimodal_history_directory(self):
        self.assertEqual(HISTORY_DIR, Path("output/multimodal/factorial"))

    def test_registry_groups(self):
        groups = {bench.name: bench.group for bench in BENCHMARKS}
        self.assertEqual(groups["Exponential"], "unimodal")
        self.assertEqual(list(groups.values()), ["unimodal"] * 16 + ["multimodal"] * 20)

    def test_factorial_retains_paired_histories(self):
        bench = BENCHMARKS[0]
        seeds = jax.random.split(jax.random.key(42), 2)
        histories = factorial(bench, 4, seeds)
        self.assertEqual(set(histories), {"pso", "fixed", "decay", "scaled", "scaled_decay"})
        for scores in histories.values():
            self.assertEqual(scores.shape, (2, 1000))
            self.assertTrue(np.isfinite(scores).all())
            self.assertTrue((np.diff(scores, axis=1) <= 0).all())
        width = bench.ub - bench.lb
        for name, amplitude in (("pso", 0.0), ("fixed", 1 / width), ("scaled", 0.1)):
            cfg = DPSOConfig(40, 4, 1000, lb=bench.lb / width, ub=bench.ub / width, c3=amplitude)
            _, expected = dpso_run(cfg, lambda x: bench.fn(width * x), *jax.random.split(seeds[0]))
            np.testing.assert_allclose(histories[name][0, :3], expected[:3], rtol=1e-5)
        for constant, decay in (("fixed", "decay"), ("scaled", "scaled_decay")):
            np.testing.assert_array_equal(histories[constant][:, 0], histories[decay][:, 0])
            self.assertFalse(np.array_equal(histories[constant], histories[decay]))

    def test_checkpoint_comparisons_use_unrounded_medians_after_update(self):
        names = ("pso", "fixed", "decay", "scaled", "scaled_decay")
        histories = {name: np.full((3, 1000), 10.0) for name in names}
        histories["fixed"][2] = 100
        histories["fixed"][:, 99:] = np.array([9.999999, 8, 100])[:, None]
        histories["decay"][:, 999] = 7
        histories["scaled"][:, 100:] = 6
        histories["scaled_decay"][:, 999] = 8
        results = checkpoint_comparisons(histories)
        self.assertLess(results[100, "fixed", "pso"], 0)
        self.assertEqual(results[100, "scaled", "pso"], 0)
        self.assertGreater(results[100, "decay", "fixed"], 0)
        self.assertLess(results[1000, "decay", "fixed"], 0)
        self.assertLess(results[1000, "scaled_decay", "pso"], 0)
        self.assertGreater(results[1000, "scaled_decay", "scaled"], 0)
