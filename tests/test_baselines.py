import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

import main
from experiments import baselines, continuous, factorial, refinement
from experiments.compare import compare_medians, read_scores
from experiments.baselines import cma_es, differential_evolution, donors, random_search
from src.utils._functions import BENCHMARKS, MULTIMODAL_BENCHMARKS


class BaselineTests(unittest.TestCase):
    def test_suite_uses_every_multimodal_function(self):
        expected = tuple(b for b in BENCHMARKS if b.group == "multimodal")
        self.assertEqual(MULTIMODAL_BENCHMARKS, expected)
        self.assertEqual(len(expected), 20)

    def test_donors_exclude_target_and_each_other(self):
        indices = donors(jax.random.key(3), 40)
        for i, row in enumerate(np.asarray(indices)):
            self.assertEqual(len({i, *row}), 4)

    def test_reflection_preserves_interior_precision(self):
        points = jnp.array([0.0, jnp.nextafter(0.5, 0.0), 0.5, 1.0])
        np.testing.assert_array_equal(baselines.reflect(points), points)

    def test_reflection_in_shifted_box(self):
        points = jnp.array([-2.5, -0.75, -1e-20, 0.0, 1e-20, 0.75, 2.5])
        expected = jnp.array([-0.5, -0.25, -1e-20, 0.0, 1e-20, 0.25, 0.5])
        np.testing.assert_array_equal(baselines.reflect(points, -0.5, 0.5), expected)

    def test_baselines_use_swarm_coordinates(self):
        bench = MULTIMODAL_BENCHMARKS[0]
        width = bench.ub - bench.lb

        def probe(score, dimension, seed, batches, lb=0.0, ub=1.0):
            self.assertEqual((lb, ub), (bench.lb / width, bench.ub / width))
            return score(jnp.full((1, dimension), 0.25))[0]

        with patch.object(baselines, "random_search", probe), patch.object(baselines, "BATCHES", 2):
            scores = baselines.compare(bench, 3, jax.random.split(jax.random.key(3), 1))
        np.testing.assert_allclose(scores[0, 0], bench.fn(jnp.full(3, width * 0.25)), rtol=1e-6)

    def test_identical_cma_parents_preserve_mean(self):
        batches = []

        def score(points):
            batches.append(np.asarray(points))
            return jnp.zeros(points.shape[0])

        with jax.disable_jit(), patch.object(jax.random, "normal", return_value=jnp.zeros((40, 10))):
            cma_es(score, 10, jax.random.key(3), 2)
        np.testing.assert_array_equal(batches[1], batches[0])

    def test_budget_bounds_and_best_observed_score(self):
        for search in (random_search, differential_evolution, cma_es):
            with self.subTest(search=search.__name__), jax.disable_jit():
                samples = []

                def score(x):
                    samples.extend(np.asarray(x))
                    return jnp.sum((x - 0.2) ** 2, axis=1)

                best = search(score, 4, jax.random.key(3), 5)
                self.assertEqual(len(samples), 200)
                points = np.asarray(samples)
                self.assertTrue(np.all((points >= 0) & (points <= 1)))
                self.assertAlmostEqual(float(best), np.sum((points - 0.2) ** 2, axis=1).min(), places=6)

    def test_all_sweeps_select_the_same_multimodal_suite(self):
        for runner in (main, continuous, factorial, refinement):
            with self.subTest(runner=runner.__name__):
                self.assertEqual(runner.BENCHMARKS, MULTIMODAL_BENCHMARKS)

    def test_comparison_counts_median_wins_and_ties(self):
        a = np.array([[1.0, 4.0, 1.0], [5.0, 5.0, 7.0], [0.0, 0.0, 100.0]])
        b = np.array([[1.0, 1.0, 3.0], [3.0, 3.0, 6.0], [2.0, 2.0, 2.0]])
        self.assertEqual(compare_medians(a, b), (1, 1, 1))

    def test_near_ties_are_reported_separately(self):
        a = np.array([[1e-15], [1000.00000001]])
        b = np.array([[0.0], [1000.0]])
        self.assertEqual(compare_medians(a, b), (0, 0, 2))
        self.assertEqual(compare_medians(a, b, tolerance=1e-10), (0, 2, 0))

    def test_comparison_rejects_missing_and_duplicate_runs(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scores.csv"
            header = "function,dimension,run,de\n"
            row = "Ackley,10,0,1.0\n"
            for copies, message in ((1, "Expected"), (2, "Duplicate")):
                path.write_text(header + row * copies)
                with self.assertRaisesRegex(ValueError, message):
                    read_scores(path, ("de",))
