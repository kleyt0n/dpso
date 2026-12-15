import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from experiments import refinement
from experiments.compare import read_scores
from experiments.multiswarm import compare, group_leaders, run, transformed, worth_continuing
from src.optimize import DPSOConfig
from src.optimize._dpso import dpso_step, evaluate_swarm
from src.optimize._pso import init_swarm
from src.utils._functions import MULTIMODAL_BENCHMARKS


class MultiSwarmTests(unittest.TestCase):
    def test_leaders_follow_group_records_and_preserve_global_best(self):
        config = DPSOConfig(4, 1, 8, lb=-1, ub=1)
        objective = lambda x: jnp.sum(x ** 2)
        state = init_swarm(config, objective, jax.random.key(1))
        points = jnp.array([[0.1], [0.2], [-0.4], [-0.3]])
        state = state._replace(positions=points, p_best=points, p_best_fit=points[:, 0] ** 2,
                               g_best=points[0], g_best_fit=objective(points[0]))
        leaders = group_leaders(state, 2)
        np.testing.assert_array_equal(leaders, points[jnp.array([0, 0, 3, 3])])
        result = dpso_step(state, jax.random.key(2), config, objective, leaders=leaders)
        np.testing.assert_array_equal(result.positions[jnp.array([0, 3])], points[jnp.array([0, 3])])
        np.testing.assert_array_equal(result.g_best, state.g_best)
        with self.assertRaises(ValueError):
            group_leaders(state, 3)

    def test_slowdown_compares_gains_over_equal_windows(self):
        self.assertTrue(worth_continuing(0.1, 1.0, 0.0))
        self.assertFalse(worth_continuing(0.1, 1.0, 0.5))
        self.assertFalse(worth_continuing(0.0, 0.0, 0.5))
        self.assertTrue(worth_continuing(0.6, 1.0, 0.5))

    def test_all_handoffs_charge_exact_budget(self):
        config = DPSOConfig(4, 2, 16, lb=0, ub=16, c3=0.1)

        def controlled_step(state, key, config, objective, leaders):
            count = state.velocities + 1
            points = (16 - count).at[:, 1].set(0)
            return evaluate_swarm(state, points, count, objective)

        for adaptive, plateau, expected in [(False, 0, 16), (True, 0, 24), (True, 10, 16), (True, 16, 8)]:
            calls = []

            def objective(x):
                jax.debug.callback(lambda point: calls.append(point), x, ordered=True)
                return jnp.where(x[1] == 0, jnp.maximum(16 - plateau, x[0]), 16)

            with patch("experiments.multiswarm.dpso_step", controlled_step):
                state, budget = run(config, objective, jax.random.key(2), True, adaptive)
                jax.effects_barrier()
            self.assertEqual(len(calls), 68)
            self.assertEqual(int(budget), expected)
            self.assertEqual(float(state.g_best_fit), min(max(16 - plateau, float(x[0])) for x in calls if x[1] == 0))

    def test_single_swarm_matches_fixed_refinement(self):
        seeds = jax.random.split(jax.random.key(42), 2)
        bench = MULTIMODAL_BENCHMARKS[0]
        expected = refinement.compare(bench, 2, seeds)[:, 3]
        np.testing.assert_allclose(compare(bench, 2, seeds)[:, 0], expected, atol=1e-5)

    def test_report_requires_every_transformed_setting(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scores.csv"
            rows = [f"Ackley,{d},{i},{d + i}\n" for d in (50, 30, 10) for i in range(30)]
            path.write_text("function,dimension,run,combined\n" + "".join(rows))
            scores = read_scores(path, ("combined",), ("Ackley",))
            np.testing.assert_array_equal(scores["combined"][:, 0], [10, 30, 50])
            with self.assertRaisesRegex(ValueError, "Expected"):
                read_scores(path, ("combined",), ("Ackley", "Pinter"))

    def test_transformed_minimum_and_rotation(self):
        bench = next(b for b in MULTIMODAL_BENCHMARKS if b.name == "Rastrigin")
        for dimension in (10, 30, 50):
            with np.errstate(all="raise"):
                rotated, shift, rotation = transformed(bench, dimension)
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(dimension), atol=1e-12)
            self.assertEqual(float(jnp.linalg.slogdet(rotation)[0]), 1.0)
            self.assertTrue(np.all((shift > bench.lb) & (shift < bench.ub)))
            self.assertAlmostEqual(float(rotated.fn(jnp.asarray(shift))), bench.f_opt, places=5)
