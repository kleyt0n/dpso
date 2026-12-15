import unittest

import jax
import jax.numpy as jnp
import numpy as np

from experiments.cec import archive_id, checkpoint
from experiments.de_dpso import differential_step, solve
from src.optimize import DPSOConfig
from src.optimize._pso import init_swarm


class CECTests(unittest.TestCase):
    def test_archive_omits_f2_and_samples_every_300_calls(self):
        rows = np.arange(1000, 0, -1)[:, None] * np.ones((1, 25))
        for budget, expected in [(39900, 868), (300000, 1)]:
            self.assertEqual(archive_id(4), 3)
            values = checkpoint(budget, rows)
            np.testing.assert_array_equal(values, np.full(25, expected))
        for bad in (40040, 0, 300300):
            with self.assertRaises(ValueError):
                checkpoint(bad, rows)
        for bad in (rows[:, :24], rows[::-1], rows * np.nan):
            with self.assertRaises(ValueError):
                checkpoint(39900, bad)

    def test_charges_exact_budget_and_preserves_best(self):
        seen = []

        def objective(x):
            jax.debug.callback(lambda p: seen.append(p), x, ordered=True)
            return jnp.sum(x ** 2)

        point, best = solve(objective, jax.random.key(9), 618)
        jax.effects_barrier()
        self.assertEqual(len(seen), 618)
        self.assertAlmostEqual(float(best), float(point @ point), delta=0.05)
        self.assertTrue(np.all(np.abs(seen) <= 100))
        self.assertAlmostEqual(float(best), min(float(x @ x) for x in seen), delta=0.05)

    def test_hybrid_uses_greedy_record_replacement_and_resets_momentum(self):
        cfg = DPSOConfig(10, 3, 8, lb=-0.5, ub=0.5)
        objective = lambda x: jnp.sum(x ** 2)
        state = init_swarm(cfg, objective, jax.random.key(4))
        state = state._replace(velocities=jnp.ones_like(state.positions))
        result = differential_step(state, jax.random.key(12), cfg, objective)
        won = result.p_best_fit < state.p_best_fit
        self.assertTrue(won.any() and (~won).any())
        self.assertTrue(jnp.all(result.p_best_fit <= state.p_best_fit))
        np.testing.assert_array_equal(result.positions[won], result.p_best[won])
        np.testing.assert_array_equal(result.positions[~won], state.positions[~won])
        np.testing.assert_array_equal(result.velocities[won], 0.)
        np.testing.assert_array_equal(result.velocities[~won], 1.)
        self.assertEqual(result.g_best_fit, result.p_best_fit.min())

    def test_hybrid_replaces_swarm_calls_instead_of_adding_them(self):
        seen = []

        def objective(x):
            jax.debug.callback(lambda p: seen.append(p), x, ordered=True)
            return jnp.sum(x ** 2)

        point, best = solve(objective, jax.random.key(9), 618, hybrid=True)
        jax.effects_barrier()
        self.assertEqual(len(seen), 618)
        self.assertAlmostEqual(float(best), float(point @ point), delta=0.05)
        self.assertTrue(np.all(np.abs(seen) <= 100))
        self.assertAlmostEqual(float(best), min(float(x @ x) for x in seen), delta=0.05)

    def test_six_digit_medians_and_complete_replicates(self):
        from experiments.competition import median_error
        self.assertEqual(median_error([1e-10, 1e-8, 1]), 0.0)
        self.assertEqual(median_error([385.691317, 387.691317]), 386.691)
        for invalid in ([0.1, np.inf], [1, np.nan], [-2.0], []):
            with self.assertRaises(ValueError):
                median_error(invalid)

    def test_native_rde_uses_actual_function_and_skips_padding(self):
        from unittest.mock import patch
        from pathlib import Path
        from experiments.cec import rde_short

        trace = "".join(f"{300 * i} {1000 - i if i <= 133 else 0}\n" for i in range(1, 1001))
        with patch("experiments.cec.subprocess.check_output", return_value=trace) as invoke:
            score = rde_short(Path("data"), 4, 0)
        self.assertEqual(score, 867)
        self.assertEqual(invoke.call_args.args[0][1:4], ["4", "20263602", "39900"])
