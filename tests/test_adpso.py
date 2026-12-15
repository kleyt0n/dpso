import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.optimize import ADPSOConfig, adpso_run, dpso_run
from src.optimize._adpso import redundancy, update_bandit
from src.optimize._pso import init_swarm


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.keys = jax.random.split(jax.random.key(7))

    def test_no_stagnation_reproduces_pso(self):
        cfg = ADPSOConfig(12, 4, 12, patience=12, c3=0)
        objective = lambda x: jnp.sum(x ** 2)
        state, history = adpso_run(cfg, objective, *self.keys)
        reference, expected = dpso_run(cfg, objective, *self.keys)
        np.testing.assert_allclose(history, expected)
        np.testing.assert_allclose(state.positions, reference.positions)

    def test_restart_uses_distinct_selection_and_proposal_draws(self):
        cfg = ADPSOConfig(24, 3, 2, patience=1, exploration=1.0, beta=1e6)
        state, _ = adpso_run(cfg, lambda x: jnp.array(1.0), *self.keys)
        last_step = jax.random.split(self.keys[1], cfg.max_iters)[-1]
        keys = jax.random.split(last_step, 10)
        actions = jax.random.randint(keys[8], (24,), 0, 5)
        slots = jax.random.randint(keys[5], (24,), 0, 3)
        resets = jax.random.uniform(keys[6], (24, 1), minval=cfg.lb, maxval=cfg.ub)
        rows = jnp.where(actions == 4)[0]
        self.assertGreater(rows.size, 0)
        np.testing.assert_allclose(state.positions[rows, slots[rows]], resets[rows, 0], atol=1e-6)
        np.testing.assert_array_equal(state.velocities[rows, slots[rows]], 0)

    def test_stalled_swarm_explores_without_losing_incumbent(self):
        cfg = ADPSOConfig(12, 3, 20, lb=3.0, ub=4.0, patience=2, c3=0)
        objective = lambda x: jnp.array(1.0)
        state, history = adpso_run(cfg, objective, *self.keys)
        reference, _ = dpso_run(cfg, objective, *self.keys)
        np.testing.assert_array_equal(state.g_best, reference.g_best)
        np.testing.assert_array_equal(history, np.ones(20))
        self.assertFalse(np.allclose(state.positions, reference.positions))
        self.assertTrue(np.all((state.positions >= 3) & (state.positions <= 4)))
        self.assertLessEqual(float(jnp.max(jnp.abs(state.velocities))), cfg.effective_v_max + 1e-6)

    def test_only_active_particles_teach_the_bandit(self):
        trials, wins = update_bandit(
            jnp.zeros(5), jnp.zeros(5), jnp.array([0, 1, 1, 2]),
            jnp.array([False, True, True, True]), jnp.array([True, True, False, False])
        )
        np.testing.assert_array_equal(trials, [0, 2, 1, 0, 0])
        np.testing.assert_array_equal(wins, [0, 1, 0, 0, 0])

    def test_repeatable_history_and_consistent_scores(self):
        cfg = ADPSOConfig(10, 5, 40, patience=2)
        objective = lambda x: jnp.sum((x - 0.25) ** 2)
        state, history = adpso_run(cfg, objective, *self.keys)
        _, repeated = adpso_run(cfg, objective, *self.keys)
        np.testing.assert_array_equal(history, repeated)
        self.assertTrue(np.all(np.diff(history) <= 0))
        np.testing.assert_allclose(jax.vmap(objective)(state.p_best), state.p_best_fit, rtol=1e-6)
        np.testing.assert_allclose(state.g_best_fit, history[-1])

    def test_invalid_selection_settings(self):
        for options in ({"patience": 0}, {"exploration": -0.1}, {"exploration": 1.1}):
            with self.assertRaises(ValueError):
                ADPSOConfig(10, 5, 40, **options)

    def test_redundancy_uses_global_and_adjacent_records(self):
        state = init_swarm(ADPSOConfig(4, 1, 1), jnp.sum, self.keys[0])
        state = state._replace(p_best=jnp.array([[0.0], [0.0], [1.0], [0.0]]), g_best=jnp.zeros(1))
        np.testing.assert_allclose(redundancy(state, 0.01), [1, 2 / 3, 0, 2 / 3])
