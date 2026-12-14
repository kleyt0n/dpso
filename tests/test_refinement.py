import unittest

import jax.numpy as jnp
import numpy as np

from experiments.refinement import refine


class RefinementTests(unittest.TestCase):
    def test_one_round_finds_shifted_quadratic_minimum(self):
        target = jnp.array([0.31, 0.48])
        objective = lambda x: jnp.sum(jnp.array([2.0, 3.0]) * (x - target) ** 2)
        start = jnp.array([0.3, 0.5])
        point, score = refine(start, objective(start), objective, 0.0, 1.0, 5)
        np.testing.assert_allclose(point, target, atol=1e-6)
        np.testing.assert_allclose(score, objective(point), atol=1e-12)

    def test_partial_round_uses_only_budgeted_probes(self):
        objective = lambda x: -x[1]
        start = jnp.array([0.3, 0.5])
        for budget in (0, 1):
            point, score = refine(start, objective(start), objective, 0.0, 1.0, budget)
            np.testing.assert_array_equal(point, start)
            self.assertEqual(score, objective(start))
        point, score = refine(start, objective(start), objective, 0.0, 1.0, 2)
        self.assertLess(score, objective(start))
        self.assertEqual(score, objective(point))

    def test_boundary_and_flat_coordinates(self):
        objective = lambda x: jnp.where(jnp.all((x >= -1) & (x <= 0)), x[0], -10.0)
        start = jnp.array([-0.99, 0.0])
        point, score = refine(start, objective(start), objective, -1.0, 0.0, 17)
        np.testing.assert_array_equal(point, [-1, 0])
        self.assertEqual(score, -1.0)
