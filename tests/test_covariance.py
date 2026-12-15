import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

from experiments.covariance import METHODS, geometry, report, run
from experiments.multiswarm import HOLDOUT
from experiments.refinement import refine
from src.optimize import DPSOConfig
from src.optimize._dpso import compute_v_mod


class CovarianceTests(unittest.TestCase):
    def test_collapsed_and_rank_deficient_records(self):
        identity = jnp.eye(5)
        records = jnp.ones((3, 5))
        shape, whitening, axes = geometry(identity, records)
        np.testing.assert_allclose(shape, identity)
        np.testing.assert_allclose(whitening @ whitening.T, identity)
        np.testing.assert_allclose(axes @ axes.T, identity)
        records = records.at[0, 0].set(2)
        shape, whitening, axes = geometry(shape, records)
        np.testing.assert_allclose(jnp.trace(shape), 5)
        np.testing.assert_allclose(whitening @ whitening.T, jnp.linalg.inv(shape), atol=1e-6)
        self.assertGreaterEqual(float(jnp.linalg.eigvalsh(shape).min()), 0.5)
        self.assertAlmostEqual(abs(float(axes[0, 0])), 1.0)

    def test_gate_is_rotation_invariant_and_favors_high_variance_direction(self):
        records = jnp.array([[1., 0.], [-1., 0.], [0., 0.]])
        rotation = jnp.array([[0.6, -0.8], [0.8, 0.6]])

        def modulation(transform):
            _, whitening, _ = geometry(jnp.eye(2), records @ transform)
            return compute_v_mod(transform, transform, jnp.zeros(2), 1., 1.,
                                 jnp.ones((2, 1)), whitening=whitening)

        base = modulation(jnp.eye(2))
        self.assertGreater(base[0, 0], base[1, 1])
        np.testing.assert_allclose(modulation(rotation), base @ rotation, atol=1e-6)

    def test_rotated_parabolic_proposal_uses_original_coordinates(self):
        axes = jnp.array([[0.6, 0.8], [-0.8, 0.6]])
        target = jnp.array([0.32, 0.46])
        objective = lambda x: jnp.sum(jnp.array([1., 20.]) * (axes @ (x - target)) ** 2)
        start = jnp.array([0.3, 0.5])
        point, score = refine(start, objective(start), objective, 0., 1., 5, axes=axes)
        np.testing.assert_allclose(point, target, atol=1e-6)
        self.assertAlmostEqual(float(score), 0.)

    def test_clipped_rotated_probes_are_excluded_from_interpolation(self):
        axes = jnp.array([[0.6, 0.8], [-0.8, 0.6]])
        start = jnp.array([0.5, 0.99])
        target = jnp.array([0.51, 0.99])
        objective = lambda x: jnp.sum((x - target) ** 2)
        point, _ = refine(start, objective(start), objective, 0., 1., 5, axes=axes)
        np.testing.assert_array_equal(point, start)
        target = jnp.array([0.52, 0.99])
        point, _ = refine(start, objective(start), objective, 0., 1., 5, axes=axes)
        np.testing.assert_allclose(point, [0.53, 1.])

    def test_one_hybrid_charges_initialization_swarm_and_remainder(self):
        seen = []

        def objective(x):
            jax.debug.callback(lambda p: seen.append(p), x, ordered=True)
            return jnp.sum(x ** 2)

        config = DPSOConfig(4, 3, 8, lb=-0.5, ub=0.5, c3=0.1)
        point, score = run(config, objective, jax.random.key(5))
        jax.effects_barrier()
        self.assertEqual(len(seen), 36)
        self.assertTrue(np.all(np.abs(seen) <= 0.5))
        self.assertAlmostEqual(float(score), min(float(x @ x) for x in seen), places=6)
        self.assertAlmostEqual(float(score), float(point @ point), places=6)

    def test_transformed_report_compares_each_method_with_its_shifted_control(self):
        with TemporaryDirectory() as folder:
            keys = [f"{name},{d},{i}" for name in HOLDOUT for d in (10, 30, 50) for i in range(30)]
            for filename, methods, value in (
                ("covariance_shifted.csv", METHODS, 1.0),
                ("covariance_transformed.csv", METHODS, 1.0 + 1e-12),
                ("transformed.csv", ("de", "cma_es"), 2.0),
            ):
                header = "function,dimension,run," + ",".join(methods)
                rows = [key + f",{value}" * len(methods) for key in keys]
                (Path(folder) / filename).write_text("\n".join([header, *rows]))
            output = io.StringIO()
            with redirect_stdout(output):
                report(Path(folder), "transformed")
            for method in METHODS:
                self.assertIn(f"{method},shifted_{method},0,0,15,0,15,0", output.getvalue().splitlines())
