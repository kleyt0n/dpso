import unittest

import numpy as np

from experiments.adaptive_de import METHODS, donors, learn, solve, repulsion


class AdaptiveDETests(unittest.TestCase):
    def test_drains_partial_generation_and_retains_best_for_each_run(self):
        for method in METHODS:
            evaluated = []
            history = []

            def sphere(points):
                evaluated.append(points.copy())
                return (points ** 2).sum(axis=-1)

            point, value = solve(sphere, 9, 751, 3, 10., 2, method, history=history)
            points = np.concatenate(evaluated, axis=1)
            self.assertEqual(points.shape, (2, 751, 3))
            self.assertTrue(np.all(np.abs(points) <= 5))
            np.testing.assert_allclose(value, (point ** 2).sum(axis=1))
            np.testing.assert_allclose(value, (points ** 2).sum(axis=-1).min(axis=1))
            self.assertEqual(history[-1][0], 751)
            self.assertLess(history[-1][1], history[0][1])
            self.assertTrue(np.all(np.diff([row[2] for row in history], axis=0) <= 0))

    def test_history_uses_gain_weighted_lehmer_means_and_skips_empty_runs(self):
        memory = np.full((2, 6, 2), .5)
        slot = np.array([5, 0])
        learn(memory, slot, np.array([[1., 3., 0.], [0., 0., 0.]]),
              np.array([[.2, .6, .9], [.8, .8, .8]]), np.zeros((2, 3)))
        np.testing.assert_allclose(memory[0, 5], [.56, 0.])
        np.testing.assert_array_equal(memory[1], .5)
        np.testing.assert_array_equal(slot, [0, 0])

    def test_donors_exclude_target_and_each_other_and_use_only_live_archive(self):
        rng = np.random.default_rng(3)
        size = np.arange(7)
        a, b = donors(rng, 6, size)
        self.assertTrue(np.all((a != np.arange(6)) & (b != np.arange(6)) & (a != b)))
        self.assertTrue(np.all((a >= 0) & (a < 6) & (b >= 0) & (b < 6 + size[:, None])))
        self.assertTrue(np.any(b >= 6))

    def test_repulsion_requires_stagnation_and_fades_with_budget(self):
        x = np.array([[.1, 0.], [.1, 0.], [.1, 0.]])
        p = x.copy()
        p[2] *= 4
        args = x, p, np.zeros_like(p), np.array([9, 10, 10]), np.ones((3, 1))
        kick = repulsion(*args, 0.)
        np.testing.assert_array_equal(kick[0], 0.)
        self.assertGreater(kick[1, 0], kick[2, 0])
        self.assertGreater(kick[2, 0], 0)
        np.testing.assert_allclose(repulsion(*args, .5), kick / 4)

    def test_controls_share_initialization_and_stay_matched_until_stagnation(self):
        traces = []
        for method in METHODS:
            seen = []

            def flat(points):
                seen.append(points.copy())
                return np.ones(points.shape[:-1])

            solve(flat, 4, 1200, 3, 10., 2, method)
            traces.append(seen)
        for trace in traces[1:]:
            np.testing.assert_array_equal(traces[0][0], trace[0])
        for a, b in zip(traces[1][:11], traces[2][:11]):
            np.testing.assert_array_equal(a, b)
        self.assertTrue(any(np.any(a != b) for a, b in zip(traces[1], traces[2])))

    def test_archive_retains_only_replaced_parents_and_obeys_capacity(self):
        from experiments.adaptive_de import update_archive
        p = np.arange(8).reshape(2, 4, 1)
        archive = p + 10
        won = np.array([[True, False, False, True], [True] * 4])
        result, sizes = update_archive(np.random.default_rng(0), archive, np.array([1, 3]), p, won)
        np.testing.assert_array_equal(sizes, [3, 4])
        self.assertEqual(set(result[0, :3, 0]), {0, 3, 10})
        self.assertEqual(len(set(result[1, :, 0])), 4)
        self.assertNotIn(17, result[1])

    def test_operator_learning_only_counts_evaluated_trials(self):
        from experiments.adaptive_de import update_rates
        rates = np.full((2, 2), .5)
        swarm = np.array([[True, False], [False, False]])
        won = np.array([[False, True], [False, False]])
        update_rates(rates, swarm, won)
        np.testing.assert_allclose(rates, [[.55, .45], [.45, .5]])

    def test_cec_saves_per_run_history_at_actual_call_counts(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from experiments.cec import sweep
        with TemporaryDirectory() as tmp, patch("experiments.cec.evaluator") as evaluator, patch("builtins.print"):
            evaluator.return_value = lambda f, x: (x ** 2).sum(axis=-1)
            sweep(Path(tmp), [4], 981, "ade", history_dir=Path(tmp))
            calls, size, *errors = np.load(Path(tmp) / "ade-981-4.npy").T
            self.assertEqual(len(errors), 25)
            self.assertEqual((calls[0], calls[-1]), (360, 981))
            self.assertTrue(np.all(np.diff(size) <= 0))
            self.assertTrue(np.all(np.diff(errors) <= 0))
