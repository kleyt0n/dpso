import unittest

import numpy as np

from experiments.allocation import Allocation


class AllocationTests(unittest.TestCase):
    def test_learns_incremental_success_by_context(self):
        learner = Allocation(1)
        context = np.array([[0, 0, 1, 1]])
        actions = np.array([[True, False, True, False]])
        learner.update(context, actions, np.array([[True, False, False, True]]))
        self.assertTrue((learner.advantage(context)[:, :2] > 0).all())
        self.assertTrue((learner.advantage(context)[:, 2:] < 0).all())

    def test_equal_budgets_and_independent_replicates(self):
        learner = Allocation(2)
        context = np.array([[0, 0, 1, 1]] * 2)
        actions = np.array([[True, False, True, False]] * 2)
        learner.update(context, actions, np.array([[True, False, False, True], [False, True, True, False]]))
        rng = np.random.default_rng(7)
        for mode in ('learned', 'uniform', 'shuffled'):
            selected = learner.select(context, mode, rng)
            np.testing.assert_array_equal(selected.sum(axis=1), [2, 2])
        self.assertFalse(np.any(learner.advantage(context)[0] == learner.advantage(context)[1]))

    def test_learner_assigns_the_more_promising_group(self):
        learner = Allocation(1)
        context = np.array([[0, 0, 1, 1]])
        selected = np.array([[True, False, True, False]])
        learner.update(context, selected, np.array([[False, True, True, False]]))
        exploratory = learner.select(context, "learned", np.random.default_rng(42))
        uniform = learner.select(context, "uniform", np.random.default_rng(42))
        np.testing.assert_array_equal(exploratory, uniform)
        actions = learner.select(context, "learned", np.random.default_rng(7))
        np.testing.assert_array_equal(actions, [[False, False, True, True]])
