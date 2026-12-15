import unittest

from experiments.bbob import bracket


class BBOBTests(unittest.TestCase):
    def test_intermediate_incumbent_uses_both_neighboring_checkpoints(self):
        self.assertEqual(bracket([(1, 8), (39810, 5), (44668, 3)]), (3, 5))
        self.assertEqual(bracket([(1, 8), (40040, 4), (44668, 3)]), (4, 4))

    def test_only_solved_traces_can_stop_early(self):
        self.assertEqual(bracket([(1, 8), (100, 1e-9)]), (0, 0))
        with self.assertRaises(ValueError):
            bracket([(1, 8), (100, 1)])

    def test_interval_comparison_distinguishes_ties_from_unresolved_results(self):
        from experiments.competition import interval_counts
        self.assertEqual(interval_counts([1, 2, 5, 3], [2, 2, 2, 2], [4, 2, 4, 4]), (1, 1, 1, 1))

    def test_held_out_instances_are_disjoint_and_replicated(self):
        from experiments.bbob import instances
        self.assertEqual(list(instances(False)), [1, 2, 3, 4, 5])
        self.assertEqual(list(instances(True)), [6, 7, 8, 9, 10])

    def test_sign_test_counts_each_family_once_and_excludes_split_votes(self):
        from experiments.competition import family_test
        self.assertEqual(family_test([1, 1, 2, 1, 1, 1], [2, 2, 1, 2, 1, 2]), (2, 1, 0, .5))
        self.assertEqual(family_test([1, 2], [2, 1]), (0, 1, 0, 1.))
