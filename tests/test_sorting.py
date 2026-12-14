import unittest
from itertools import combinations, product

import numpy as np

from experiments.sorting import failures, run


class SortingTests(unittest.TestCase):
    def test_failure_mask_matches_execution(self):
        programs = np.array([[[0, 2, 0], [0, 0, 0], [2, 1, 2]]])
        pairs = list(combinations(range(3), 2))
        expected = []
        for program in programs[0]:
            mask = 0
            for bits in product([0, 1], repeat=3):
                values = list(bits)
                for op in program:
                    i, j = pairs[op]
                    values[i], values[j] = sorted([values[i], values[j]])
                if values != sorted(values):
                    mask |= 1 << sum(bit << i for i, bit in enumerate(bits))
            expected.append(mask)
        np.testing.assert_array_equal(failures(programs, 3), [expected])

    def test_deterministic_and_paired(self):
        scores = run(5, 9, 'learned', runs=12, rounds=8)
        np.testing.assert_array_equal(scores, run(5, 9, 'learned', runs=12, rounds=8))
        control = run(5, 9, 'uniform', runs=12, rounds=8)
        np.testing.assert_array_equal(scores[0], control[0])
        self.assertEqual(scores.shape, (9, 12))
        self.assertTrue((scores[1:] <= scores[:-1]).all())
