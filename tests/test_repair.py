import unittest

import numpy as np

from experiments.repair import search


class RepairTests(unittest.TestCase):
    def test_same_budget_and_leader_frozen_within_round(self):
        for policy in ("learned", "uniform", "shuffled"):
            calls = []

            def propose(step, agent, current, leader, failed, alternative):
                calls.append((leader, alternative))
                return "fixed" if step == 0 and agent == 0 else "broken"

            def verify(candidate):
                return np.array([candidate != "fixed"])

            self.assertEqual(search("initial", propose, verify, policy), "fixed")
            self.assertEqual(len(calls), 16)
            self.assertEqual([leader for leader, _ in calls], ["initial"] * 4 + ["fixed"] * 12)
            self.assertEqual(sum(alt for _, alt in calls), 8)
