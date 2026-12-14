import unittest

import numpy as np

from experiments.swe_lite import apply_response, repair


class EditTests(unittest.TestCase):
    def test_multiple_matching_lines_are_replaced(self):
        code = "def partitions(x):\n    yield x\n    yield x"
        reply = '{"yield x": "yield x.copy()"}'
        self.assertEqual(apply_response("partitions", code, reply).count("copy()"), 2)

    def test_rejects_invalid_proposals(self):
        for reply in ("plain text", "def other(): pass", "def uniq(x): pass\nprint(3)"):
            self.assertEqual(apply_response("uniq", "", reply), "")

    def test_accepts_single_function_in_markdown(self):
        code = "def uniq(x): return set(x)"
        reply = chr(96) * 3 + "python\n" + code + "\n" + chr(96) * 3
        self.assertEqual(apply_response("uniq", "", reply), code)

    def test_only_accepted_function_body_enters_patch(self):
        source = 'def uniq(seq):\n    "Keep this."\n    return list(seq)\n'
        seeds = []

        def model(prompt, seed):
            seeds.append(seed)
            return "def uniq(seq):\n    return list(dict.fromkeys(seq))"

        def verify(code):
            return np.array(["dict.fromkeys" not in code])

        patch = repair("18835", source, "remove duplicates", "learned", verify, model)
        self.assertEqual(seeds, list(range(42, 58)))
        self.assertIn('+    return list(dict.fromkeys(seq))', patch)
        self.assertIn('     "Keep this."', patch)
