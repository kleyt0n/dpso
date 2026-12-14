import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import swe_lite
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

    def test_one_line_replacement_is_verified_as_the_emitted_module(self):
        source = 'limit = 2\ndef uniq(seq):\n    "Keep this."\n    return seq\n'
        expected = source.replace("return seq", "return seq[:limit]")
        verified = []

        def verify(module):
            verified.append(module)
            return np.array(["[:limit]" not in module])

        patch = repair("18835", source, "limit", "learned", verify, lambda *_: "def uniq(seq): return seq[:limit]")
        applied = "".join(line[1:] for line in patch.splitlines(keepends=True)[3:] if line[0] in " +")
        self.assertEqual(applied, expected)
        self.assertIn(applied, verified)
        self.assertIn(source, verified)
        compile(applied, "iterables.py", "exec")

    def test_cli_emits_one_prediction_for_requested_policy(self):
        output = io.StringIO()
        with (
            patch.object(swe_lite, "verifier"),
            patch.object(swe_lite, "repair", return_value="patch") as run,
            patch.object(Path, "read_bytes", return_value=b"issue"),
            patch.object(Path, "read_text", return_value="source"),
            redirect_stdout(output),
        ):
            swe_lite.main(["18835", "repo", "issue", "env", "--policy", "uniform"])
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[3], "uniform")
        prediction = json.loads(output.getvalue())
        self.assertEqual(prediction["instance_id"], "sympy__sympy-18835")
        self.assertEqual(prediction["model_name_or_path"], "qwen2.5-coder-7b-uniform")
