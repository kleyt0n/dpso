import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import verify_sympy


class VerificationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.checkout = Path(temp.name)
        package = self.checkout / "sympy/utilities"
        package.mkdir(parents=True)
        (package.parent / "__init__.py").touch()
        (package / "__init__.py").touch()
        (package / "iterables.py").write_text("count = -1\n")
        self.command = [sys.executable, "-IB", "-c", verify_sympy.RUNNER]

    def check_mask(self, checks):
        module = 'count = 0\nprint("x" * 100000)\n'
        return [verify_sympy.run_check(self.command, self.checkout, module, check) for check in checks]

    def test_checks_start_fresh_and_ignore_candidate_output(self):
        checks = ["count += 1", "assert count == 0", "assert count == 7"]
        self.assertEqual(self.check_mask(checks), [False, False, True])
        self.assertEqual(self.check_mask(checks[::-1]), [True, False, False])

    def test_stdout_and_stderr_are_discarded(self):
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
            self.check_mask(["pass"])
        self.assertEqual(run.call_args.kwargs["stdout"], subprocess.DEVNULL)
        self.assertEqual(run.call_args.kwargs["stderr"], subprocess.DEVNULL)

    def test_baseline_requires_exact_failures(self):
        for mask in ([False] * 5, [True, True, False, False, False], [True] * 5):
            with self.subTest(mask=mask), self.assertRaises(RuntimeError):
                verify_sympy.check_baseline("18835", np.array(mask))
        verify_sympy.check_baseline("18835", np.array([True, False, False, False, False]))
        verify_sympy.check_baseline("20154", np.array([True, True, True, False, False]))

    def test_wrong_revision_and_dirty_files_are_rejected(self):
        revision = "516fa83e69caf1e68306cfc912a13f36c434d51c"
        with patch.object(subprocess, "check_output", return_value=b"wrong\n"):
            with self.assertRaises(RuntimeError):
                verify_sympy.check_checkout(self.checkout, "18835")
        for path in ("iterables.py", "tests/test_iterables.py"):
            with self.subTest(path=path):
                file = self.checkout / "sympy/utilities" / path
                file.parent.mkdir(exist_ok=True)
                file.write_bytes(b"modified")
                with patch.object(subprocess, "check_output", side_effect=[revision.encode(), b"original", b"original"]):
                    with self.assertRaises(RuntimeError):
                        verify_sympy.check_checkout(self.checkout, "18835")
                file.write_bytes(b"original")
