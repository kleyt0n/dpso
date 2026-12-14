from __future__ import annotations

import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np


MODULE = "sympy/utilities/iterables.py"
TEST_MODULE = "sympy/utilities/tests/test_iterables.py"
REVISIONS = {
    "18835": "516fa83e69caf1e68306cfc912a13f36c434d51c",
    "20154": "bdb49c4abfb35554a3c8ce761696ffff3bb837fe",
}
BASELINES = {
    "18835": [True, False, False, False, False],
    "20154": [True, True, True, False, False],
}

RUNNER = """
import importlib.util
import json
import resource
import sys
from importlib.machinery import SourceFileLoader

resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
source, check = json.load(sys.stdin)


class Candidate(SourceFileLoader):
    def find_spec(self, fullname, path, target=None):
        if fullname == self.name:
            return importlib.util.spec_from_file_location(fullname, self.path, loader=self)

    def get_code(self, fullname):
        return compile(source, self.path, "exec")


sys.path.insert(0, ".")
sys.meta_path.insert(0, Candidate("sympy.utilities.iterables", "sympy/utilities/iterables.py"))
from sympy.utilities import iterables

try:
    exec(check, vars(iterables).copy())
except BaseException:
    sys.exit(1)
"""


def check_checkout(checkout: Path, task: str) -> None:
    revision = REVISIONS[task]
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout)
        if head.decode().strip() != revision:
            raise RuntimeError(f"Expected SymPy revision {revision} for {task}")
        for path in (MODULE, TEST_MODULE):
            original = subprocess.check_output(["git", "cat-file", "blob", f"{revision}:{path}"], cwd=checkout)
            if (checkout / path).read_bytes() != original:
                raise RuntimeError(f"Expected pristine {path} for {task}")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Cannot verify SymPy checkout for {task}") from exc


def check_baseline(task: str, mask: np.ndarray) -> None:
    if not np.array_equal(mask, BASELINES[task]):
        raise RuntimeError(f"Unexpected baseline failures for {task}: {mask.tolist()}")


def run_check(command: list, checkout: Path, source: str, check: str) -> bool:
    try:
        result = subprocess.run(
            command,
            input=json.dumps([source, check]),
            cwd=checkout,
            env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"},
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=12,
        )
    except subprocess.TimeoutExpired:
        return True
    return result.returncode != 0


def verifier(checkout: Path, environment: Path, checks: list[str], task: str):
    check_checkout(checkout, task)
    checkout = checkout.resolve()
    environment = environment.resolve()
    python = environment / "bin/python"
    executable = python.resolve(strict=True)
    roots = (checkout, environment, executable.parent.parent)
    reads = " ".join(f"(subpath {json.dumps(str(root))})" for root in roots)
    profile = f"""
(version 1)
(deny default)
(import "system.sb")
(allow process-exec (literal {json.dumps(str(executable))}))
(allow sysctl-read)
(allow file-read-metadata)
(allow file-read* {reads} (subpath "/usr") (subpath "/System") (subpath "/Library")
    (subpath "/private/etc") (subpath "/dev") (subpath "/private/var/db"))
"""

    command = ["/usr/bin/sandbox-exec", "-p", profile, python, "-IB", "-c", RUNNER]

    @lru_cache(maxsize=64)
    def verify(source: str) -> np.ndarray:
        if not source:
            return np.ones(len(checks), dtype=bool)
        return np.array([run_check(command, checkout, source, check) for check in checks])

    check_baseline(task, verify((checkout / MODULE).read_text()))
    return verify
