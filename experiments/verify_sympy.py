from __future__ import annotations

import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np


RUNNER = """
import json
import resource
import sys

resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
sys.path.insert(0, ".")
from sympy.utilities import iterables

code, checks = json.load(sys.stdin)
exec(code, iterables.__dict__)
failures = []
for check in checks:
    try:
        exec(check, iterables.__dict__)
    except BaseException:
        failures.append(True)
    else:
        failures.append(False)
print(json.dumps(failures))
"""


def verifier(checkout: Path, environment: Path, checks: list[str]):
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

    @lru_cache(maxsize=64)
    def verify(code: str) -> np.ndarray:
        failed = np.ones(len(checks), dtype=bool)
        if not code:
            return failed
        try:
            result = subprocess.run(
                ["/usr/bin/sandbox-exec", "-p", profile, python, "-IB", "-c", RUNNER],
                input=json.dumps([code, checks]),
                cwd=checkout,
                env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"},
                text=True,
                capture_output=True,
                timeout=12,
                check=True,
            )
            mask = np.asarray(json.loads(result.stdout))
        except (subprocess.SubprocessError, ValueError):
            return failed
        return mask if mask.dtype == bool and mask.shape == failed.shape else failed

    if verify("pass").all():
        raise RuntimeError("SymPy verification failed on the original checkout")
    return verify
