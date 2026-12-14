from __future__ import annotations

import argparse
import ast
import json
import re
import urllib.request
from difflib import unified_diff
from pathlib import Path

from experiments.repair import search
from experiments.verify_sympy import verifier


MODULE = "sympy/utilities/iterables.py"
TASKS = {"18835": "uniq", "20154": "partitions"}
CHECKS = {
    "uniq": [
        "def run():\n    x=list('THISTLE')\n    try:\n        for item in uniq(x): x.remove(item)\n    except RuntimeError: return\n    raise AssertionError\nrun()",
        "assert list(uniq(iter([1,1,2])))==[1,2]",
        "assert list(uniq([[1],[2],[1]]))==[[1],[2]]",
        "assert list(uniq('abcabc'))==list('abc')",
        "from sympy.utilities.tests.test_iterables import test_uniq\ntest_uniq()",
    ],
    "partitions": [
        "assert list(partitions(4))==[p.copy() for p in partitions(4)]",
        "assert list(partitions(6,k=2,size=True))==[(k,p.copy()) for k,p in partitions(6,k=2,size=True)]",
        "assert len({id(v) for v in list(partitions(5))})==7",
        "assert list(partitions(0))==[{}]",
        "from sympy.utilities.tests.test_iterables import test_partitions\ntest_partitions()",
    ],
}


def generate(prompt: str, seed: int) -> str:
    payload = {
        "model": "qwen2.5-coder:7b",
        "prompt": prompt,
        "stream": False,
        "options": {"seed": seed, "temperature": 0.6, "num_predict": 320, "num_ctx": 4096},
    }
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)["response"]


def apply_response(name: str, current: str, reply: str) -> str:
    try:
        if name == "partitions":
            edits = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])
            candidate = current
            for before, after in edits.items():
                if not before or before not in current:
                    return ""
                candidate = candidate.replace(before, after)
        else:
            blocks = re.findall(r"[\x60]{3}(?:python|py)?\s*(.*?)\x60{3}", reply, re.S)
            candidate = (blocks or [reply])[0].strip()
        body = ast.parse(candidate).body
    except (TypeError, ValueError, SyntaxError, AttributeError):
        return ""
    if len(body) == 1 and isinstance(body[0], ast.FunctionDef) and body[0].name == name:
        return candidate
    return ""


def repair(task: str, source: str, issue: str, policy: str, verify, model=generate) -> str:
    name = TASKS[task]
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = source.splitlines()
    start = node.body[0].end_lineno
    original = "\n".join([lines[node.lineno - 1], *lines[start:node.end_lineno]])

    def propose(step, agent, current, leader, mask, alternative):
        failed = [check for check, error in zip(CHECKS[name], mask) if error]
        action = "Refine the leading solution while preserving its passing behavior.\nLeader:\n" + leader
        if alternative:
            action = "Use an independent approach. Rethink the cause."
        prefix = f"Fix this SymPy issue in {MODULE}. {issue}\n"
        if name == "partitions":
            prompt = (
                f"{prefix}Your current function:\n{current}\nFailing reproduction checks: {failed}\n{action}\n"
                "Return ONLY a JSON dictionary mapping existing exact Python line fragments to their replacements. "
                "Replacements will apply to ALL matching lines of your current function. "
                "Preserve its signature, indentation and algorithm. Avoid overlapping edits. No explanation."
            )
        else:
            if alternative:
                action = "Use an independent approach. Rethink the cause and propose a distinct solution."
            prompt = (
                f"{prefix}Original function:\n{original}\nYour current function:\n{current}\n"
                f"Failing reproduction checks: {failed}\n{action}\n"
                "Output ONLY a complete replacement Python function with the identical signature in a single "
                "python code block. No docstring or comments. Keep the existing algorithm where possible. "
                "Preserve existing behavior for other inputs. The module already defines the required imports."
            )
        return apply_response(name, current, model(prompt, 42 + 4 * step + agent))

    best = search(original, propose, verify, policy)
    if best == original:
        return ""
    replacement = best.splitlines()
    updated = lines[:node.lineno - 1] + replacement[:1] + lines[node.lineno:start]
    updated += replacement[1:] + lines[node.end_lineno:]
    return "".join(unified_diff(
        source.splitlines(keepends=True), [line + "\n" for line in updated], f"a/{MODULE}", f"b/{MODULE}"
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("issue", type=Path)
    parser.add_argument("environment", type=Path)
    args = parser.parse_args()
    checks = CHECKS[TASKS[args.task]]
    verify = verifier(args.checkout, args.environment, checks)
    source = (args.checkout / MODULE).read_text()
    issue = args.issue.read_bytes().decode()
    for mode in ("learned", "uniform", "shuffled"):
        patch = repair(args.task, source, issue, mode, verify)
        print(json.dumps({
            "instance_id": "sympy__sympy-" + args.task,
            "model_patch": patch,
            "model_name_or_path": "qwen2.5-coder-7b-" + mode,
        }))
