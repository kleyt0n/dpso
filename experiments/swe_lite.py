from __future__ import annotations

import argparse
import ast
import json
import re
import urllib.request
from difflib import unified_diff
from pathlib import Path

from experiments.repair import search
from experiments.verify_sympy import MODULE, verifier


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
    lines = source.splitlines(keepends=True)
    doc = node.body[0] if ast.get_docstring(node) is not None else None
    original_lines = lines[node.lineno - 1:node.end_lineno]
    if doc:
        original_lines = lines[node.lineno - 1:doc.lineno - 1] + lines[doc.end_lineno:node.end_lineno]
    original = "".join(original_lines).rstrip("\n")

    def patched_module(candidate):
        if not candidate or candidate == original:
            return source if candidate else ""
        if doc:
            function = ast.parse(candidate).body[0]
            if ast.get_docstring(function) is not None:
                function.body[0] = doc
                candidate = ast.unparse(function)
            else:
                first = function.body[0]
                replacement = candidate.splitlines()
                if replacement[first.lineno - 1][:first.col_offset].strip():
                    replacement = ast.unparse(function).splitlines()
                    first = ast.parse("\n".join(replacement)).body[0].body[0]
                replacement.insert(first.lineno - 1, " " * first.col_offset + ast.get_source_segment(source, doc))
                candidate = "\n".join(replacement)
        return "".join(lines[:node.lineno - 1] + [candidate + "\n"] + lines[node.end_lineno:])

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

    def evaluate(candidate):
        return verify(patched_module(candidate))

    best = search(original, propose, evaluate, policy)
    updated = patched_module(best)
    if not updated or updated == source:
        return ""
    return "".join(unified_diff(
        lines, updated.splitlines(keepends=True), f"a/{MODULE}", f"b/{MODULE}"
    ))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("issue", type=Path)
    parser.add_argument("environment", type=Path)
    parser.add_argument("--policy", required=True, choices=("learned", "uniform", "shuffled"))
    args = parser.parse_args(argv)
    checks = CHECKS[TASKS[args.task]]
    verify = verifier(args.checkout, args.environment, checks, args.task)
    source = (args.checkout / MODULE).read_text()
    issue = args.issue.read_bytes().decode()
    patch = repair(args.task, source, issue, args.policy, verify)
    print(json.dumps({
        "instance_id": "sympy__sympy-" + args.task,
        "model_patch": patch,
        "model_name_or_path": "qwen2.5-coder-7b-" + args.policy,
    }))


if __name__ == "__main__":
    main()
