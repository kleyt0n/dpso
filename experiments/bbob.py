import argparse
import csv
import re
import tarfile
from pathlib import Path

import jax
import numpy as np

from experiments.de_dpso import solve


BUDGET = 40040
FUNCTIONS = tuple(range(15, 25))
DIMENSIONS = (10, 20)
RUNS = 15


def bracket(trace: list[tuple[int, float]]) -> tuple[float, float]:
    before = None
    for calls, error in trace:
        error = 0.0 if error <= 1e-8 else error
        if calls <= BUDGET:
            before = error
        if calls >= BUDGET and before is not None:
            return error, before
    if before == 0:
        return 0.0, 0.0
    raise ValueError("Missing BIPOP checkpoint around the budget")


def bipop(archive: tarfile.TarFile, function: int, dimension: int) -> list[tuple[float, float]]:
    name = f"bbobexp_f{function}_DIM{dimension}"
    info = archive.extractfile(f"BIPOP-CMA-ES/bbobexp_f{function}.info").read().decode()
    row = next(line for line in info.splitlines() if f"{name}.dat," in line)
    instances = [int(n) for n in re.findall(r", (\d+):", row)]
    if instances != list(np.repeat(np.arange(1, 6), 3)):
        raise ValueError("Unexpected BIPOP instance order")
    stream = archive.extractfile(f"BIPOP-CMA-ES/data_f{function}/{name}.tdat")
    traces = []
    for line in stream:
        if line.startswith(b"%"):
            traces.append([])
        elif line.strip():
            calls, _, best = line.split()[:3]
            traces[-1].append((int(calls), float(best)))
    if len(traces) != RUNS:
        raise ValueError("Incomplete BIPOP data")
    return [bracket(trace) for trace in traces]


def sweep(dimension: int, method: str) -> None:
    import cocoex

    suite = cocoex.Suite("bbob", "instances: 1-5", f"dimensions: {dimension} function_indices: 15-24")
    problems = [suite[i] for i in range(len(suite))]

    def evaluate(function, points):
        offset = (int(function) - 15) * 5
        scores = np.empty(points.shape[:-1])
        for i, vectors in enumerate(points.reshape(RUNS, -1, dimension)):
            problem = problems[offset + i // 3]
            scores.reshape(RUNS, -1)[i] = [problem(x) - problem._best_value for x in vectors]
        return scores

    @jax.jit
    def trials(function, keys):
        def objective(point):
            return jax.pure_callback(evaluate, jax.ShapeDtypeStruct((), point.dtype),
                                     function, point, vmap_method="legacy_vectorized")

        return jax.vmap(lambda key: solve(
            objective, key, BUDGET, hybrid=method != "dpso", repulsion=method != "de_pso",
            dimension=dimension, width=10.0,
        )[1])(keys)

    seeds = jax.random.split(jax.random.key(47), RUNS)
    for function in FUNCTIONS:
        values = np.asarray(trials(function, seeds))
        if not np.isfinite(values).all() or min(values) < -1e-8:
            raise ValueError(f"Invalid BBOB errors on F{function}")
        for run, value in enumerate(values):
            print(function, dimension, run, 0.0 if value <= 1e-8 else value, sep=",", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("dpso", "de_dpso", "de_pso"), default="dpso")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    print("function,dimension,run,error")
    for dimension in DIMENSIONS:
        sweep(dimension, args.method)
