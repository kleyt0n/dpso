from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.optimize import DPSOConfig
from src.optimize._dpso import dpso_step
from src.optimize._pso import init_swarm
from src.utils._functions import MULTIMODAL_BENCHMARKS as BENCHMARKS, BenchmarkFunction


HISTORY_DIR = Path("output/multimodal/factorial")


def factorial(bench: BenchmarkFunction, dimension: int, seeds: jax.Array) -> dict[str, np.ndarray]:
    width = bench.ub - bench.lb
    config = DPSOConfig(40, dimension, 1000, lb=bench.lb / width, ub=bench.ub / width)
    conditions = {
        "pso": (0.0, False),
        "fixed": (1 / width, False),
        "decay": (1 / width, True),
        "scaled": (0.1, False),
        "scaled_decay": (0.1, True),
    }

    def objective(x):
        return bench.fn(width * x)

    def trial(seed, amplitude, decay):
        init, run = jax.random.split(seed)

        def advance(state, data):
            t, key = data
            strength = amplitude * jnp.where(decay, (1 - t / config.max_iters) ** 2, 1.0)
            updated = dpso_step(state, key, replace(config, c3=strength), objective)
            return updated, updated.g_best_fit

        data = jnp.arange(config.max_iters), jax.random.split(run, config.max_iters)
        return jax.lax.scan(advance, init_swarm(config, objective, init), data)[1]

    evaluate = jax.jit(jax.vmap(trial, in_axes=(0, None, None)))
    return {name: np.asarray(evaluate(seeds, *params)) for name, params in conditions.items()}


def checkpoint_comparisons(histories: dict[str, np.ndarray]) -> dict[tuple[int, str, str], float]:
    differences = {}
    for step in (100, 1000):
        scores = {name: np.median(values[:, step - 1]) for name, values in histories.items()}
        for name in ("fixed", "decay", "scaled", "scaled_decay"):
            differences[step, name, "pso"] = scores[name] - scores["pso"]
        for name, baseline in (("decay", "fixed"), ("scaled_decay", "scaled")):
            differences[step, name, baseline] = scores[name] - scores[baseline]
    return differences


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    seeds = jax.random.split(jax.random.key(42), 30)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    comparisons = defaultdict(list)
    for dimension in (10, 30, 50):
        for benchmark in BENCHMARKS:
            histories = factorial(benchmark, dimension, seeds)
            for name, values in histories.items():
                if not np.isfinite(values).all() or (np.diff(values, axis=1) > 0).any():
                    raise ValueError(f"Invalid history for {benchmark.name} at {dimension}D with {name}")
            np.savez(HISTORY_DIR / f"{benchmark.name}-{dimension}.npz", **histories)
            for key, difference in checkpoint_comparisons(histories).items():
                comparisons[*key, benchmark.group].append(difference)

    print("step,method,baseline,group,wins,ties,losses")
    for key, differences in comparisons.items():
        delta = np.asarray(differences)
        print(*key, (delta < 0).sum(), (delta == 0).sum(), (delta > 0).sum(), sep=",")
