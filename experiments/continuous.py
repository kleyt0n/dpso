from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from src.optimize import ADPSOConfig, DPSOConfig, adpso_run, dpso_run, pso_run
from src.optimize._dpso import dpso_step
from src.optimize._pso import init_swarm
from src.utils._functions import MULTIMODAL_BENCHMARKS as BENCHMARKS, BenchmarkFunction


def compare(bench: BenchmarkFunction, dimension: int, seeds: jax.Array) -> np.ndarray:
    width = bench.ub - bench.lb
    config = DPSOConfig(40, dimension, 1000, lb=bench.lb / width, ub=bench.ub / width)
    adaptive = ADPSOConfig(40, dimension, 1000, lb=config.lb, ub=config.ub)

    def objective(x):
        return bench.fn(width * x)

    def trial(seed):
        init, run = jax.random.split(seed)

        def decay(state, data):
            t, key = data
            cfg = replace(config, c3=0.1 * (1 - t / config.max_iters) ** 2)
            return dpso_step(state, key, cfg, objective), None

        data = jnp.arange(config.max_iters), jax.random.split(run, config.max_iters)
        scaled, _ = jax.lax.scan(decay, init_swarm(config, objective, init), data)
        return jnp.stack([
            pso_run(config, objective, init, run)[0].g_best_fit,
            dpso_run(replace(config, c3=1 / width), objective, init, run)[0].g_best_fit,
            scaled.g_best_fit,
            adpso_run(replace(adaptive, exploration=1.0), objective, init, run)[0].g_best_fit,
            adpso_run(adaptive, objective, init, run)[0].g_best_fit,
        ])

    return np.asarray(jax.jit(jax.vmap(trial))(seeds))


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    seeds = jax.random.split(jax.random.key(42), 30)
    print("function,dimension,run,pso,fixed,scaled_decay,random_operator,adaptive")
    for dimension in (10, 30, 50):
        for benchmark in BENCHMARKS:
            scores = compare(benchmark, dimension, seeds)
            for run, row in enumerate(scores):
                print(benchmark.name, dimension, run, *row, sep=",", flush=True)
