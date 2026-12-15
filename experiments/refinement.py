from dataclasses import replace
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from src.optimize import DPSOConfig
from src.optimize._dpso import dpso_step
from src.optimize._pso import init_swarm
from src.utils._functions import MULTIMODAL_BENCHMARKS as BENCHMARKS, BenchmarkFunction


def refine(
    point: jax.Array, score: jax.Array, objective: Callable, lb: float, ub: float, budget: int,
    *, axes: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    dimension = point.size
    rounds, remainder = divmod(budget, 2 * dimension + 1)
    rotated = axes is not None
    if axes is None:
        axes = jnp.eye(dimension, dtype=point.dtype)
    directions = jnp.concatenate([axes, -axes])

    def probes(x, step, count):
        candidates = jnp.clip(x + step * directions[:count], lb, ub)
        return candidates, jax.vmap(objective)(candidates)

    def select(x, value, candidates, scores):
        best = jnp.argmin(scores)
        return jnp.where(scores[best] < value, candidates[best], x), jnp.minimum(value, scores[best])

    def radius(t):
        return 0.05 * (ub - lb) * 1e-14 ** (t / max(rounds, 1))

    def sweep(t, incumbent):
        x, value = incumbent
        step = radius(t)
        candidates, scores = probes(x, step, 2 * dimension)
        plus, minus = jnp.split(scores - value, 2)
        curvature = plus + minus
        if rotated:
            extent = step * jnp.abs(axes)
            interior = jnp.all((x - extent >= lb) & (x + extent <= ub), axis=1)
        else:
            interior = (x - step >= lb) & (x + step <= ub)
        valid = interior & (curvature > 0)
        offset = 0.5 * (minus - plus) / jnp.where(valid, curvature, 1)
        offset = jnp.where(valid, jnp.clip(offset, -1, 1), 0)
        vertex = x + step * (offset @ axes if rotated else offset)
        candidate = jnp.clip(vertex, lb, ub)
        candidate_score = objective(candidate)
        x, value = select(x, value, candidates, scores)
        return jnp.where(candidate_score < value, candidate, x), jnp.minimum(value, candidate_score)

    point, score = jax.lax.fori_loop(0, rounds, sweep, (point, score))
    if remainder:
        point, score = select(point, score, *probes(point, radius(rounds), remainder))
    return point, score


def compare(bench: BenchmarkFunction, dimension: int, seeds: jax.Array) -> np.ndarray:
    width = bench.ub - bench.lb
    config = DPSOConfig(40, dimension, 1000, lb=bench.lb / width, ub=bench.ub / width)

    def objective(x):
        return bench.fn(width * x)

    def trial(seed, amplitude):
        init, run = jax.random.split(seed)
        initial = init_swarm(config, objective, init)
        keys = jax.random.split(run, config.max_iters)

        def search(steps):
            def advance(state, data):
                t, key = data
                cfg = replace(config, c3=amplitude * (1 - t / steps) ** 2)
                return dpso_step(state, key, cfg, objective), None

            return jax.lax.scan(advance, initial, (jnp.arange(steps), keys[:steps]))[0]

        full = search(config.max_iters)
        swarm_steps = 3 * config.max_iters // 4
        short = search(swarm_steps)
        budget = config.n_particles * (config.max_iters - swarm_steps)
        _, score = refine(short.g_best, short.g_best_fit, objective, config.lb, config.ub, budget)
        return jnp.stack([full.g_best_fit, score])

    evaluate = jax.jit(jax.vmap(trial, in_axes=(0, None)))
    return np.column_stack([evaluate(seeds, amplitude) for amplitude in (0.0, 0.1)])


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    seeds = jax.random.split(jax.random.key(43), 30)
    print("function,dimension,run,pso,pso_refined,scaled_decay,dpso_refined")
    for dimension in (10, 30, 50):
        for benchmark in BENCHMARKS:
            scores = compare(benchmark, dimension, seeds)
            for run, row in enumerate(scores):
                print(benchmark.name, dimension, run, *row, sep=",", flush=True)
