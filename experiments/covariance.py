import argparse
from dataclasses import replace
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from experiments.compare import print_comparison, print_comparisons, read_scores
from experiments.multiswarm import HOLDOUT, transformed
from experiments.refinement import refine
from src.optimize import DPSOConfig
from src.optimize._dpso import dpso_step
from src.optimize._pso import PSOState, init_swarm
from src.utils._functions import MULTIMODAL_BENCHMARKS, BenchmarkFunction


METHODS = ("combined", "gate", "axes", "reference", "pso_axes", "pso_refined")


def geometry(previous: jax.Array, records: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    centered = records - records.mean(axis=0)
    scatter = centered.T @ centered
    scale = jnp.trace(scatter) / records.shape[1]
    identity = jnp.eye(records.shape[1], dtype=records.dtype)
    normalized = jnp.where(scale > 0, scatter / jnp.where(scale > 0, scale, 1), identity)
    shape = 0.8 * previous + 0.1 * (identity + normalized)
    values, vectors = jnp.linalg.eigh(shape)
    whitening = vectors / jnp.sqrt(values)
    return shape, whitening, vectors.T[::-1]


def swarm(
    config: DPSOConfig, objective: Callable, seed: jax.Array, covariance_gate: bool
) -> tuple[PSOState, jax.Array, int]:
    init, draw = jax.random.split(seed)
    state = init_swarm(config, objective, init)
    steps = 3 * config.max_iters // 4
    keys = jax.random.split(draw, config.max_iters)
    identity = jnp.eye(config.n_dims, dtype=state.positions.dtype)

    def advance(carry, data):
        state, shape, whitening = carry
        t, key = data
        shape, whitening = jax.lax.cond(
            t % 25 == 0,
            lambda: geometry(shape, state.p_best)[:2],
            lambda: (shape, whitening),
        )
        cfg = replace(config, c3=config.c3 * (1 - t / steps) ** 2)
        transform = jnp.where(covariance_gate, whitening, identity)
        state = dpso_step(state, key, cfg, objective, whitening=transform)
        return (state, shape, whitening), None

    inputs = jnp.arange(steps), keys[:steps]
    (state, shape, _), _ = jax.lax.scan(advance, (state, identity, identity), inputs)
    _, _, axes = geometry(shape, state.p_best)
    return state, axes, config.n_particles * (config.max_iters - steps)


def run(
    config: DPSOConfig, objective: Callable, seed: jax.Array,
    *, covariance_gate: bool = True, rotated: bool = True,
) -> tuple[jax.Array, jax.Array]:
    state, axes, budget = swarm(config, objective, seed, covariance_gate)
    return refine(state.g_best, state.g_best_fit, objective, config.lb, config.ub, budget,
                  axes=axes if rotated else None)


def compare(bench: BenchmarkFunction, dimension: int, seeds: jax.Array) -> np.ndarray:
    width = bench.ub - bench.lb
    config = DPSOConfig(40, dimension, 1000, lb=bench.lb / width, ub=bench.ub / width)

    def objective(x):
        return bench.fn(width * x)

    def trial(seed, covariance_gate, amplitude):
        state, axes, budget = swarm(replace(config, c3=amplitude), objective, seed, covariance_gate)
        args = state.g_best, state.g_best_fit, objective, config.lb, config.ub, budget
        return refine(*args, axes=axes)[1], refine(*args)[1]

    evaluate = jax.jit(jax.vmap(trial, in_axes=(0, None, None)))
    return np.column_stack([*evaluate(seeds, True, 0.1), *evaluate(seeds, False, 0.1),
                            *evaluate(seeds, False, 0.0)])


def report(directory: Path, suite: str) -> None:
    path = directory / f"covariance_{suite}.csv"
    if suite == "original":
        scores = read_scores(path, METHODS)
        scores.update(read_scores(directory / "baselines.csv", ("de", "cma_es")))
    else:
        scores = read_scores(path, METHODS, HOLDOUT)
        if suite == "transformed":
            scores.update(read_scores(directory / "transformed.csv", ("de", "cma_es"), HOLDOUT))
    print_comparisons(scores)
    if suite == "transformed":
        shifted = read_scores(directory / "covariance_shifted.csv", METHODS, HOLDOUT)
        for method in METHODS:
            print_comparison(method, f"shifted_{method}", scores[method], shifted[method])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("original", "shifted", "transformed"), default="original")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        report(args.report, args.suite)
        raise SystemExit
    jax.config.update("jax_enable_x64", True)
    seeds = jax.random.split(jax.random.key(43 if args.suite == "original" else 45), 30)
    print("function", "dimension", "run", *METHODS, sep=",")
    for dimension in (10, 30, 50):
        for benchmark in MULTIMODAL_BENCHMARKS:
            if args.suite != "original":
                if benchmark.name not in HOLDOUT:
                    continue
                rotated, shift, _ = transformed(benchmark, dimension)
                shifted = replace(benchmark, fn=lambda x, f=benchmark.fn, u=shift: f(x - u))
                benchmark = rotated if args.suite == "transformed" else shifted
            scores = compare(benchmark, dimension, seeds)
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite results for {benchmark.name} in {dimension}D")
            for index, row in enumerate(scores):
                print(benchmark.name, dimension, index, *row, sep=",", flush=True)
