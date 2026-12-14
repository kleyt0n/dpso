import argparse
from dataclasses import replace
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from experiments import baselines, refinement
from experiments.compare import print_comparisons, read_scores
from src.optimize import DPSOConfig
from src.optimize._dpso import dpso_step
from src.optimize._pso import PSOState, init_swarm
from src.utils._functions import MULTIMODAL_BENCHMARKS, BenchmarkFunction


HOLDOUT = ("Rastrigin", "Ackley", "Griewank", "Salomon", "Pinter")
VARIANTS = ("fixed", "multi", "adaptive", "combined", "combined_pso")


def group_leaders(state: PSOState, groups: int) -> jax.Array:
    n = state.p_best_fit.size
    if groups < 1 or n % groups:
        raise ValueError("Group count must divide the population")
    size = n // groups
    best = jnp.argmin(state.p_best_fit.reshape(groups, size), axis=1)
    return jnp.repeat(state.p_best[best + size * jnp.arange(groups)], size, axis=0)


def worth_continuing(gain: float, previous_gain: float, fraction: float) -> bool:
    return gain > fraction * previous_gain


def run(
    config: DPSOConfig, objective: Callable, seed: jax.Array,
    multi: bool, adaptive: bool, fraction: float = 0.5,
) -> tuple[PSOState, jax.Array]:
    if config.max_iters < 8 or config.max_iters % 8:
        raise ValueError("The update budget must be a positive multiple of eight")
    block = config.max_iters // 8
    init, draw = jax.random.split(seed)
    initial = init_swarm(config, objective, init)
    keys = jax.random.split(draw, config.max_iters)

    def advance(t, state):
        leaders = jax.lax.cond(
            multi & (t < 3 * block), lambda s: group_leaders(s, 4),
            lambda s: jnp.broadcast_to(s.g_best, s.positions.shape), state,
        )
        amplitude = config.c3 * jnp.maximum(1 - t / (6 * block), 0) ** 2
        return dpso_step(state, keys[t], replace(config, c3=amplitude), objective, leaders=leaders)

    def continue_search(carry):
        t, _, _, improved = carry
        return jnp.where(adaptive, (t < 5 * block) | (improved & (t < 7 * block)), t < 6 * block)

    def search(carry):
        t, state, previous_gain, _ = carry
        next_state = jax.lax.fori_loop(t, t + block, advance, state)
        gain = state.g_best_fit - next_state.g_best_fit
        return t + block, next_state, gain, worth_continuing(gain, previous_gain, fraction)

    start = (0, initial, jnp.zeros_like(initial.g_best_fit), False)
    steps, state, _, _ = jax.lax.while_loop(continue_search, search, start)
    calls = block * config.n_particles

    def finish(blocks):
        def polish(s):
            return refinement.refine(s.g_best, s.g_best_fit, objective, config.lb, config.ub, blocks * calls)
        return polish

    remaining = 8 - steps // block
    point, score = jax.lax.switch(remaining - 1, [finish(i) for i in (1, 2, 3)], state)
    return state._replace(g_best=point, g_best_fit=score), remaining * calls


def transformed(bench: BenchmarkFunction, dimension: int, seed: int = 2027):
    rng = np.random.default_rng([seed, dimension, HOLDOUT.index(bench.name)])
    shift = rng.uniform(-0.15, 0.15, dimension) * (bench.ub - bench.lb)
    q, r = np.linalg.qr(rng.standard_normal((dimension, dimension)))
    rotation = q * np.sign(np.diag(r))
    if jnp.linalg.slogdet(rotation)[0] < 0:
        rotation[:, 0] *= -1
    return replace(bench, fn=lambda x: bench.fn(rotation @ (x - shift))), shift, rotation


def compare(bench: BenchmarkFunction, dimension: int, seeds: jax.Array, fraction: float = 0.5) -> np.ndarray:
    width = bench.ub - bench.lb
    config = DPSOConfig(40, dimension, 1000, lb=bench.lb / width, ub=bench.ub / width)

    def objective(x):
        return bench.fn(width * x)

    @jax.jit
    def evaluate(keys, multi, adaptive, amplitude):
        def trial(key):
            state, calls = run(replace(config, c3=amplitude), objective, key, multi, adaptive, fraction)
            return state.g_best_fit, calls

        return jax.lax.map(trial, keys)

    arms = [evaluate(seeds, multi, adaptive, 0.1) for adaptive in (False, True) for multi in (False, True)]
    arms.append(evaluate(seeds, True, True, 0.0))
    return np.column_stack([score for score, _ in arms] + [calls for _, calls in arms[2:]])


def report(directory: Path, rotated: bool, pilot: bool) -> None:
    runs = directory / "pilot" if pilot else directory
    methods = (*VARIANTS[1:], "fixed", "pso", "pso_refined", "scaled_decay", "de", "cma_es")
    if rotated:
        scores = read_scores(runs / "transformed.csv", methods, HOLDOUT)
    else:
        scores = read_scores(runs / "multiswarm.csv", VARIANTS)
        scores.update(read_scores(directory / "refinement.csv", ("pso", "pso_refined", "scaled_decay")))
        scores.update(read_scores(directory / "baselines.csv", ("de", "cma_es")))
    print_comparisons({method: scores[method] for method in methods})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--transformed", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        report(args.report, args.transformed, args.pilot)
        raise SystemExit
    jax.config.update("jax_enable_x64", True)
    transformed_seed = 44 if args.pilot else 45
    seeds = jax.random.split(jax.random.key(transformed_seed if args.transformed else 43), 30)
    columns = [*VARIANTS, *(f"{name}_calls" for name in VARIANTS[2:])]
    if args.transformed:
        columns.extend(["pso", "pso_refined", "scaled_decay", "dpso_refined", "random", "de", "cma_es"])
    print("function", "dimension", "run", *columns, sep=",")
    for dimension in (10, 30, 50):
        for benchmark in MULTIMODAL_BENCHMARKS:
            if args.transformed:
                if benchmark.name not in HOLDOUT:
                    continue
                benchmark, _, _ = transformed(benchmark, dimension, 2026 if args.pilot else 2027)
            scores = compare(benchmark, dimension, seeds, 0.0 if args.pilot else 0.5)
            if args.transformed:
                scores = np.column_stack([scores, refinement.compare(benchmark, dimension, seeds),
                                          baselines.compare(benchmark, dimension, seeds)])
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite results for {benchmark.name} in {dimension}D")
            for index, row in enumerate(scores):
                print(benchmark.name, dimension, index, *row, sep=",", flush=True)
