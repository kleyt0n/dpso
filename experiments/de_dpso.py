from dataclasses import replace
from typing import Callable

import jax
import jax.numpy as jnp

from experiments.baselines import donors, reflect
from experiments.refinement import refine
from src.optimize import DPSOConfig
from src.optimize._dpso import dpso_step, evaluate_swarm
from src.optimize._pso import PSOState, init_swarm


def differential_step(
    state: PSOState, key: jax.Array, config: DPSOConfig, objective: Callable
) -> PSOState:
    select, elite, scale, cross, force = jax.random.split(key, 5)
    records = state.p_best
    n, d = records.shape
    a, b, _ = donors(select, n).T
    ranks = jax.random.randint(elite, (n,), 0, max(1, n // 5))
    leaders = records[jnp.argsort(state.p_best_fit)[ranks]]
    factor = jax.random.uniform(scale, (n, 1), minval=0.4, maxval=0.9)
    mutant = records + factor * (leaders - records + records[a] - records[b])
    mask = jax.random.uniform(cross, (n, d)) < 0.9
    slots = jax.random.randint(force, (n,), 0, d)
    mask = mask.at[jnp.arange(n), slots].set(True)
    trial = jnp.where(mask, reflect(mutant, config.lb, config.ub), records)
    updated = evaluate_swarm(state, trial, state.velocities, objective)
    accepted = (updated.p_best_fit < state.p_best_fit)[:, None]
    return updated._replace(
        positions=jnp.where(accepted, trial, state.positions),
        velocities=jnp.where(accepted, 0.0, state.velocities),
    )


def solve(
    objective: Callable, seed: jax.Array, budget: int, *, hybrid: bool = False,
    repulsion: bool = True, dimension: int = 30, width: float = 200.0,
) -> tuple[jax.Array, jax.Array]:
    batches = (3 * budget // 4) // 40
    if batches < 2:
        raise ValueError("Budget must cover initialization and a swarm update")
    config = DPSOConfig(40, dimension, batches - 1, lb=-0.5, ub=0.5, c3=0.1 if repulsion else 0.0)

    def normalized(x):
        return objective(width * x)

    init, draw = jax.random.split(seed)
    initial = init_swarm(config, normalized, init)

    def advance(state, data):
        t, key = data
        cfg = replace(config, c3=config.c3 * (1 - t / config.max_iters) ** 2)
        if hybrid:
            return jax.lax.cond(
                t % 2 == 1,
                lambda: differential_step(state, key, cfg, normalized),
                lambda: dpso_step(state, key, cfg, normalized),
            ), None
        return dpso_step(state, key, cfg, normalized), None

    keys = jax.random.split(draw, config.max_iters)
    state, _ = jax.lax.scan(advance, initial, (jnp.arange(config.max_iters), keys))
    point, score = refine(state.g_best, state.g_best_fit, normalized, config.lb, config.ub, budget - batches * 40)
    return width * point, score
