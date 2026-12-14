from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp

from src.optimize._dpso import DPSOConfig, compute_v_mod, evaluate_swarm
from src.optimize._pso import PSOState, init_swarm


@dataclass(frozen=True)
class ADPSOConfig(DPSOConfig):
    patience: int = 20
    exploration: float = 0.15
    c3: float = 0.1

    def __post_init__(self):
        if self.patience < 1 or not 0 <= self.exploration <= 1:
            raise ValueError("Expected positive patience and exploration in [0, 1]")


def update_bandit(trials, wins, operators, active, improved):
    uses = jax.nn.one_hot(operators, 5) * active[:, None]
    trials = 0.99 * trials + uses.sum(axis=0)
    wins = 0.99 * wins + (uses * improved[:, None]).sum(axis=0)
    return trials, wins


def redundancy(state: PSOState, sigma: float) -> jnp.ndarray:
    records = state.p_best
    distances = jnp.stack([
        jnp.sum((records - other) ** 2, axis=1)
        for other in (state.g_best, jnp.roll(records, 1, axis=0), jnp.roll(records, -1, axis=0))
    ])
    return jnp.exp(-distances / (2 * sigma ** 2)).mean(axis=0)


def _propose(state, config, key, operators, t):
    x = state.positions
    n, d = x.shape
    k1, k2, k3 = jax.random.split(key, 3)
    noise_key, pair_key, slot_key, reset_key = jax.random.split(jax.random.fold_in(key, 1), 4)
    width = config.ub - config.lb
    rows = jnp.arange(n)
    neighbors = (rows[:, None] + jnp.arange(-1, 2)) % n
    local = neighbors[rows, state.p_best_fit[neighbors].argmin(axis=1)]
    leader = jnp.where(operators[:, None] == 0, state.g_best, state.p_best[local])
    base = (
        config.omega * state.velocities
        + config.c1 * jax.random.uniform(k1, x.shape) * (state.p_best - x)
        + config.c2 * jax.random.uniform(k2, x.shape) * (leader - x)
    )
    strength = config.c3 * width * (1 - t / config.max_iters) ** 2
    r3 = jax.random.uniform(k3, (n, 1))
    radial = compute_v_mod(x, state.p_best, state.g_best, strength, config.effective_sigma, r3)
    noise = strength * r3 * jax.random.rademacher(noise_key, x.shape) / jnp.sqrt(float(d))
    peers = jax.random.permutation(pair_key, n)
    difference = state.p_best[peers] - state.p_best[jnp.roll(peers, 1)]
    differential = r3 * difference
    choices = jnp.stack([base, base + radial, base + noise, base + differential, base])
    v = jnp.clip(choices[operators, rows], -config.effective_v_max, config.effective_v_max)
    positions = jnp.clip(x + v, config.lb, config.ub)
    slot = jax.random.randint(slot_key, (n,), 0, d)
    restart = (operators == 4)[:, None] & (slot[:, None] == jnp.arange(d))
    reset = jax.random.uniform(reset_key, (n, 1), minval=config.lb, maxval=config.ub)
    return jnp.where(restart, reset, positions), jnp.where(restart, 0, v)


def adpso_run(
    config: ADPSOConfig,
    obj_fn: Callable,
    key_init: jax.Array,
    key_run: jax.Array,
) -> tuple[PSOState, jnp.ndarray]:
    state = init_swarm(config, obj_fn, key_init)
    n = config.n_particles

    def step(carry, data):
        swarm, age, trials, wins = carry
        t, key = data
        explore_key, action_key = jax.random.split(jax.random.fold_in(key, 2))
        gate = redundancy(swarm, config.effective_sigma)
        draw = jax.random.uniform(jax.random.fold_in(key, 3), (n,))
        active = (age >= config.patience) & (draw < gate)
        rates = (wins + 1) / (trials + 2)
        explore = jax.random.uniform(explore_key, (n,)) < config.exploration
        sample = jax.random.randint(action_key, (n,), 0, 5)
        choice = jnp.where(explore, sample, rates.argmax())
        operators = jnp.where(active, choice, 0)
        x, v = _propose(swarm, config, key, operators, t)
        updated = evaluate_swarm(swarm, x, v, obj_fn)
        improved = updated.p_best_fit < swarm.p_best_fit
        trials, wins = update_bandit(trials, wins, operators, active, improved)
        age = jnp.where(improved, 0, age + 1)
        return (updated, age, trials, wins), updated.g_best_fit

    initial = state, jnp.zeros(n, dtype=int), jnp.zeros(5), jnp.zeros(5)
    data = jnp.arange(config.max_iters), jax.random.split(key_run, config.max_iters)
    (final, _, _, _), history = jax.lax.scan(step, initial, data)
    return final, history
