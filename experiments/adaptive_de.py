from typing import Callable

import numpy as np


METHODS = ("ade", "ade_pso", "ade_dpso")


def donors(rng, n, sizes):
    target = np.arange(n)
    shape = (len(sizes), n)
    a = rng.integers(n - 1, size=shape)
    a += a >= target
    b = rng.integers(n + sizes[:, None] - 2, size=shape)
    b += b >= np.minimum(a, target)
    b += b >= np.maximum(a, target)
    return a, b


def learn(memory, slot, gains, scale, cross):
    rows = np.flatnonzero(gains.sum(axis=1) > 0)
    for j, values in enumerate((scale, cross)):
        weighted = values * gains
        denom = weighted.sum(axis=1)
        mean = np.divide((weighted * values).sum(axis=1), denom,
                         out=np.zeros_like(denom), where=denom > 0)
        memory[rows, slot[rows], j] = mean[rows]
    slot[rows] = (slot[rows] + 1) % memory.shape[1]


def repulsion(x, p, leader, age, draw, progress):
    d = x.shape[-1]
    gate = np.exp(-np.sum((p - leader) ** 2, axis=-1, keepdims=True) / (.02 * d))
    delta = x - leader
    unit = delta / (np.linalg.norm(delta, axis=-1, keepdims=True) + 1e-9)
    return .1 * (1 - progress) ** 2 * draw * gate * unit * (age[:, None] >= 10)


def update_archive(rng, archive, sizes, p, won):
    runs, n = won.shape
    rows = np.arange(runs)[:, None]
    live = np.concatenate((np.arange(n) < sizes[:, None], won), axis=1)
    priority = np.where(live, rng.random(live.shape), 2.)
    selected = np.argsort(priority, axis=1)[:, :n]
    archive = np.concatenate((archive, p), axis=1)[rows, selected]
    sizes = np.minimum(n, live.sum(axis=1))
    return archive, sizes


def update_rates(rates, swarm, won):
    for op, choices in enumerate((~swarm, swarm)):
        count = choices.sum(axis=1)
        success = (choices & won).sum(axis=1)
        rates[:, op] += .1 * np.where(count, success / np.maximum(count, 1) - rates[:, op], 0.)


def differential_trials(rng, p, archive, sizes, memory):
    runs, n, dimension = p.shape
    rows = np.arange(runs)[:, None]
    shape = (runs, n)
    center, cr = memory[rows, rng.integers(memory.shape[1], size=shape)].transpose(2, 0, 1)
    lower = -np.arctan(center * 10)
    scale = np.minimum(1., center + .1 * np.tan(lower + rng.random(shape) * (np.pi / 2 - lower)))
    cross = np.clip(rng.normal(cr, .1), 0., 1.)
    elite = p[rows, rng.integers(max(2, round(.11 * n)), size=shape)]
    a, b = donors(rng, n, sizes)
    diff = p[rows, a] - np.concatenate((p, archive), axis=1)[rows, b]
    mutant = p + scale[..., None] * (elite - p + diff)
    mutant = np.where(mutant < -.5, (p - .5) / 2, np.where(mutant > .5, (p + .5) / 2, mutant))
    mask = rng.random(p.shape) < cross[..., None]
    mask[rows, np.arange(n), rng.integers(dimension, size=shape)] = True
    trial = np.where(mask, mutant, p)
    return trial, scale, cross


def solve(objective: Callable, seed: int, budget: int, dimension: int, width: float,
          runs: int, method: str, *, history: list | None = None):
    initial = 12 * dimension
    if method not in METHODS or budget < initial or min(runs, dimension, width) <= 0:
        raise ValueError("Invalid adaptive DE method, budget or shape")
    rng = np.random.default_rng(seed)
    motion = np.random.default_rng([seed, 1])
    rows = np.arange(runs)[:, None]
    memory = np.full((runs, 6, 2), .5)
    slot = np.zeros(runs, dtype=int)
    rates = np.full((runs, 2), .5)
    p = rng.uniform(-.5, .5, (runs, initial, dimension))
    x = p.copy()
    v = np.zeros_like(x)
    age = np.zeros((runs, initial), dtype=int)
    archive = np.zeros_like(p)
    sizes = np.zeros(runs, dtype=int)
    score = np.asarray(objective(width * p), dtype=float).copy()
    used = initial
    while True:
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite objective value")
        n = max(6, round(initial - (initial - 6) * used / budget))
        keep = np.argsort(score, axis=1, kind="stable")[:, :n]
        score, p = score[rows, keep], p[rows, keep]
        if history is not None:
            history.append((used, n, score[:, 0].copy()))
        if used == budget:
            return width * p[:, 0], score[:, 0]

        k = min(n, budget - used)
        shape = (runs, n)
        sizes = np.minimum(sizes, n)
        archive = archive[:, :n]
        trial, scale, cross = differential_trials(rng, p, archive, sizes, memory)
        swarm = np.zeros(shape, dtype=bool)
        if method != "ade":
            x, v, age = x[rows, keep], v[rows, keep], age[rows, keep]
            prob = np.clip(rates[:, 1] / np.maximum(rates.sum(axis=1), 1e-15), .05, .5)
            swarm = motion.random(shape) < prob[:, None]
            i, j = np.nonzero(swarm)
            current = x[i, j]
            leader = p[i, 0]
            velocity = (.7298 * v[i, j] + 1.49618 * motion.random(current.shape) * (p[i, j] - current)
                        + 1.49618 * motion.random(current.shape) * (leader - current))
            draw = motion.random((len(i), 1))
            if method == "ade_dpso":
                velocity += repulsion(current, p[i, j], leader, age[i, j], draw, used / budget)
            v[i, j] = np.clip(velocity, -.2, .2)
            x[i, j] = np.clip(current + v[i, j], -.5, .5)
            trial[i, j] = x[i, j]

        gains = np.zeros_like(score)
        values = objective(width * trial[:, :k])
        gains[:, :k] = np.maximum(0., score[:, :k] - values)
        won = gains > 0
        de_won = won & ~swarm
        learn(memory, slot, np.where(de_won, gains, 0.), scale, cross)
        archive, sizes = update_archive(rng, archive, sizes, p, won)
        if method != "ade":
            update_rates(rates, swarm[:, :k], won[:, :k])
            age = np.where(won, 0, age + 1)
            x[de_won], v[de_won] = trial[de_won], 0.
        p[won] = trial[won]
        np.minimum(score[:, :k], values, out=score[:, :k])
        used += k
