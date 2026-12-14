from itertools import combinations

import numpy as np

from experiments.allocation import Allocation


def failures(programs: np.ndarray, wires: int) -> np.ndarray:
    if not 3 <= wires <= 6:
        raise ValueError("Expected three to six wires for the 64-bit verifier")
    pairs = np.array(list(combinations(range(wires), 2)))
    inputs = np.arange(2 ** wires, dtype=np.uint64)
    bits = (inputs[:, None] >> np.arange(wires, dtype=np.uint64)) & 1
    patterns = (bits << inputs[:, None]).sum(axis=0)
    flat = programs.reshape(-1, programs.shape[-1])
    values = np.broadcast_to(patterns, (len(flat), wires)).copy()
    rows = np.arange(len(flat))
    for slot in flat.T:
        i, j = pairs[slot].T
        x, y = values[rows, i], values[rows, j]
        values[rows, i], values[rows, j] = x & y, x | y
    inversions = values[:, :-1] & ~values[:, 1:]
    return np.bitwise_or.reduce(inversions, axis=1).reshape(programs.shape[:-1])


def run(wires: int, length: int, mode: str, runs: int = 512, rounds: int = 64) -> np.ndarray:
    rng = np.random.default_rng(42)
    policy_rng = np.random.default_rng(43)
    learner = Allocation(runs)
    choices = wires * (wires - 1) // 2
    programs = rng.integers(choices, size=(runs, 8, length))
    masks = failures(programs, wires)
    scores = np.bitwise_count(masks)
    age = np.zeros(scores.shape, dtype=int)
    rows = np.arange(runs)
    best = rows, scores.argmin(axis=1)
    leader, record, loss = programs[best], masks[best], scores[best]
    history = [loss]
    for _ in range(rounds):
        distance = np.bitwise_count(masks ^ record[:, None]) / (2 ** wires)
        context = learner.context(distance, age)
        selected = learner.select(context, mode, policy_rng)
        slot, parent, mutate, edit = rng.random((4, runs, 8))
        indices = rows[:, None], np.arange(8), (slot * length).astype(int)
        personal = programs[indices]
        shared = leader[rows[:, None], indices[2]]
        child = np.where(parent[:, :, None] < 0.5, leader[:, None], programs)
        copied = np.where(parent < 0.5, personal, shared)
        ordinary = np.where(mutate < 0.25, rng.integers(choices, size=scores.shape), copied)
        alternative = (edit * (choices - 1 - (personal != shared))).astype(int)
        alternative += alternative >= np.minimum(personal, shared)
        alternative += (personal != shared) & (alternative >= np.maximum(personal, shared))
        child[indices] = np.where(selected, alternative, ordinary)

        observed = failures(child, wires)
        cost = np.bitwise_count(observed)
        learner.update(context, selected, cost < loss[:, None])
        age = np.where(cost < scores, 0, age + 1)
        keep = cost <= scores
        programs[keep], masks[keep], scores[keep] = child[keep], observed[keep], cost[keep]
        best = rows, scores.argmin(axis=1)
        improved = scores[best] < loss
        leader[improved] = programs[best][improved]
        record = np.where(improved, masks[best], record)
        loss = np.minimum(loss, scores[best])
        history.append(loss)
    return np.stack(history)


if __name__ == "__main__":
    print("wires,length,uniform,shuffled,learned")
    for wires, length in [(5, 9), (5, 10), (5, 11), (6, 12), (6, 14)]:
        scores = [run(wires, length, policy) for policy in ("uniform", "shuffled", "learned")]
        print(wires, length, *((s[-1] == 0).sum() for s in scores), sep=",")
