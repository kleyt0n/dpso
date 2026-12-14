from collections.abc import Callable

import numpy as np

from experiments.allocation import Allocation


def search(
    initial: str,
    propose: Callable[[int, int, str, str, np.ndarray, bool], str],
    verify: Callable[[str], np.ndarray],
    mode: str,
    seed: int = 674,
) -> str:
    rng = np.random.default_rng(seed)
    allocation = Allocation(1)
    leader = initial
    record = verify(initial)
    programs = [initial] * 4
    masks = np.stack([record] * 4)
    age = np.zeros(4, dtype=int)
    for step in range(4):
        distance = (masks != record).mean(axis=1)
        context = allocation.context(distance, age)[None, :]
        if step == 0:
            selected = np.array([False, True, False, True])
        else:
            selected = allocation.select(context, mode, rng)[0]
        proposals = [
            propose(step, i, current, leader, masks[i], bool(selected[i]))
            for i, current in enumerate(programs)
        ]
        observed = np.stack([verify(code) for code in proposals])
        costs = observed.sum(axis=1)
        allocation.update(context, selected[None, :], (costs < record.sum())[None, :])
        age = np.where(costs < masks.sum(axis=1), 0, age + 1)
        for i, candidate in enumerate(proposals):
            if costs[i] <= masks[i].sum():
                programs[i], masks[i] = candidate, observed[i]
            if (costs[i], len(candidate)) < (record.sum(), len(leader)):
                leader, record = candidate, observed[i]
    return leader
