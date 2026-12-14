from __future__ import annotations

import numpy as np


class Allocation:
    def __init__(self, runs: int):
        self.trials = np.full((runs, 4, 2), 2)
        self.successes = np.ones_like(self.trials)
        self.rows = np.arange(runs)[:, None]

    @staticmethod
    def context(disagreement: np.ndarray, age: np.ndarray) -> np.ndarray:
        return (disagreement <= 0.1).astype(int) + 2 * (age >= 2)

    def advantage(self, context: np.ndarray) -> np.ndarray:
        rates = self.successes / self.trials
        return (rates[:, :, 1] - rates[:, :, 0])[self.rows, context]

    def select(self, context: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
        scores = self.advantage(context)
        random = rng.random(scores.shape)
        explore = rng.random((len(scores), 1)) < 0.15
        if mode == 'uniform':
            scores = random
        elif mode in ('learned', 'shuffled'):
            scores = np.where(explore, random, scores + 1e-10 * random)
        else:
            raise ValueError(f'Unknown allocation policy: {mode}')
        selected = scores.argsort(axis=1).argsort(axis=1) >= scores.shape[1] // 2
        permutation = rng.random(scores.shape).argsort(axis=1)
        if mode == 'shuffled':
            return np.take_along_axis(selected, permutation, axis=1)
        return selected

    def update(self, context: np.ndarray, selected: np.ndarray, improved: np.ndarray) -> None:
        indices = self.rows, context, selected.astype(int)
        np.add.at(self.trials, indices, 1)
        np.add.at(self.successes, indices, improved)
