import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from src.utils._functions import MULTIMODAL_BENCHMARKS


def read_scores(
    path: Path, methods: tuple[str, ...],
    functions: tuple[str, ...] = tuple(b.name for b in MULTIMODAL_BENCHMARKS),
) -> dict[str, np.ndarray]:
    records = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["function"], int(row["dimension"]), int(row["run"])
            if key in records:
                raise ValueError(f"Duplicate run in {path}: {key}")
            records[key] = [float(row[method]) for method in methods]

    keys = [(name, d, run) for d in (10, 30, 50) for name in functions for run in range(30)]
    if records.keys() != set(keys):
        raise ValueError(f"Expected 30 runs of every multimodal setting in {path}")
    values = np.array([records[key] for key in keys]).reshape(-1, 30, len(methods))
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite score in {path}")
    return {method: values[:, :, i] for i, method in enumerate(methods)}


def compare_medians(a: np.ndarray, b: np.ndarray, tolerance: float = 0.0) -> tuple[int, int, int]:
    left, right = np.median(a, axis=1), np.median(b, axis=1)
    delta = left - right
    threshold = tolerance * np.maximum(1, np.maximum(np.abs(left), np.abs(right)))
    wins = int((delta < -threshold).sum())
    losses = int((delta > threshold).sum())
    return wins, len(delta) - wins - losses, losses


def print_comparison(method: str, baseline: str, left: np.ndarray, right: np.ndarray) -> None:
    print(method, baseline, *compare_medians(left, right),
          *compare_medians(left, right, tolerance=1e-10), sep=",")


def print_comparisons(scores: dict[str, np.ndarray]) -> None:
    print("method,baseline,wins,ties,losses,tolerant_wins,tolerant_ties,tolerant_losses")
    for method, baseline in combinations(scores, 2):
        print_comparison(method, baseline, scores[method], scores[baseline])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("refinement", type=Path)
    parser.add_argument("baselines", type=Path)
    args = parser.parse_args()
    scores = read_scores(args.refinement, ("dpso_refined", "scaled_decay", "pso_refined", "pso"))
    scores.update(read_scores(args.baselines, ("random", "de", "cma_es")))
    print_comparisons(scores)
