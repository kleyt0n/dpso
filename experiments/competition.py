import argparse
import csv
import sys
import tarfile
from math import comb
from pathlib import Path

import numpy as np

from experiments import adaptive_de, bbob, cec


METHODS = ("dpso", "de_dpso", "de_pso")


def median_error(values) -> float:
    errors = np.asarray(values, dtype=float)
    if not errors.size or not np.isfinite(errors).all() or np.any(errors < -1e-8):
        raise ValueError("Expected finite objective errors")
    return float(f"{np.median(np.where(errors <= 1e-8, 0.0, errors)):.6g}")


def interval_counts(values, lower, upper) -> tuple[int, int, int, int]:
    values, lower, upper = map(np.asarray, (values, lower, upper))
    wins = int((values < lower).sum())
    ties = int(((values == lower) & (values == upper)).sum())
    losses = int((values > upper).sum())
    return wins, ties, losses, len(values) - wins - ties - losses


def read_runs(path: Path, settings: list[tuple[int, int]], runs: int, second: str) -> list[float]:
    records = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["function"]), int(row[second]), int(row["run"])
            if key in records:
                raise ValueError(f"Duplicate run in {path}: {key}")
            records[key] = float(row["error"])
    if records.keys() != {(f, n, r) for f, n in settings for r in range(runs)}:
        raise ValueError(f"Incomplete or unexpected runs in {path}")
    return [median_error([records[f, n, r] for r in range(runs)]) for f, n in settings]


def atde(path: Path) -> list[float]:
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["method"] == "atde" and r["dim"] == "30"]
    medians = []
    for function in cec.FUNCTIONS:
        group = [r for r in rows if r["function"] == f"F{function}"]
        if sorted(int(r["run"]) for r in group) != list(range(30)):
            raise ValueError(f"Invalid ATDE trials on F{function}")
        medians.append(median_error([r["error"] for r in group]))
    return medians


def cec_scores(source: Path, results: Path, budget: int) -> dict[str, list[float]]:
    settings = [(f, budget) for f in cec.FUNCTIONS]
    scores = {m: read_runs(results / f"{m}-{budget}.csv", settings, cec.RUNS, "budget") for m in METHODS}
    archive = source / "SOP_CEC2026" / "SOP"
    local = source / cec.PROBLEMS / "RDEx_results"
    for f in cec.FUNCTIONS:
        i = cec.archive_id(f)
        files = {
            "RDE26": archive / "rde26-sop" / f"RDE26_CEC26_SOP_F{i}.txt",
            "DE-2LS": next(local.glob(f"*/checkpoints/*_D30_F{i}.txt")),
            "RDEx": archive / "rdex-sop" / f"rdex_sop_cec2017_sop_29_F{i}_Min_EV.csv",
            "L-SRTDE": archive / "LSRTDE" / f"LSRTDE_F{i}_Min_EV.csv",
        }
        for name, path in files.items():
            rows = np.loadtxt(path, delimiter="," if path.suffix == ".csv" else None)
            values = cec.checkpoint(budget, rows)
            scores.setdefault(name, []).append(median_error(values))
    if budget == 300000:
        scores["ATDE"] = atde(source / "atde.csv")
    else:
        scores["RDE26-short"] = read_runs(results / "rde26-39900.csv", settings, cec.RUNS, "budget")
    return scores


def family_test(values, baseline):
    votes = np.sign(np.asarray(baseline) - np.asarray(values)).reshape(2, -1).sum(axis=0)
    wins, losses = int((votes > 0).sum()), int((votes < 0).sum())
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return wins, len(votes) - n, losses, min(1., 2 * tail / 2 ** n)


def report(source: Path, results: Path, adaptive: bool = False) -> None:
    methods = adaptive_de.METHODS if adaptive else ("dpso", "de_dpso")
    print("suite,budget,method,baseline,wins,ties,losses,unresolved")
    for budget in cec.BUDGETS:
        scores = cec_scores(source, results, budget)
        if adaptive:
            settings = [(f, budget) for f in cec.FUNCTIONS]
            for m in methods:
                scores[m] = read_runs(results / f"{m}-{budget}.csv", settings, cec.RUNS, "budget")
        for method in methods:
            for name, values in scores.items():
                if method != name:
                    print("CEC", budget, method, name, *interval_counts(scores[method], values, values), sep=",")

    settings = [(f, d) for d in bbob.DIMENSIONS for f in bbob.FUNCTIONS]
    def bbob_scores(prefix, names):
        return {m: read_runs(results / f"{prefix}-{m}.csv", settings, bbob.RUNS, "dimension") for m in names}

    scores = bbob_scores("bbob", METHODS + methods if adaptive else METHODS)
    with tarfile.open(source / "bipop.tgz") as archive:
        bounds = [list(map(median_error, zip(*bbob.bipop(archive, f, d)))) for f, d in settings]
    for method in methods:
        for name, values in scores.items():
            if name != method:
                print("BBOB", bbob.BUDGET, method, name, *interval_counts(scores[method], values, values), sep=",")
        print("BBOB", bbob.BUDGET, method, "BIPOP", *interval_counts(scores[method], *zip(*bounds)), sep=",")

    if adaptive:
        held = bbob_scores("held", ("de_dpso", *methods))
        for method in methods:
            for name, values in held.items():
                if method != name:
                    print("BBOB-held", bbob.BUDGET, method, name,
                          *interval_counts(held[method], values, values), sep=",")
        tests = {m: family_test(held["ade_dpso"], held[m]) for m in ("ade", "ade_pso")}
        smallest = min(test[3] for test in tests.values())
        for name, (wins, ties, losses, p) in tests.items():
            adjusted = min(1., max(2 * smallest, p))
            print(f"Held-out families vs {name} {wins}/{ties}/{losses} p={p} Holm={adjusted}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    report(args.source, args.results, args.adaptive)
