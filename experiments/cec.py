import argparse
import ctypes
import subprocess
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from experiments import adaptive_de
from experiments.de_dpso import solve


FUNCTIONS = tuple(range(4, 31))
BUDGETS = (39900, 300000)
RUNS = 25
PROBLEMS = "BC-SOP/RDE26-SOP/rde26-sop/src/evolutionary_computation/problems/cec2017_sop"


def archive_id(function: int) -> int:
    if function not in FUNCTIONS:
        raise ValueError("Invalid multimodal CEC function")
    return function - 1


def checkpoint(budget: int, rows: np.ndarray) -> np.ndarray:
    if budget not in BUDGETS:
        raise ValueError("Invalid CEC checkpoint")
    if rows.shape != (1000, RUNS) or not np.isfinite(rows).all() or np.any(np.diff(rows, axis=0) > 0):
        raise ValueError("Expected 25 finite nonincreasing traces with 1000 checkpoints")
    return rows[budget // 300 - 1]


def rde_short(directory: Path, function: int, run: int) -> float:
    suite = (directory / PROBLEMS).resolve()
    solver = suite.parents[2] / "rdex_sandbox" / "rde26"
    seed = 20260601 + 1000 * archive_id(function) + run + 1
    trace = subprocess.check_output(
        [solver, str(function), str(seed), "39900", "30", "-100", "100", suite], text=True
    )
    calls, error = trace.splitlines()[132].split()
    if int(calls) != 39900:
        raise ValueError("Missing RDE26 checkpoint")
    return float(error)


def evaluator(directory: Path) -> Callable:
    library = ctypes.CDLL(str((directory / "cec.so").resolve()))
    data = (directory / PROBLEMS / "input_data").resolve(strict=True)
    for f in FUNCTIONS:
        files = [f"M_{f}_D30.txt", f"shift_data_{f}.txt"]
        if 11 <= f <= 20 or f >= 29:
            files.append(f"shuffle_data_{f}_D30.txt")
        for name in files:
            if not (data / name).is_file():
                raise FileNotFoundError(data / name)
    library.set_data.argtypes = [ctypes.c_char_p]
    library.set_data.restype = None
    library.set_data(bytes(data))
    buffer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    library.evaluate.argtypes = [ctypes.c_int, ctypes.c_int, buffer, buffer]
    library.evaluate.restype = None

    def evaluate(function, points):
        function = int(function)
        if function not in FUNCTIONS or points.shape[-1] != 30:
            raise ValueError("Expected a 30D multimodal CEC problem")
        values = np.empty(points.shape[:-1], dtype=np.float64)
        library.evaluate(function, values.size, np.ascontiguousarray(points), values)
        return values - 100 * function

    return evaluate


def sweep(directory: Path, functions: list[int], budget: int, method: str,
          history_dir: Path | None = None) -> None:
    if history_dir is not None:
        if method not in adaptive_de.METHODS:
            raise ValueError("Generation histories require an adaptive DE method")
        history_dir.mkdir(parents=True, exist_ok=True)
    print("function,budget,run,error")
    if method == "rde26":
        if budget != 39900:
            raise ValueError("Use the archived RDE26 results at 300000 evaluations")
        for function in functions:
            for run in range(RUNS):
                print(function, budget, run, rde_short(directory, function, run), sep=",", flush=True)
        return
    evaluate = evaluator(directory)
    seeds = jax.random.split(jax.random.key(46), RUNS)

    @jax.jit
    def trials(function, keys):
        def objective(point):
            return jax.pure_callback(evaluate, jax.ShapeDtypeStruct((), point.dtype),
                                     function, point, vmap_method="legacy_vectorized")

        return jax.vmap(lambda key: solve(
            objective, key, budget, hybrid=method != "dpso", repulsion=method != "de_pso"
        )[1])(keys)

    for function in functions:
        if method in adaptive_de.METHODS:
            history = [] if history_dir is not None else None
            _, values = adaptive_de.solve(lambda points: evaluate(function, points),
                                          46, budget, 30, 200., RUNS, method, history=history)
            if history is not None:
                trace = np.array([[calls, size, *errors] for calls, size, errors in history])
                np.save(history_dir / f"{method}-{budget}-{function}.npy", trace)
        else:
            values = np.asarray(trials(function, seeds))
        if not np.isfinite(values).all() or np.min(values) < -1e-8:
            raise ValueError(f"Invalid CEC errors on F{function}")
        for run, value in enumerate(values):
            print(function, budget, run, max(value, 0.0), sep=",", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--budget", type=int, choices=BUDGETS, required=True)
    parser.add_argument("--functions", type=int, nargs="+", choices=FUNCTIONS, default=FUNCTIONS)
    parser.add_argument("--method", choices=("dpso", "de_dpso", "de_pso", "rde26", *adaptive_de.METHODS), default="dpso")
    parser.add_argument("--history-dir", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    sweep(args.directory, args.functions, args.budget, args.method, args.history_dir)
