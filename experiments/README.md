# Adaptive search experiments

Run from the repository root after `uv sync`. The commands print CSV to standard output. The continuous sweep runs 16,200 optimizer trials on CPU.

```bash
uv run python -m unittest discover -s tests
uv run python -m experiments.continuous > continuous.csv
uv run python -m experiments.sorting > sorting.csv
```

## Continuous search

```python
import jax
import jax.numpy as jnp

from src.optimize import ADPSOConfig, adpso_run

config = ADPSOConfig(n_particles=40, n_dims=30, max_iters=1000)
init, run = jax.random.split(jax.random.key(42))
state, history = adpso_run(config, lambda x: jnp.sum(x**2), init, run)
```

Each particle uses global PSO until its personal record has gone 20 steps without improving. The mean Gaussian similarity to the leader and two adjacent personal records then sets the probability of activating the selector. The selector chooses among global PSO, radial repulsion, random direction, a difference of two personal records, and a one-coordinate restart. The latter four use the best personal record in a three-particle ring neighborhood as the social target. A restart redraws one coordinate inside the box and clears its velocity.

The swarm shares an epsilon-greedy bandit. It explores uniformly with probability 0.15 and otherwise chooses the highest smoothed success rate. Only activated particles contribute trials. A strict improvement in personal fitness counts as a success. Counts decay by 1% per step. The radial and random steps have an initial amplitude of `c3` times the domain width and decay quadratically. The other operators are independent of `c3`.

The five columns give final best objectives for PSO, fixed DPSO, scaled DPSO with quadratic decay, the same gated operator pool with uniform random choice, and adaptive choice. Every method receives 40,040 objective calls per run. All use the same 30 initialization and iteration key pairs from seed 42, normalized coordinates and double precision. Compare the median across runs within each function and dimension. Lower is better.

The CPU sweep used JAX 0.9.1. Counts below compare adaptive selection directly to each alternative across 108 function and dimension pairs, before rounding.

| Alternative | Adaptive wins | Ties | Adaptive losses |
|---|---:|---:|---:|
| Global PSO | 33 | 2 | 73 |
| Fixed DPSO | 83 | 0 | 25 |
| Scaled DPSO with decay | 68 | 0 | 40 |
| Uniform operator choice | 89 | 2 | 17 |

Learning helped relative to choosing operators at random. It still disrupted refinement on many smooth objectives. Adaptive selection beat PSO on 5 of 45 nominally unimodal settings and 28 of 63 multimodal settings. Scaled DPSO with decay beat PSO on 5 and 41, respectively. The adaptive method often reduced the accuracy penalty of the scaled method without recovering PSO precision. For example, on Sphere in 30 dimensions the median fell from 3.97e-6 to 4.80e-12, while PSO reached 1.97e-19.

## Allocation of program edits

The controller assigns half the agents to alternative edits. It groups agents by disagreement with the leader on at most 10% of visible tests and by whether personal progress has stalled for at least two rounds. For each group it estimates the difference between the alternative and ordinary rates of beating the frozen leader. Both rates start with one success and one failure. The learned policy ranks agents by this difference and allocates uniformly in 15% of rounds. The uniform control draws a random half every round. The shuffled policy uniformly permutes the learned selection. Because exactly half the agents are selected, every subset of that size is equally likely after permutation, regardless of the scores. Shuffled is a second realization of the uniform control. Its results provide another sample of the same allocation rule.

The sorting experiment evaluates all binary inputs, with 512 paired initial populations per task, eight agents and 64 rounds after initialization. An ordinary proposal copies one instruction between the personal and global programs or samples a uniform instruction with probability 0.25. An alternative writes an instruction distinct from both parents at that slot. The score is the number of failing inputs. A run succeeds when the best program has no failures.

| Wires | Instructions | Uniform | Shuffled | Learned |
|---:|---:|---:|---:|---:|
| 5 | 9 | 327 | 322 | **339** |
| 5 | 10 | **509** | 508 | 505 |
| 5 | 11 | 510 | **512** | 511 |
| 6 | 12 | 15 | 11 | **28** |
| 6 | 14 | 386 | 389 | **405** |

The six-wire gains warrant replication. For 14 instructions the paired difference against uniform allocation is 3.7 percentage points with an approximate 95% interval of −0.5 to 7.9 points. The interval uses 1.96 times the standard error of the paired success differences. These five comparisons are exploratory.

## Local SWE-bench Lite pilot

The runner targets two [SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite) test instances. It requires macOS with `sandbox-exec`, a local Ollama server with `qwen2.5-coder:7b`, and a clean disposable SymPy checkout. Before generation the verifier checks the Git revision, compares the source and test files with their committed versions and requires the expected baseline failure mask. Each check imports the proposed module in a fresh restricted Python process. Use an isolated machine without secrets. The task file and function are supplied to the agents, so this pilot evaluates localized editing.

Prepare a Python environment with `uv venv --python 3.9 /tmp/dpso-env` and `uv pip install --python /tmp/dpso-env/bin/python mpmath==1.2.1 pytest==7.4.4 hypothesis`. For each instance, use a Git checkout at the revision below and put only its `problem_statement` in the issue file. Run one policy at a time. This example produces three JSONL files with one prediction per issue in each file.

```bash
for policy in learned uniform shuffled; do
    for task in 18835 20154; do
        uv run python -m experiments.swe_lite "$task" "/path/to/sympy-$task" \
            "/path/to/$task.txt" /tmp/dpso-env --policy "$policy" || exit 1
    done > "predictions-$policy.jsonl"
done
```

| Issue | Base commit | Output format |
|---|---|---|
| sympy__sympy-18835 | `516fa83e69caf1e68306cfc912a13f36c434d51c` | Replacement for `uniq` |
| sympy__sympy-20154 | `bdb49c4abfb35554a3c8ce761696ffff3bb837fe` | Text replacements in `partitions` |

Each policy receives four agents and four rounds, including a common initial assignment. There are 16 generation slots per issue and policy, each capped at 320 generated tokens with a 4,096-token context. Seeds run from 42 to 57. Identical prompts and seeds can reuse responses and count against the same budget. Actual token consumption varies. An invalid edit consumes its slot. The leader minimizes visible failures, breaking ties by function length. The original body remains eligible. Use one policy per prediction file for the [official evaluation harness](https://www.swebench.com/SWE-bench/guides/evaluation/).

In the local pilot we applied the benchmark test patch only after freezing the outputs and ran the listed tests directly. All three policies retained the original function on 18835, failing the bug test and passing 41 regression tests. On 20154 the first ordinary proposal in the shared initial round already passed both held-out bug tests and all 40 regression tests. That proposal was the shuffled policy's final patch. Benchmark success therefore preceded learned allocation. The later difference concerned the additional visible check for independent dictionaries with `size=True`. The learned and uniform policies fixed that case, while the shuffled policy left it unresolved. These are local checks on two issues, insufficient for an official benchmark score or a ranking of coding agents.
