# Multimodal optimization benchmark

The main comparisons use the 20 functions tagged `multimodal` in the registry, in 10, 30 and 50 dimensions. We selected this group after examining a broader sweep. Results describe these 60 settings. The other functions remain available for individual use.

Run from the repository root after `uv sync`. Each method uses 30 runs per setting and 40,040 evaluations per run. The first comparison uses seed 43 and covers seven methods. The factorial and adaptive operator selection sweeps use seed 42.

```bash
uv run python -m unittest discover -s tests
uv run python -m experiments.refinement > refinement.csv
uv run python -m experiments.baselines > baselines.csv
uv run python -m experiments.compare refinement.csv baselines.csv > comparisons.csv
uv run python -m experiments.factorial > factorial.csv
uv run python -m experiments.continuous > continuous.csv
```

## Competition comparisons and differential evolution

The opt-in hybrid alternates a DPSO step with a differential evolution generation on the personal records. From each record it moves toward a random member of the best fifth and adds a scaled difference between two other records. Both terms use the same per-particle uniform factor in [0.4, 0.9]. Binomial crossover has probability 0.9 with one forced coordinate. Strict improvements replace the record and position and clear momentum. Rejections preserve the particle. The decay clock advances every generation. The hybrid replaces swarm calls within the existing budget.

For a deterministic objective on a symmetric box, `solve` returns the best physical point and score. Set `hybrid=False` for refined DPSO or keep the hybrid and set `repulsion=False` for the matched PSO control.

```python
import jax
from experiments.de_dpso import solve
from src.utils._functions import MULTIMODAL_BENCHMARKS

jax.config.update("jax_enable_x64", True)
bench = next(b for b in MULTIMODAL_BENCHMARKS if b.name == "Rastrigin")
point, score = solve(bench.fn, jax.random.key(46), 40040, hybrid=True, dimension=30, width=10.24)
```

### Reproduce Table 6 and the BBOB comparison

The following commands download pinned [CEC 2026 competition files](https://github.com/P-N-Suganthan/2026-CEC), [ATDE results](https://github.com/charilog/optimsolution/tree/OptimSolutionV58) and [COCO data](https://coco-platform.org/testsuites/bbob/data-archive.html), verify SHA-256 digests, compile the CEC evaluator and two external solvers, and run the study. Use a C++17 toolchain, curl, shasum, unzip and uv. COCO is installed only in the benchmark environment. Run from the repository root. All generated files stay under `output/`.

```bash
set -eu
data="$PWD/output/cec/source"
out="$PWD/output/cec"
bash experiments/prepare_cec.sh "$data"
(cd "$data/BC-SOP/RDE26-SOP/rde26-sop/src/evolutionary_computation/problems/cec2017_sop" && "$data/de2" > "$out/de2.log")
uv run --frozen python -m experiments.cec "$data" --budget 39900 --method rde26 > "$out/rde26-39900.csv"
for method in dpso de_dpso de_pso; do
    for budget in 39900 300000; do
        uv run --frozen python -m experiments.cec "$data" --method "$method" --budget "$budget" > "$out/$method-$budget.csv"
    done
    uv run --frozen --with coco-experiment==2.8.4 python -m experiments.bbob --method "$method" > "$out/bbob-$method.csv"
done
uv run --frozen python -m experiments.competition "$data" "$out" > "$out/results.csv"
```

- **CEC.** Use F4–F30 in 30 dimensions, including the hybrid and composition groups. The distributed files skip F2, so the filename index is one less than the evaluator ID. Each swarm uses 25 runs with seed 46. Subtract 100 times the evaluator ID. The archived RDE26, RDEx and L-SRTDE runs and our DE-2LS source run have 25 columns. We point DE-2LS at the bundled CEC evaluator and disable its separate timing loop. The 30 ATDE runs per function are published final errors only.
- **Budget.** Each swarm uses 40 particles, reserves the final quarter for refinement and rounds down to complete swarm batches. Refinement gets 9,980 calls at 39,900 and 75,000 at 300,000. The 39,900 checkpoint is row 133 of runs scheduled for 300,000 calls. The separate RDE26 short run uses the actual F4–F30 IDs, the solver's seed formula with the compressed index and a horizon of 39,900. Only its row 133 is used. Rows after the configured horizon can contain padding.
- **BBOB.** Use F15–F24 at 10 and 20 dimensions, instances 1–5 with three runs each and seed 47. The swarm searches within [-5, 5] per coordinate. BIPOP-CMA-ES was free to leave this box. For its archived runs, bracket the median error at 40,040 calls using logged incumbent errors on either side. Early solved runs stay at zero. Overlapping intervals without an exact tie count as unresolved.
- **Scoring.** Errors up to 1e-8 count as zero. Round medians to six significant digits for the precision of the external logs. Count lower, equal and higher medians across settings. These are descriptive comparisons, separate from the official competition ranking.

| Comparator | Hybrid at 39,900 | Hybrid at 300,000 |
|---|---:|---:|
| Refined DPSO | **21**/0/6 | **21**/0/6 |
| Same hybrid without repulsion | **20**/1/6 | **20**/1/6 |
| RDE26 configured for 39,900 | 1/0/**26** | — |
| RDE26 checkpoint / final | 13/0/**14** | 0/3/**24** |
| DE-2LS checkpoint / final | **21**/0/6 | 0/2/**25** |
| RDEx checkpoint / final | **21**/0/6 | 0/3/**24** |
| L-SRTDE checkpoint / final | **22**/0/5 | 0/3/**24** |
| ATDE | — | 0/3/**24** |

On BBOB the hybrid scores **14**/2/4 against refined DPSO, **15**/3/2 against the same hybrid without repulsion and 3/0/**17** against BIPOP-CMA-ES. All comparisons were resolved. The hybrid was designed after inspecting the CEC comparison with refined DPSO.

### Adaptive DE and stagnation-triggered repulsion

Use the competition files and results above. The three variants share the same initial population of 12 times the dimension, a six-slot memory of successful mutation and crossover parameters, an archive of displaced records and a linear reduction to six survivors. All calls go to population search. These settings define our own adaptive DE control, inspired by [SHADE](https://doi.org/10.1109/CEC.2013.6557555) and [L-SHADE](https://doi.org/10.1109/CEC.2014.6900380).

- `ade` uses only DE.
- `ade_pso` chooses between DE and PSO per target using exponentially smoothed improvement rates. The probability of PSO stays between 5% and 50%.
- `ade_dpso` also enables the Gaussian repulsion term on swarm proposals after ten failed trials for that record. A strict improvement resets its counter.

For a batch objective use `experiments.adaptive_de.solve(objective, seed, budget, dimension, width, runs, method)`. The objective receives physical points of shape `(runs, batch, dimension)` in a box centered at zero and returns one score per point. The solver returns one best point and value per run. The number of trials per generation varies.

```bash
for method in ade ade_pso ade_dpso; do
    for budget in 39900 300000; do
        uv run --frozen python -m experiments.cec "$data" --method "$method" --budget "$budget" \
            --history-dir "$out/history" > "$out/$method-$budget.csv"
    done
    uv run --frozen --with coco-experiment==2.8.4 python -m experiments.bbob --method "$method" > "$out/bbob-$method.csv"
done
for method in ade ade_pso ade_dpso de_dpso; do
    uv run --frozen --with coco-experiment==2.8.4 python -m experiments.bbob --method "$method" --held-out > "$out/held-$method.csv"
done
uv run --frozen python -m experiments.competition "$data" "$out" --adaptive > "$out/adaptive.csv"
```

The optional CEC histories store one row per generation in `history/{method}-{budget}-{function}.npy`. The columns are evaluations used, population remaining and each run's best error. Initialization and the final partial generation both count. NumPy uses seed 46 for CEC and 47 for the original BBOB instances. Swarm motion uses a separate stream seeded with `[seed, 1]`.

The held-out comparison uses BBOB instances 6–10 with seed 48, three trials per instance. We kept the design fixed across both sets. The report prints two exact two-sided sign tests to standard error with Holm correction for comparing the guided method to each adaptive control. Each family votes once by summing signs across dimensions. Split votes and double ties drop out. This check covers new instances of the same ten functions. The BIPOP archive covers only instances 1–5.

## Additional baselines

The baseline sweep uses 1,001 batches of 40 points, with no early stopping, restarts or local refinement. All methods use the same normalized box `[lb / width, ub / width]` and evaluate `f(width * x)`, where `width = ub - lb`. DE and CMA-ES reflect only out-of-bounds coordinates. In-bounds values pass through unchanged.

- **Random search** samples each batch uniformly and independently.
- **Differential evolution** uses DE/rand/1/bin with mutation factor 0.5, crossover probability 0.9, a forced mutant coordinate, three distinct donors excluding the target, and synchronous selection. The initial population counts as one batch.
- **CMA-ES** uses a full covariance matrix, 20 parents with positive logarithmic weights, a uniform initial mean and initial step size 0.2. The covariance and path updates use the repaired points. The mean advances by the current step size times the weighted normalized displacement. The sampling and whitening eigenvalue floor is `1e-30`, and step size stays within `[1e-14, 1]`.

The comparison joins the CSVs by function, dimension and run index. It rejects incomplete, duplicated or nonfinite results. Each output row compares the unrounded medians over the same 30 run indices for two methods. A win favors the first method. The last three columns also count ties within the tolerance defined below. The initial distributions differ across algorithms.

Each cell below counts wins, ties and losses for the named DPSO variant against the baseline over 60 settings. Bold marks the larger of the win and loss counts.

| Baseline | Scaled DPSO with decay | Refined DPSO | Refined DPSO with tolerance |
|---|---:|---:|---:|
| Uniform search | **60**/0/0 | **60**/0/0 | **60**/0/0 |
| Differential evolution | 26/0/**34** | **40**/4/16 | **35**/10/15 |
| CMA-ES | 21/0/**39** | **32**/6/22 | **23**/18/19 |

## Multi-swarm DPSO and adaptive refinement

After generating `refinement.csv` and `baselines.csv` above, run the following from the same directory.

```bash
uv run python -m experiments.multiswarm > multiswarm.csv
uv run python -m experiments.multiswarm --transformed > transformed.csv
uv run python -m experiments.multiswarm --report . > variants.csv
uv run python -m experiments.multiswarm --transformed --report . > validation.csv
```

The runner recomputes refined DPSO (`fixed`) as a control. Here “fixed” refers to the 750-update switch time. All DPSO variants use normalized amplitude `0.1 * max(1 - t / 750, 0)^2` at zero-based update `t`. Seed 43 matches the original comparison. The runner maps over seeds sequentially to execute only the selected branches. Different floating-point reduction orders can change individual scores from the earlier vectorized run. The combined method has the same win, tie and loss counts against both implementations of the control when using the tolerance.

- `multi` uses four groups of ten particles for 375 updates. Each group's best personal record drives its social term, similarity gate and repulsion direction. The swarm tracks a global best throughout and shares it after the groups merge.
- `adaptive` uses one leader. At updates 625 and 750, continue only if the objective decrease over the last 125 updates exceeds half the previous block's decrease. Switch to local refinement otherwise, or at 875 at the latest.
- `combined` applies both changes. `combined_pso` uses the same policy with zero repulsion. The three `_calls` columns record local evaluations for these adaptive policies. Initialization costs 40 calls. Each swarm update costs 40 more. The local budget is 15,000, 10,000 or 5,000 calls, so every run totals 40,040.

The transformed check uses seed 45 and one new shift and rotation per dimension for Rastrigin, Ackley, Griewank, Salomon and Pinter. Each objective is `f(Q @ (x - shift))` in physical coordinates. The shift lies within 15% of the domain width from the origin. The rotation preserves orientation. Salomon is radial, so only the shift affects it. These are new instances of known functions. Each comparison uses 30 runs per setting and the same tolerance as the original study.

To reproduce the exploratory pilot, which continued after any strict improvement, use the following commands. The transformed pilot uses different shifts, rotations and optimizer seeds.

```bash
mkdir -p pilot
uv run python -m experiments.multiswarm --pilot > pilot/multiswarm.csv
uv run python -m experiments.multiswarm --pilot --transformed > pilot/transformed.csv
uv run python -m experiments.multiswarm --pilot --report . > pilot/variants.csv
uv run python -m experiments.multiswarm --pilot --transformed --report . > pilot/validation.csv
```

On the original suite, the grouped pilot waited until update 875 in 1,693 of 1,800 runs and scored 19/13/28 against fixed-schedule refined DPSO. With the slowdown rule the counts at updates 625, 750 and 875 were 1,069, 402 and 329, respectively.

The table counts wins, ties and losses for the first method. D+ is the single-leader control with 10,000 refinement calls. Matched PSO uses both changes with zero repulsion. Bold marks the larger count of wins or losses.

| Comparison | Original | With tolerance | Transformed | With tolerance |
|---|---:|---:|---:|---:|
| Multiple leaders vs. D+ | 20/14/**26** | 17/21/**22** | 3/3/**9** | 3/3/**9** |
| Adaptive refinement vs. D+ | 10/24/**26** | 5/35/**20** | 3/9/3 | 2/11/2 |
| Combined vs. D+ | 19/13/**28** | 16/20/**24** | 4/3/**8** | 4/3/**8** |
| Combined vs. matched PSO | **34**/14/12 | **31**/20/9 | **9**/4/2 | **9**/4/2 |
| Combined vs. standard PSO | **49**/5/6 | **43**/11/6 | **9**/1/5 | **8**/2/5 |
| Combined vs. refined PSO | **35**/11/14 | **31**/17/12 | **7**/3/5 | **7**/3/5 |
| Combined vs. DE | **38**/4/18 | **33**/10/17 | 5/1/**9** | 5/1/**9** |
| Combined vs. CMA-ES | **31**/5/24 | 20/19/**21** | 4/0/**11** | 2/2/**11** |
| D+ vs. DE | **40**/4/16 | **35**/10/15 | 7/1/7 | 7/1/7 |
| D+ vs. CMA-ES | **32**/6/22 | **23**/18/19 | 4/0/**11** | 2/2/**11** |

## Covariance-aware DPSO

This experiment keeps a single leader, 750 swarm updates and 10,000 refinement calls. It tests two changes independently. The covariance gate measures record distances in the learned metric and keeps repulsion radial. The second change fits the refinement parabolas along the principal directions of the final record covariance estimate.

For a single run, supply a deterministic scalar objective in normalized coordinates. The result is a normalized point and its score. Set `covariance_gate=False` or `rotated=False` to turn off either change.

```python
import jax
from experiments.covariance import run
from src.optimize import DPSOConfig
from src.utils._functions import MULTIMODAL_BENCHMARKS

jax.config.update("jax_enable_x64", True)
bench = MULTIMODAL_BENCHMARKS[0]
width = bench.ub - bench.lb
config = DPSOConfig(40, 30, 1000, lb=bench.lb / width, ub=bench.ub / width, c3=0.1)
point, score = run(config, lambda x: bench.fn(width * x), jax.random.key(43))
physical_point = width * point
```

After generating `baselines.csv` and `transformed.csv` above, run these commands in the same directory.

```bash
for suite in original shifted transformed; do
    uv run python -m experiments.covariance --suite "$suite" > "covariance_${suite}.csv"
    uv run python -m experiments.covariance --suite "$suite" --report . > "covariance_${suite}_comparisons.csv"
done
```

- `original` uses all 60 settings and seed 43. Both smaller suites use the same 15 shifts and seed 45. `shifted` evaluates `f(x - shift)`. `transformed` evaluates `f(Q @ (x - shift))`. The last six rows of its report compare each method with its own shifted control. These instances reuse the multi-swarm study.
- Every 25 updates, normalize the empirical covariance of personal records to trace `d`, using the identity for zero trace. Starting from the identity, mix 80% of the previous matrix, 10% identity and 10% normalized covariance. Refresh once more at the switch. Use eigenvectors in descending eigenvalue order for all refinement rounds. Discard clipped pairs from interpolation while retaining all probes for selection.
- `reference` is fixed-schedule refined DPSO. `gate` and `axes` change just the gate or refinement basis. `combined` enables both. `pso_refined` and `pso_axes` use zero repulsion with coordinate or principal directions. Methods with the same swarm share a prefix, then refine independently. Each method is charged 40,040 evaluations including initialization.

D+ denotes the reference. Cells count wins, ties and losses of the first method. Bold marks the larger of wins and losses. Dashes indicate comparisons we did not run.

| Comparison | Original | With tolerance | Shift only | With tolerance | Shift and rotation | With tolerance |
|---|---:|---:|---:|---:|---:|---:|
| Gate vs. D+ | 21/18/21 | 14/27/**19** | 2/6/**7** | 2/6/**7** | 5/4/**6** | 5/4/**6** |
| Axes vs. D+ | 7/15/**38** | 4/25/**31** | 2/7/**6** | 1/10/**4** | **4**/9/2 | **4**/10/1 |
| Both vs. D+ | 14/12/**34** | 11/20/**29** | 2/5/**8** | 2/6/**7** | 5/4/**6** | 5/4/**6** |
| Both vs. PSO with axes | **42**/7/11 | **40**/13/7 | **12**/2/1 | **11**/3/1 | **8**/2/5 | **8**/2/5 |
| Both vs. refined PSO | **34**/8/18 | **32**/14/14 | **9**/4/2 | **9**/5/1 | **8**/2/5 | **8**/2/5 |
| Both vs. DE | **37**/4/19 | **32**/10/18 | — | — | 6/1/**8** | 6/1/**8** |
| Both vs. CMA-ES | 28/4/28 | 22/14/**24** | — | — | 4/0/**11** | 2/2/**11** |

For both D+ and the joint variant, adding rotation to the shifted problems worsened nine medians, tied five and improved one. Three of the four wins for principal directions alone on rotated instances came from Pinter. The original coordinate refinement remains the default.

## Factorial comparison in the paper

The factorial runner uses 30 paired runs from seed 42 for each of 20 functions at 10, 30 and 50 dimensions. It saves one `output/multimodal/factorial/<function>-<dimension>.npz` per setting. Each array holds the best objective after each swarm update, with shape `(30, 1000)`. All conditions share the same initial positions and iteration keys.

| Array | Initial normalized amplitude | Schedule |
|---|---:|---|
| `pso` | 0 | Constant |
| `fixed` | 1 / box width | Constant |
| `decay` | 1 / box width | Quadratic decay |
| `scaled` | 0.1 | Constant |
| `scaled_decay` | 0.1 | Quadratic decay |

For Table 1, use rows of `factorial.csv` with `baseline=pso`. Each comparison uses the unrounded median over runs at zero-based columns 99 and 999 of the same histories. A win means a strictly lower median for the named method. The rows with `baseline=fixed` and `baseline=scaled` isolate the effect of decay at each amplitude.

## Adaptive operator selection

```python
import jax
import jax.numpy as jnp

from src.optimize import ADPSOConfig, adpso_run

config = ADPSOConfig(n_particles=40, n_dims=30, max_iters=1000)
init, run = jax.random.split(jax.random.key(42))
state, history = adpso_run(config, lambda x: jnp.sum(x**2), init, run)
```

Each particle uses global PSO until its personal record has gone 20 steps without improving. The mean Gaussian similarity to the leader and two adjacent personal records then sets the probability of activating the selector. The selector chooses among global PSO, radial repulsion, random direction, a difference of two personal records, and a one-coordinate restart. The latter four use the best personal record in a three-particle ring neighborhood as the social target. A restart redraws one coordinate inside the box and clears its velocity.

Each iteration splits one key into ten distinct child keys. The first three retain the cognitive, social and repulsion draws from DPSO. The remaining seven supply the proposal and selection draws.

The swarm shares an epsilon-greedy bandit. It explores uniformly with probability 0.15 and otherwise chooses the highest smoothed success rate. Only activated particles contribute trials. A strict improvement in personal fitness counts as a success. Counts decay by 1% per step. The radial and random steps have an initial amplitude of `c3` times the domain width and decay quadratically. The other operators are independent of `c3`.

The five columns give final best objectives for PSO, fixed DPSO, scaled DPSO with quadratic decay, the same gated operator pool with uniform random choice, and adaptive choice. Every method receives 40,040 objective calls per run. All use the same 30 initialization and iteration key pairs from seed 42, normalized coordinates and double precision. Compare the median across runs within each function and dimension. Lower is better.

The CPU sweep used JAX 0.9.1. Counts below compare adaptive selection directly to each alternative across 60 function and dimension pairs, before rounding.

| Alternative | Adaptive wins | Ties | Adaptive losses |
|---|---:|---:|---:|
| Global PSO | **34** | 0 | 26 |
| Fixed DPSO | **43** | 0 | 17 |
| Scaled DPSO with decay | 27 | 0 | **33** |
| Uniform operator choice | **50** | 0 | 10 |

Adaptive selection beat uniform operator choice in 50 settings. Scaled DPSO with decay beat PSO more often, winning 41 settings against 34 for adaptive selection.

## Local refinement at a fixed budget

The refinement sweep uses seed 43. It compares PSO and scaled DPSO with quadratic decay, each with and without local refinement. All four methods start with the same 40 particles.

- **Full swarm** uses 1,000 updates. The PSO control sets the modulation amplitude to zero.
- **With refinement** uses 750 updates and spends the remaining 10,000 calls around the best point. For DPSO, decay spans the 750 swarm updates. Both refined methods use identical local search.

Each round probes both directions on every axis and evaluates one joint step from quadratic interpolation. Only positive curvature with two unclipped probes contributes to the joint step. The best strict improvement survives. The radius starts at 5% of the box width and shrinks geometrically by a factor of 10⁻¹⁴ over all full rounds. Any remaining calls probe the positive axes in order, then the negative axes. The search uses objective values and bounds alone.

The first method wins when its unrounded median objective is lower. DPSO uses scaled repulsion and quadratic decay.

| Comparison | Wins | Ties | Losses |
|---|---:|---:|---:|
| DPSO vs. PSO | **41** | 0 | 19 |
| Refined DPSO vs. DPSO | **44** | 0 | 16 |
| Refined PSO vs. PSO | **50** | 7 | 3 |
| Refined DPSO vs. PSO | **53** | 5 | 2 |
| Refined DPSO vs. refined PSO | **43** | 10 | 7 |

Treating differences of at most `1e-10 * max(1, abs(a), abs(b))` between medians as ties gives 39 wins, 17 ties and 4 losses for refined DPSO against refined PSO.
