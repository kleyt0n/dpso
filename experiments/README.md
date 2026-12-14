# Multimodal optimization benchmark

All runners use the 20 functions tagged `multimodal` in the registry, in 10, 30 and 50 dimensions. We selected this group after examining a broader sweep. Results describe these 60 settings. The other functions remain available for individual use.

Run from the repository root after `uv sync`. Each method uses 30 runs per setting and 40,040 evaluations per run. The first comparison uses seed 43 and covers seven methods. The factorial and adaptive sweeps use seed 42.

```bash
uv run python -m unittest discover -s tests
uv run python -m experiments.refinement > refinement.csv
uv run python -m experiments.baselines > baselines.csv
uv run python -m experiments.compare refinement.csv baselines.csv > comparisons.csv
uv run python -m experiments.factorial > factorial.csv
uv run python -m experiments.continuous > continuous.csv
```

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
