# Numerical optimization experiments

Run from the repository root after `uv sync`. The two sweeps print CSV to standard output. They run 16,200 and 12,960 optimizer trials, respectively.

```bash
uv run python -m unittest discover -s tests
uv run python -m experiments.continuous > continuous.csv
uv run python -m experiments.refinement > refinement.csv
```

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

## Local refinement at a fixed budget

The second sweep uses seed 43 for a fresh set of 30 paired runs on each of the same 108 settings. It compares PSO and scaled DPSO with quadratic decay, each with and without local refinement. All four methods start with the same 40 particles and use 40,040 objective evaluations per run. Compare methods within this sweep because the seeds differ from the first experiment.

- **Full swarm** uses 1,000 updates. The PSO control sets the modulation amplitude to zero.
- **With refinement** uses 750 updates and spends the remaining 10,000 calls around the best point. For DPSO, decay spans the 750 swarm updates. Both refined methods use identical local search.

Each round probes both directions on every axis and evaluates one joint step from quadratic interpolation. Only positive curvature with two unclipped probes contributes to the joint step. The best strict improvement survives. The radius starts at 5% of the box width and shrinks geometrically by a factor of 10⁻¹⁴ over all full rounds. Any remaining calls probe the positive axes in order, then the negative axes. The search uses objective values and bounds alone.

Each cell counts wins, ties and losses of the first method against the second by unrounded median objective. Bold marks the larger of the win and loss counts. DPSO uses scaled repulsion and quadratic decay.

| Comparison | Unimodal | Multimodal | All |
|---|---:|---:|---:|
| DPSO vs. PSO | 6/0/**39** | **41**/0/22 | 47/0/**61** |
| Refined DPSO vs. DPSO | **39**/0/6 | **47**/0/16 | **86**/0/22 |
| Refined PSO vs. PSO | **30**/1/14 | **52**/8/3 | **82**/9/17 |
| Refined DPSO vs. PSO | **30**/1/14 | **55**/6/2 | **85**/7/16 |
| Refined DPSO vs. refined PSO | 14/3/**28** | **43**/13/7 | **57**/16/35 |

The matched comparison gives refined DPSO 57 wins, 16 ties and 35 losses. Its advantage comes from the multimodal group. Treating differences of at most `1e-10 * max(1, abs(a), abs(b))` between medians as ties gives 41 wins, 55 ties and 12 losses. These comparisons reuse the same functions with new random draws. The standard PSO and DPSO implementations are unchanged.
