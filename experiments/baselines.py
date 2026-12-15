import jax
import jax.numpy as jnp
import numpy as np

from src.utils._functions import MULTIMODAL_BENCHMARKS, BenchmarkFunction


POPULATION = 40
BATCHES = 1001


def random_search(score, dimension, seed, batches, lb=0.0, ub=1.0):
    def step(best, key):
        points = jax.random.uniform(key, (POPULATION, dimension), minval=lb, maxval=ub)
        return jnp.minimum(best, score(points).min()), None

    return jax.lax.scan(step, jnp.inf, jax.random.split(seed, batches))[0]


def donors(key, size):
    ranks = jax.random.uniform(key, (size, size)) - jnp.eye(size)
    return jax.lax.top_k(ranks, 3)[1]


def reflect(points, lb=0.0, ub=1.0):
    width = ub - lb
    offset = jnp.mod(points - lb, 2 * width)
    folded = jnp.where(offset <= width, lb + offset, ub - (offset - width))
    return jnp.where((points >= lb) & (points <= ub), points, folded)


def differential_evolution(score, dimension, seed, batches, lb=0.0, ub=1.0):
    init, run = jax.random.split(seed)
    population = jax.random.uniform(
        jax.random.split(init)[0], (POPULATION, dimension), minval=lb, maxval=ub
    )

    def step(state, key):
        points, values = state
        select, cross, force = jax.random.split(key, 3)
        a, b, c = donors(select, POPULATION).T
        mutant = reflect(points[a] + 0.5 * (points[b] - points[c]), lb, ub)
        mask = jax.random.uniform(cross, points.shape) < 0.9
        slots = jax.random.randint(force, (POPULATION,), 0, dimension)
        mask = mask.at[jnp.arange(POPULATION), slots].set(True)
        trial = jnp.where(mask, mutant, points)
        fitness = score(trial)
        winners = jnp.where((fitness <= values)[:, None], trial, points)
        return (winners, jnp.minimum(values, fitness)), None

    initial = population, score(population)
    (_, values), _ = jax.lax.scan(step, initial, jax.random.split(run, batches - 1))
    return values.min()


def cma_es(score, dimension, seed, batches, lb=0.0, ub=1.0):
    d = dimension
    mu = POPULATION // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    effective = 1 / (weights @ weights)
    cc = (4 + effective / d) / (d + 4 + 2 * effective / d)
    cs = (effective + 2) / (d + effective + 5)
    c1 = 2 / ((d + 1.3) ** 2 + effective)
    cmu = min(1 - c1, 2 * (effective - 2 + 1 / effective) / ((d + 2) ** 2 + effective))
    damping = 1 + 2 * max(0, np.sqrt((effective - 1) / (d + 1)) - 1) + cs
    chi = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d ** 2))

    def step(state, data):
        mean, sigma, covariance, ps, pc, best = state
        t, key = data
        eigenvalues, basis = jnp.linalg.eigh(covariance)
        scales = jnp.sqrt(jnp.maximum(eigenvalues, 1e-30))
        noise = jax.random.normal(key, (POPULATION, d))
        points = reflect(mean + sigma * ((noise * scales) @ basis.T), lb, ub)
        values = score(points)
        elite = points[jnp.argsort(values)[:mu]]
        steps = (elite - mean) / sigma
        shift = weights @ steps
        next_mean = mean + sigma * shift
        whitened = basis @ ((basis.T @ shift) / scales)
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * effective) * whitened
        length = jnp.linalg.norm(ps)
        threshold = (1.4 + 2 / (d + 1)) * chi * jnp.sqrt(1 - (1 - cs) ** (2 * (t + 1)))
        active = length < threshold
        pc = (1 - cc) * pc + active * np.sqrt(cc * (2 - cc) * effective) * shift
        retain = 1 - c1 - cmu + (~active) * c1 * cc * (2 - cc)
        covariance = retain * covariance + c1 * jnp.outer(pc, pc) + cmu * (steps.T * weights) @ steps
        sigma = jnp.clip(sigma * jnp.exp(cs / damping * (length / chi - 1)), 1e-14, 1.0)
        return (next_mean, sigma, covariance, ps, pc, jnp.minimum(best, values.min())), None

    init, run = jax.random.split(seed)
    mean = jax.random.uniform(init, (d,), minval=lb, maxval=ub)
    initial = mean, 0.2, jnp.eye(d), jnp.zeros(d), jnp.zeros(d), jnp.inf
    data = jnp.arange(batches), jax.random.split(run, batches)
    final, _ = jax.lax.scan(step, initial, data)
    return final[-1]


def compare(bench: BenchmarkFunction, dimension: int, seeds: jax.Array) -> np.ndarray:
    width = bench.ub - bench.lb
    lb, ub = bench.lb / width, bench.ub / width

    def score(points):
        return jax.vmap(bench.fn)(width * points)

    def trial(seed):
        return jnp.stack([search(score, dimension, seed, BATCHES, lb, ub)
                          for search in (random_search, differential_evolution, cma_es)])

    return np.asarray(jax.jit(jax.vmap(trial))(seeds))


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    seeds = jax.random.split(jax.random.key(43), 30)
    print("function,dimension,run,random,de,cma_es")
    for dimension in (10, 30, 50):
        for benchmark in MULTIMODAL_BENCHMARKS:
            scores = compare(benchmark, dimension, seeds)
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite scores for {benchmark.name} at {dimension}D")
            for run, row in enumerate(scores):
                print(benchmark.name, dimension, run, *row, sep=",", flush=True)
