---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# ParisMC in BlackJAX: original algorithm and TRD extension

This tutorial shows how to run ParisMC in BlackJAX and how to use the TRD
extension. It is written for readers who use MCMC or nested sampling in
practice: the emphasis is on configuration, execution, diagnostics, and cost
rather than on introducing posterior or evidence calculations.

By the end, you will be able to:

1. run the corrected original ParisMC configuration through `init` and `step`;
2. construct every TRD setting explicitly and predict its evaluation bound;
3. compare posterior geometry, mode allocation, evidence error, and target
   evaluations on analytic examples; and
4. distinguish a longer original ParisMC run from the change in workflow made
   by TRD.

Sections 1--3 introduce the interfaces and budget. Section 4 is the central
10D experiment. The later targets stress high-dimensional mode allocation and
a curved ridge, then place those live examples beside the completed 18-target
benchmark.

- `blackjax.parismc(...)` runs the algorithm from the original ParisMC project.
- `blackjax.parismc.trd(...)` wraps ParisMC with tempered initialization and a relaxed defensive-importance-sampling finalizer.

We begin with a two-dimensional example whose exact answer is known. This lets us check the implementation directly. We then try several harder examples and compare three runs: original ParisMC, original ParisMC with more computation, and TRD.

> The 2D verification and the complete 10D original/TRD comparison run directly. The 10D cells are intended for a GPU; the progress bar makes the longer original ParisMC stage visible. On CPU, the full original configuration can take hours.

## Original ParisMC reference

This implementation follows the public [PARIS Monte Carlo repository](https://github.com/mx-Liu123/parismc) and its [Python package](https://pypi.org/project/parismc/). PARIS stands for **Parallel Adaptive Reweighting Importance Sampling**. If you use the original method, cite:

> Miaoxin Liu and Alvin J. K. Chua (2025), *Parallel Adaptive Reweighting Importance Sampling (PARIS)*, https://github.com/mx-Liu123/parismc.

The settings in the first example come from that project. BlackJAX provides the same sampling step through its standard `init` and `step` API. TRD is an extension in this repository, not part of the original ParisMC package.

```{code-cell}
from pathlib import Path
import sys
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from tqdm.auto import tqdm, trange

REPO = Path.cwd().resolve()
while REPO != REPO.parent and not (REPO / 'benchmarks' / 'parismc_modes').exists():
    REPO = REPO.parent
assert (REPO / 'benchmarks' / 'parismc_modes').exists(), 'Run this tutorial inside the repository.'
sys.path.insert(0, str(REPO))

import blackjax

print('BlackJAX:', blackjax.__version__)
print('JAX device:', jax.devices()[0])
```

## 1. Run original ParisMC on a separated mixture

A separated two-dimensional mixture makes the algorithm's job visible: it must discover both regions, assign them comparable posterior mass, and recover the integral over the unit square. We start from the original repository controls, then increase only the number of seeds, initial candidates, and iterations enough to make this small demonstration repeatable.

`original_corrected_config` returns an ordinary dictionary, so every effective setting remains inspectable and editable. BlackJAX rejects proposed points outside the unit cube; this is a correctness fix relative to the original implementation.

```{code-cell}
NDIM = 2
original_config = blackjax.parismc.original_corrected_config(
    NDIM, n_seed=20, init_cov_scale=0.01**2
)
original_config.update(lhs_num=20_000, max_iterations=2_000)
pd.Series(original_config, name='effective value').to_frame()
```

### Define, run, and check the mixture

The two components have equal shape and sit well inside the unit square. Their finite-box integrals and one-dimensional marginals are computed directly, rather than estimated from another sampler. The plots therefore test the ParisMC posterior and `logZ` output against known references.

```{code-cell}
mixture_means = jnp.array([[0.3, 0.3], [0.7, 0.7]])
mixture_sigma = 0.1


def original_logdensity(x):
    difference = (x[None, :] - mixture_means) / mixture_sigma
    return jax.scipy.special.logsumexp(-0.5 * jnp.sum(difference**2, axis=1))


# Exact component integrals over [0, 1]^2.
sqrt_two_pi = np.sqrt(2.0 * np.pi)
normal_integrals = mixture_sigma * sqrt_two_pi * np.asarray(
    jax.scipy.special.ndtr((1.0 - mixture_means) / mixture_sigma)
    - jax.scipy.special.ndtr(-mixture_means / mixture_sigma)
)
component_integrals = np.prod(normal_integrals, axis=1)
reference_z = component_integrals.sum()
reference_logz = np.log(reference_z)

initial_covariance = jnp.broadcast_to(
    mixture_sigma**2 * jnp.eye(NDIM),
    (original_config["n_seed"], NDIM, NDIM),
)
algorithm = blackjax.parismc(
    original_logdensity,
    **original_config,
    external_seed_covariances=initial_covariance,
)

key = jax.random.key(42)
key, init_key = jax.random.split(key)
state = algorithm.init(jnp.full(NDIM, 0.5), init_key)
step = jax.jit(algorithm.step)
trace = []
for iteration in trange(original_config["max_iterations"], desc="Original ParisMC 2D"):
    key, step_key = jax.random.split(key)
    state, info = step(step_key, state)
    trace.append((iteration + 1, float(info.logZ), int(info.alive_count)))
trace = pd.DataFrame(trace, columns=["iteration", "logZ", "live processes"])

samples, weights = blackjax.parismc.weighted_samples(state)
samples, weights = np.asarray(samples), np.asarray(weights)
keep = np.isfinite(weights) & (weights > 0)
samples, weights = samples[keep], weights[keep]
weights = weights / weights.sum()

grid = np.linspace(0, 1, 400)
reference_marginals = []
for dimension in range(NDIM):
    other_dimension = 1 - dimension
    kernels = np.exp(
        -0.5 * ((grid[:, None] - np.asarray(mixture_means)[None, :, dimension]) / mixture_sigma) ** 2
    )
    reference_marginals.append(
        (kernels * normal_integrals[None, :, other_dimension]).sum(axis=1) / reference_z
    )

fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
axes[0].plot(trace.iteration, trace.logZ, label="ParisMC")
axes[0].axhline(reference_logz, color="black", linestyle="--", label="analytic")
axes[0].set(xlabel="iteration", ylabel="log Z", title="Evidence")
axes[0].legend()

axes[1].hist2d(samples[:, 0], samples[:, 1], bins=45, weights=weights, density=True)
axes[1].scatter(mixture_means[:, 0], mixture_means[:, 1], marker="x", color="red")
axes[1].set(xlabel="x0", ylabel="x1", title="Weighted posterior")

for dimension, axis in enumerate(axes[2:]):
    axis.hist(samples[:, dimension], bins=35, weights=weights, density=True, histtype="step", linewidth=1.8, label="ParisMC")
    axis.plot(grid, reference_marginals[dimension], "k--", label="analytic")
    axis.set(xlabel=f"x{dimension}", ylabel="density", title=f"Marginal {dimension + 1}")
    axis.legend()
fig.tight_layout()

nearest_mode = np.argmin(
    np.sum((samples[:, None, :] - np.asarray(mixture_means)[None, :, :]) ** 2, axis=2),
    axis=1,
)
recovered_mode_mass = np.bincount(nearest_mode, weights=weights, minlength=2)

pd.Series({
    "estimated log Z": trace.logZ.dropna().iloc[-1],
    "analytic log Z": reference_logz,
    "absolute log Z error": abs(trace.logZ.dropna().iloc[-1] - reference_logz),
    "posterior ESS": 1.0 / np.sum(weights**2),
    "mode 0 posterior mass": recovered_mode_mass[0],
    "mode 1 posterior mass": recovered_mode_mass[1],
    "target evaluations": int(state.total_evals),
})
```

## 2. Set up ParisMC for another target

For your own problem, provide a scalar JAX-compatible log density on `[0, 1]^d`. Transform physical parameters to the unit cube and include the corresponding Jacobian unless it is already represented by your prior transform.

For a larger problem, `original_recommended_config` applies the dimension and expected-mode guidance from the original project. It returns an ordinary dictionary, making the effective configuration easy to inspect, serialize, and override before constructing the algorithm.

```{code-cell}
ndim = 5
mean = jnp.full(ndim, 0.5)
scale = jnp.linspace(0.03, 0.12, ndim)

def logdensity(x):
    inside = jnp.all((x >= 0) & (x <= 1))
    log_likelihood = -0.5 * jnp.sum(((x - mean) / scale) ** 2)
    return jnp.where(inside, log_likelihood, -jnp.inf)

config = blackjax.parismc.original_recommended_config(
    ndim, expected_num_modes=1
)
paris = blackjax.parismc(logdensity, **config)
state = paris.init(mean, jax.random.key(1))
print('The same init/step loop shown above advances this state.')
pd.Series(config, name='effective value').to_frame()
```

## 3. Understand and configure the TRD extension

Here **TRD** means **Tempered initialization + ParisMC + Relaxed Defensive importance sampling**. ParisMC remains the adaptive middle stage; TRD changes how it is initialized and how its weighted output is finalized:

1. **Tempered initialization:** adaptive tempered SMC supplies dispersed seed positions and local covariance estimates. This reduces dependence on whether a finite Latin-hypercube scan hits every narrow or separated mode.
2. **ParisMC adaptation:** parallel local proposals adapt from those seeds. The final ParisMC state, weights, process histories, and evaluation count remain available.
3. **Relaxed defensive importance sampling:** the live processes define a Gaussian-mixture proposal, with a small uniform component preserving support over the unit cube. A pilot batch estimates a full covariance, two fresh adaptive batches improve the proposal, a separate two-batch draw supplies posterior candidates, and dimension-scaled random-walk MCMC relaxes resampled candidates. The fresh defensive-IS, MCMC, and adaptive-IS groups are combined in proportion to their measured ESS.

The original method can work well by itself, as the analytic example demonstrates. TRD is useful when the raw trace shows incomplete mode coverage, persistent weight concentration, or biased marginals on narrow, correlated, or multimodal targets. Tempering targets coverage; the finalizer targets the quality of the weighted posterior representation.

The later comparison also gives original ParisMC approximately the same number of target evaluations as TRD. This checks whether an observed improvement comes from the workflow or simply from spending more likelihood evaluations.

The configuration below is the standard policy used by the completed 18-target
benchmark. The dimension-dependent expressions are deliberately visible; no
preset or target-name switch is loaded. Tempering uses `128 * ndim` particles.
After removing the lowest-density 10 percent, standardized farthest-point
selection preserves geometrically separated seeds. Each seed covariance uses
nearby tempered particles, with 20 percent shrinkage toward its diagonal.

```{code-cell}
trd_config = blackjax.parismc.TRDConfig(
    n_seed=100,
    max_iterations=2_000,
    gamma=100,
    alpha=200,
    trail_size=500,
    lhs_num=100 + max(100 * ndim, 10 * ndim**2),
    merge_dist=0.5,
    merge_warmup_steps=10,
    merge_interval=1,
    evidence_fraction=0.25,
    merge_strategy="js",
    convergence_threshold=0.01,
    convergence_warmup=200,
    convergence_patience=8,
    reseed_enabled=True,
    reseed_live_threshold=8,
    reseed_stability_iterations=100,
    reseed_num_new_seeds=100,
    reseed_sigma=5.0,
    tempered=blackjax.parismc.TRDTemperedConfig(
        num_particles=128 * ndim,
        num_mcmc_steps=2,
        num_integration_steps=8,
        max_tempering_steps=60,
        target_ess=0.8,
        step_size=0.03,
        seed_selection_strategy="standardized_farthest",
        seed_quality_quantile=0.10,
        local_covariance_neighbours=None,
        local_covariance_shrinkage=0.20,
    ),
    finalizer=blackjax.parismc.TRDFinalizerConfig(
        num_importance_samples=None,
        num_mcmc_chains=None,
        num_mcmc_steps=10,
        random_walk_scale=None,
        uniform_proposal_weight=0.01,
        covariance_inflation=1.0,
        global_proposal_weight=0.1,
        use_local_laplace_covariances=False,
        stratified_component_sampling=True,
        systematic_resampling=True,
        use_component_local_mcmc=True,
        component_weight_exponent=1.0,
        local_covariance_inflation=1.0,
        local_covariance_jitter=1e-6,
        adaptive_full_covariance_is=True,
        max_mcmc_chains=2_000,
        evaluation_batch_size=4_096,
    ),
)
trd = blackjax.parismc.trd(logdensity, ndim=ndim, config=trd_config)
pd.Series({
    'tempered particles': trd_config.tempered.num_particles,
    'ParisMC processes': trd_config.n_seed,
    'ParisMC trail size': trd_config.trail_size,
    'maximum ParisMC iterations': trd_config.max_iterations,
    'requested MCMC steps': trd_config.finalizer.num_mcmc_steps,
    'effective MCMC steps': blackjax.parismc.trd_mcmc_steps(
        trd_config.finalizer.num_mcmc_steps, ndim
    ),
}, name='effective value').to_frame()
```

TRD resolves the finalizer only after observing the combined tempered
initialization and ParisMC exploration cost $E_X$. With the adaptive
full-covariance policy, let $n=\lfloor(E_X-1)/10\rfloor$. The pilot uses $n$ evaluations, the adaptive
proposal uses $2n$ fresh evaluations, and the independent posterior proposal
uses another $2n$. MCMC receives the remainder, uses at least $12d$ steps per
chain, and is capped at 2,000 chains. Integer rounding leaves the strict bound
$E_F=5n+N_{chain}N_{step}<E_X$. Thus finalization can never cost more than
tempered initialization and ParisMC exploration together. Both exploration
components are also reported separately.

```{code-cell}
example_exploration_cost = 100_000  # tempered initialization + ParisMC
example_is_batch = max(1, (example_exploration_cost - 1) // 10)
example_mcmc_steps = blackjax.parismc.trd_mcmc_steps(10, ndim)
example_mcmc_chains = min(
    2_000,
    (example_exploration_cost - 1 - 5 * example_is_batch) // example_mcmc_steps,
)
example_finalizer_cost = 5 * example_is_batch + example_mcmc_chains * example_mcmc_steps
assert example_finalizer_cost < example_exploration_cost
pd.Series({
    "tempering + ParisMC exploration": example_exploration_cost,
    "IS batch size": example_is_batch,
    "IS evaluations (five batches)": 5 * example_is_batch,
    "MCMC chains": example_mcmc_chains,
    "MCMC steps per chain": example_mcmc_steps,
    "finalizer evaluations": example_finalizer_cost,
}, name="evaluation allocation").to_frame()

# A full run is intentionally explicit because it can be expensive:
# result = trd.run(jax.random.key(2), mean)
# result.samples                 # equal-weight posterior draws
# result.info.log_evidence       # defensive-IS log evidence
# result.info.target_evaluations # all three stages
```

## 4. Recover the original 10D Gaussian-mixture example

This section is a complete live experiment rather than a precomputed claim. Each operation is a separate cell: define the target, establish its reference, edit both configurations, run both algorithms, and diagnose their fresh results. The defaults perform the full calculation. Expect several minutes on a suitable GPU and potentially hours on CPU; local caches are written only so plots can be revisited afterward.

### Step 1 — Define the target and its reference log-evidence

The original ParisMC example is an equal mixture of ten narrow Gaussian components in ten dimensions. ParisMC samples a unit cube, so the physical box $[-0.2, 1.2]^{10}$ is mapped to $[0, 1]^{10}$. The analytic integral provides a direct check of the reported `log_evidence`.

```{code-cell}
from types import SimpleNamespace

original_modes_physical = np.array([
    [0.778, 0.783, 0.323, 0.901, 0.958, 0.497, 0.255, 0.300, 0.824, 0.892],
    [0.451, 0.472, 0.317, 0.140, 0.966, 0.495, 0.042, 0.970, 0.854, 0.332],
    [0.110, 0.882, 0.880, 0.942, 0.650, 0.378, 0.875, 0.197, 0.132, 0.980],
    [0.495, 0.774, 0.295, 0.119, 0.847, 0.502, 0.123, 0.368, 0.053, 0.653],
    [0.415, 0.025, 0.710, 0.924, 0.892, 0.301, 0.531, 0.833, 0.023, 0.597],
    [0.219, 0.230, 0.220, 0.302, 0.660, 0.109, 0.368, 0.151, 0.810, 0.328],
    [0.148, 0.476, 0.328, 0.076, 0.633, 0.211, 0.106, 0.867, 0.618, 0.102],
    [0.122, 0.163, 0.233, 0.515, 0.743, 0.054, 0.365, 0.367, 0.076, 0.560],
    [0.489, 0.467, 0.719, 0.627, 0.948, 0.992, 0.711, 0.167, 0.384, 0.910],
    [0.684, 0.344, 0.610, 0.239, 0.286, 0.337, 0.792, 0.675, 0.848, 0.565],
])
original_modes_unit = (original_modes_physical + 0.2) / 1.4
component_sigma = np.sqrt(1.0 / 800.0)


def original_gmm10_logdensity(unit_position):
    physical_position = 1.4 * unit_position - 0.2
    difference = physical_position[None, :] - jnp.asarray(original_modes_physical)
    return jax.scipy.special.logsumexp(-400.0 * jnp.sum(difference**2, axis=1))


paper_target = SimpleNamespace(
    name="Original ParisMC 10D GMM",
    ndim=10,
    logdensity=original_gmm10_logdensity,
    modes=original_modes_unit,
    reference_logz=np.log(10.0) + 5.0 * np.log(np.pi / 400.0) - 10.0 * np.log(1.4),
)

print(f"dimension: {paper_target.ndim}")
print(f"number of modes: {len(paper_target.modes)}")
print(f"analytic log Z (negligible boundary correction): {paper_target.reference_logz:.4f}")
```

### Step 2 — Establish the reference and test original ParisMC and TRD live

The remaining cells form one live comparison. They first establish the expected posterior, then run original ParisMC and TRD from fresh random keys, and finally apply identical evidence and posterior diagnostics. The helpers below compute posterior ESS, assign every sample to its nearest mixture component, and draw a corner plot for the first four coordinates. Red crosses mark the known component centres.

```{code-cell}
def normalized_sample_view(result):
    samples = np.asarray(result.samples)
    weights = np.asarray(result.weights)
    weights = weights / weights.sum()
    return samples, weights


def mode_masses(result):
    samples, weights = normalized_sample_view(result)
    nearest_mode = np.argmin(
        np.sum((samples[:, None, :] - paper_target.modes[None, :, :]) ** 2, axis=2),
        axis=1,
    )
    return np.bincount(nearest_mode, weights=weights, minlength=len(paper_target.modes))


def result_summary(label, result):
    _, weights = normalized_sample_view(result)
    masses = mode_masses(result)
    return {
        "method": label,
        "log Z": float(result.log_evidence),
        "log Z error": float(result.log_evidence - paper_target.reference_logz),
        "target evaluations": int(result.total_target_evaluations),
        "posterior ESS": float(1.0 / np.sum(weights**2)),
        "modes above 1%": int(np.sum(masses > 0.01)),
        "largest mode mass": float(masses.max()),
    }


def corner_plot(result, title, dimensions=4):
    samples, weights = normalized_sample_view(result)
    # Resample a bounded number of equal-weight points for scatter panels.
    # Plotting every weighted ParisMC history point can otherwise dominate runtime.
    plot_count = min(5_000, len(samples))
    plot_rng = np.random.default_rng(20260719)
    plot_indices = plot_rng.choice(len(samples), size=plot_count, replace=True, p=weights)
    plot_samples = samples[plot_indices]
    figure, axes = plt.subplots(dimensions, dimensions, figsize=(10, 10))
    for row in range(dimensions):
        for column in range(dimensions):
            axis = axes[row, column]
            if row == column:
                axis.hist(samples[:, column], bins=35, weights=weights, density=True)
                axis.scatter(paper_target.modes[:, column], np.zeros(10), marker="|", color="black")
            elif row > column:
                axis.scatter(plot_samples[:, column], plot_samples[:, row], s=4, alpha=0.25, rasterized=True)
                axis.scatter(paper_target.modes[:, column], paper_target.modes[:, row], marker="x", color="red")
            else:
                axis.axis("off")
            if row == dimensions - 1:
                axis.set_xlabel(f"x{column}")
            if column == 0 and row > 0:
                axis.set_ylabel(f"x{row}")
    figure.suptitle(title)
    figure.tight_layout()
    return figure


def comparison_corner_plot(results, title, dimensions=4):
    """Overlay posterior results using the benchmark corner-plot style."""
    colors = {"Reference": "black", "Original ParisMC": "#1f77b4", "TRD-ParisMC": "#d62728"}
    prepared = {}
    plot_rng = np.random.default_rng(20260720)
    for label, result in results.items():
        samples, weights = normalized_sample_view(result)
        plot_count = min(5_000, len(samples))
        indices = plot_rng.choice(len(samples), size=plot_count, replace=True, p=weights)
        prepared[label] = (samples, weights, samples[indices])

    figure, axes = plt.subplots(dimensions, dimensions, figsize=(2.6 * dimensions, 2.6 * dimensions))
    for row in range(dimensions):
        for column in range(dimensions):
            axis = axes[row, column]
            if column > row:
                axis.axis("off")
                continue
            for label, (samples, weights, plot_samples) in prepared.items():
                color = colors.get(label, "#666666")
                if row == column:
                    axis.hist(samples[:, column], bins=35, range=(0, 1), weights=weights,
                              histtype="step", linewidth=1.4, color=color, label=label)
                else:
                    axis.scatter(plot_samples[:, column], plot_samples[:, row], s=2,
                                 alpha=0.08, color=color, rasterized=True)
            axis.set_xlim(0, 1)
            if row != column:
                axis.set_ylim(0, 1)
            if row == dimensions - 1:
                axis.set_xlabel(f"x{column}")
            if column == 0:
                axis.set_ylabel(f"x{row}")
            if row == column == 0:
                axis.legend(fontsize=8, title="Sampler")
    figure.suptitle(title, y=1.01)
    figure.tight_layout()
    return figure


rng = np.random.default_rng(7)
reference_mode = rng.integers(0, len(original_modes_physical), size=8_000)
reference_physical = original_modes_physical[reference_mode] + component_sigma * rng.normal(size=(8_000, 10))
reference_unit = (reference_physical + 0.2) / 1.4
reference_result = SimpleNamespace(samples=reference_unit, weights=np.ones(8_000) / 8_000)
corner_plot(reference_result, "Reference mixture: first four dimensions");
```

#### Step 2a — Configure original ParisMC

The latest comparison benchmark applies the original repository's recommended
dimension scaling while retaining its original single-merge behavior. Every
effective value is written below rather than loaded from a preset. Increasing
`gamma` moves more work into parallel proposals per sequential iteration;
`max_iterations` is only a safety cap because the run checks convergence.

```{code-cell}
original_10d_config = {
    "n_seed": 100,
    "max_iterations": 11_148,
    "gamma": 100,
    "alpha": 1_000,
    "trail_size": 1_000,
    "lhs_num": 100_000,
    "init_cov_scale": (component_sigma / 1.4) ** 2,
    "seed_selection": "top_density",
    "merge_strategy": "single",
    "evidence_fraction": 0.5,
    "boundary_limiting": True,
    "use_beta": True,
    "integral_num": 100_000,
}
original_stop = {"threshold": 0.01, "warmup": 200, "patience": 8}

pd.Series({
    "seed particles": original_10d_config["n_seed"],
    "maximum sequential iterations": original_10d_config["max_iterations"],
    "parallel proposals per iteration (gamma)": original_10d_config["gamma"],
    "initial Latin-hypercube points": original_10d_config["lhs_num"],
    "merge strategy": original_10d_config["merge_strategy"],
})
```

#### Step 2b — Run original ParisMC now

Execute this cell to run the original algorithm with the latest benchmark's
convergence rule. The progress bar shows the 11,148-iteration safety cap, but
the run stops after eight consecutive `dlogZ <= 0.01` checks following the
200-iteration warmup. The fresh result is cached only after completion.

```{code-cell}
RUN_ORIGINAL_10D = True  # Set False only when intentionally reusing the cache.
ORIGINAL_CACHE = Path("parismc_original_latest_benchmark_v2_10d.npz")
original_10d_result = None

if RUN_ORIGINAL_10D:
    original_algorithm = blackjax.parismc(
        paper_target.logdensity,
        **original_10d_config,
    )
    key = jax.random.key(20260719)
    key, init_key = jax.random.split(key)
    state = original_algorithm.init(jnp.full(paper_target.ndim, 0.5), init_key)
    step = jax.jit(original_algorithm.step)
    log_evidence_trace = []
    stable_count = 0
    iterations = 0
    for iteration in trange(original_10d_config["max_iterations"], desc="Original ParisMC 10D"):
        key, step_key = jax.random.split(key)
        state, info = step(step_key, state)
        log_evidence_trace.append(info.logZ)
        iterations = iteration + 1
        if iterations >= original_stop["warmup"]:
            stable_count = stable_count + 1 if float(info.dlogZ) <= original_stop["threshold"] else 0
            if stable_count >= original_stop["patience"]:
                break
    samples, weights = blackjax.parismc.weighted_samples(state)
    original_10d_result = SimpleNamespace(
        samples=samples,
        weights=weights,
        log_evidence=info.logZ,
        total_target_evaluations=state.total_evals,
        log_evidence_trace=jnp.asarray(log_evidence_trace),
        iterations=iterations,
    )
    np.savez_compressed(
        ORIGINAL_CACHE,
        samples=np.asarray(original_10d_result.samples),
        weights=np.asarray(original_10d_result.weights),
        log_evidence=float(original_10d_result.log_evidence),
        total_target_evaluations=int(original_10d_result.total_target_evaluations),
        log_evidence_trace=np.asarray(original_10d_result.log_evidence_trace),
        iterations=int(original_10d_result.iterations),
    )
elif ORIGINAL_CACHE.exists():
    cached = np.load(ORIGINAL_CACHE)
    original_10d_result = SimpleNamespace(**{name: cached[name] for name in cached.files})
    print(f"Loaded {ORIGINAL_CACHE}")
else:
    print("No original run yet. Set RUN_ORIGINAL_10D=True and rerun this cell.")
```

#### Step 2c — Inspect original ParisMC

This cell shows the numerical log-evidence comparison, target-evaluation cost, posterior ESS, mode allocation, log-evidence trace, and a posterior corner plot. A useful recovery has a stable trace near the analytic line, non-negligible mass in all ten modes, and red centres aligned with sampled clusters.

```{code-cell}
if original_10d_result is not None:
    display(pd.DataFrame([result_summary("Original ParisMC", original_10d_result)]))
    trace = np.asarray(original_10d_result.log_evidence_trace)
    plt.figure(figsize=(7, 3))
    plt.plot(trace, label="ParisMC estimate")
    plt.axhline(paper_target.reference_logz, color="black", linestyle="--", label="analytic value")
    plt.xlabel("sequential iteration")
    plt.ylabel("log Z")
    plt.legend()
    plt.show()

    display(pd.Series(mode_masses(original_10d_result), name="posterior mass", index=[f"mode {i}" for i in range(10)]))
    corner_plot(original_10d_result, "Original ParisMC posterior: first four dimensions");
```

#### Step 2d — Configure the TRD extension

The cell below writes out the same dimension-scaled policy used in the verified
18-target suite. For this 10D problem it uses 1,280 tempered particles,
standardized farthest-point seed selection, and automatically sized local
neighbourhoods. Jensen--Shannon merging is active after the standard 10-step
warmup. If the live-process count remains below 8 for 100 iterations, reseeding
retains every survivor and adds 100 Latin-hypercube seeds inside their combined
5-sigma covariance box.

Explicit `None` values make the finalizer derive its size from the observed
ParisMC cost. Five IS-equivalent batches use approximately half of that budget;
dimension-scaled MCMC uses the remainder. The returned posterior is the
ESS-weighted union of fresh defensive-IS draws, relaxed chains, and adaptive
full-covariance IS draws. Proposal components retain the learned process weights
(`component_weight_exponent=1`), while stratified sampling and systematic
resampling reduce allocation noise.

```{code-cell}
trd_10d_config = blackjax.parismc.TRDConfig(
    n_seed=100,
    max_iterations=11_148,
    gamma=100,
    alpha=200,
    trail_size=2_000,
    lhs_num=1_100,
    merge_dist=0.5,
    merge_warmup_steps=10,
    merge_interval=1,
    evidence_fraction=0.25,
    merge_strategy="js",
    convergence_threshold=0.01,
    convergence_warmup=200,
    convergence_patience=8,
    reseed_enabled=True,
    reseed_live_threshold=8,
    reseed_stability_iterations=100,
    reseed_num_new_seeds=100,
    reseed_sigma=5.0,
    tempered=blackjax.parismc.TRDTemperedConfig(
        num_particles=128 * paper_target.ndim,
        num_mcmc_steps=2,
        num_integration_steps=8,
        max_tempering_steps=60,
        target_ess=0.8,
        step_size=0.03,
        seed_diversity_radius=0.15,
        seed_selection_strategy="standardized_farthest",
        seed_quality_quantile=0.10,
        local_covariance_neighbours=None,
        local_covariance_shrinkage=0.20,
    ),
    finalizer=blackjax.parismc.TRDFinalizerConfig(
        num_importance_samples=None,
        num_mcmc_chains=None,
        num_mcmc_steps=10,
        random_walk_scale=None,
        uniform_proposal_weight=0.01,
        covariance_inflation=1.0,
        global_proposal_weight=0.1,
        use_local_laplace_covariances=False,
        stratified_component_sampling=True,
        systematic_resampling=True,
        use_component_local_mcmc=True,
        component_weight_exponent=1.0,
        local_covariance_inflation=1.0,
        local_covariance_jitter=1e-6,
        adaptive_full_covariance_is=True,
        max_mcmc_chains=2_000,
        evaluation_batch_size=4_096,
    ),
)

pd.Series({
    "tempering particles": trd_10d_config.tempered.num_particles,
    "tempering MCMC steps": trd_10d_config.tempered.num_mcmc_steps,
    "maximum ParisMC iterations": trd_10d_config.max_iterations,
    "alpha / trail size / LHS": f"{trd_10d_config.alpha} / {trd_10d_config.trail_size} / {trd_10d_config.lhs_num}",
    "importance draws": trd_10d_config.finalizer.num_importance_samples or "automatic (< Paris stage)",
    "posterior chains": trd_10d_config.finalizer.num_mcmc_chains or "automatic (< Paris stage)",
    "Paris-stage merge strategy": trd_10d_config.merge_strategy,
    "merge warmup / evidence fraction": f"{trd_10d_config.merge_warmup_steps} / {trd_10d_config.evidence_fraction}",
})
```

#### Step 2e — Run TRD-ParisMC now

Execute this cell to run the complete TRD workflow: tempered initialization, ParisMC exploration, defensive importance sampling, and MCMC relaxation. It writes a separate cache after completion, so the original and TRD results remain independent.

```{code-cell}
RUN_TRD_10D = True  # Set False only when intentionally reusing the cache.
TRD_CACHE = Path("parismc_trd_standard18_v11_10d.npz")
trd_10d_result = None

if RUN_TRD_10D:
    trd_algorithm = blackjax.parismc.trd(
        paper_target.logdensity,
        paper_target.ndim,
        config=trd_10d_config,
    )
    print("Running TRD: tempered initialization, ParisMC exploration, then posterior finalization.")
    progress_bars = {}

    def show_trd_progress(phase, completed, total):
        if phase not in progress_bars:
            progress_bars[phase] = tqdm(total=total, desc=f"TRD {phase}")
        bar = progress_bars[phase]
        bar.total = total
        bar.update(max(0, completed - bar.n))
        bar.refresh()
        if completed >= total:
            bar.close()

    workflow_result = trd_algorithm.run(
        jax.random.key(20260720),
        jnp.full(paper_target.ndim, 0.5),
        progress_fn=show_trd_progress,
    )
    trd_10d_result = SimpleNamespace(
        samples=workflow_result.samples,
        weights=workflow_result.weights,
        log_evidence=workflow_result.info.log_evidence,
        total_target_evaluations=workflow_result.info.target_evaluations,
        log_evidence_trace=workflow_result.info.log_evidence_trace,
        paris_target_evaluations=workflow_result.info.parismc_target_evaluations,
        tempered_target_evaluations=workflow_result.info.tempered_target_evaluations,
        finalizer_target_evaluations=workflow_result.info.finalizer_target_evaluations,
        trd_acceptance_rate=workflow_result.info.mcmc_acceptance_rate,
        reseed_count=workflow_result.info.reseed_count,
        reseed_iteration=workflow_result.info.reseed_iteration,
    )
    trd_mode_masses = mode_masses(trd_10d_result)
    discovered_modes = int(np.sum(trd_mode_masses > 0.01))
    print(f"TRD modes above 1% posterior mass: {discovered_modes}/10")
    if discovered_modes != 10:
        raise RuntimeError(
            "This run did not retain all ten modes; do not cache it as the tutorial result."
        )
    np.savez_compressed(
        TRD_CACHE,
        samples=np.asarray(trd_10d_result.samples),
        weights=np.asarray(trd_10d_result.weights),
        log_evidence=float(trd_10d_result.log_evidence),
        total_target_evaluations=int(trd_10d_result.total_target_evaluations),
        log_evidence_trace=np.asarray(trd_10d_result.log_evidence_trace),
        paris_target_evaluations=int(trd_10d_result.paris_target_evaluations),
        tempered_target_evaluations=int(trd_10d_result.tempered_target_evaluations),
        finalizer_target_evaluations=int(trd_10d_result.finalizer_target_evaluations),
        trd_acceptance_rate=float(trd_10d_result.trd_acceptance_rate),
        reseed_count=int(trd_10d_result.reseed_count),
        reseed_iteration=int(trd_10d_result.reseed_iteration),
        mode_masses=trd_mode_masses,
    )
elif TRD_CACHE.exists():
    cached = np.load(TRD_CACHE)
    trd_10d_result = SimpleNamespace(**{name: cached[name] for name in cached.files})
    print(f"Loaded {TRD_CACHE}")
else:
    print("No TRD run yet. Set RUN_TRD_10D=True and rerun this cell.")
```

#### Step 2f — Inspect TRD and compare both live runs

The first outputs diagnose TRD alone, including the cost split and acceptance rate. The final table compares both freshly generated results using identical definitions of log-evidence accuracy, ESS, evaluation cost, and mode coverage; the bar chart makes mode imbalance directly visible.

```{code-cell}
if trd_10d_result is not None:
    display(pd.DataFrame([result_summary("TRD-ParisMC", trd_10d_result)]))
    display(pd.Series({
        "Paris-stage evaluations": int(trd_10d_result.paris_target_evaluations),
        "Tempering evaluations": int(trd_10d_result.tempered_target_evaluations),
        "ParisMC-stage evaluations": int(trd_10d_result.paris_target_evaluations),
        "Finalizer evaluations": int(trd_10d_result.finalizer_target_evaluations),
        "Total evaluations": int(trd_10d_result.total_target_evaluations),
        "TRD acceptance rate": float(trd_10d_result.trd_acceptance_rate),
    }))
    corner_plot(trd_10d_result, "TRD-ParisMC posterior: first four dimensions");

if original_10d_result is not None and trd_10d_result is not None:
    display(pd.DataFrame([
        result_summary("Original ParisMC", original_10d_result),
        result_summary("TRD-ParisMC", trd_10d_result),
    ]).set_index("method"))

    masses = np.vstack([mode_masses(original_10d_result), mode_masses(trd_10d_result)])
    x = np.arange(10)
    plt.figure(figsize=(8, 3.5))
    plt.bar(x - 0.2, masses[0], width=0.4, label="Original")
    plt.bar(x + 0.2, masses[1], width=0.4, label="TRD")
    plt.axhline(0.1, color="black", linestyle="--", label="equal-mode mass")
    plt.xlabel("nearest mixture mode")
    plt.ylabel("posterior mass")
    plt.legend()
    plt.show()

    comparison_corner_plot(
        {
            "Reference": reference_result,
            "Original ParisMC": original_10d_result,
            "TRD-ParisMC": trd_10d_result,
        },
        "10D mixture comparison: first four dimensions",
    );

    tradeoff = pd.DataFrame([
        result_summary("Original ParisMC", original_10d_result),
        result_summary("TRD-ParisMC", trd_10d_result),
    ])
    plt.figure(figsize=(6, 4))
    for _, row in tradeoff.iterrows():
        plt.scatter(row["target evaluations"], abs(row["log Z error"]), s=70)
        plt.annotate(row["method"], (row["target evaluations"], abs(row["log Z error"])), xytext=(5, 5), textcoords="offset points")
    plt.yscale("log")
    plt.xlabel("target evaluations")
    plt.ylabel("absolute log Z error")
    plt.title("10D mixture: cost versus evidence accuracy")
    plt.grid(alpha=0.2)
    plt.show()
```

## 5. Run the four-mode Complex 20D target

This second live example tests discovery and posterior allocation across four
narrow Gaussian modes in 20 dimensions. The target is the versioned
`Complex 20D` benchmark and has an analytic finite-cube reference evidence.

```{code-cell}
from benchmarks.parismc_modes.targets import make_targets

targets_by_name = {target.name: target for target in make_targets(reference_samples=2**12)}
complex20_target = targets_by_name["Complex 20D"]
complex20_reference_result = SimpleNamespace(
    samples=complex20_target.reference_sampler(12_000),
    weights=np.full(12_000, 1.0 / 12_000),
)

pd.Series({
    "dimension": complex20_target.ndim,
    "reference log Z": complex20_target.reference_logz,
    "known modes": len(complex20_target.modes),
})
```

The original configuration comes from the public dimension-scaled helper. The
TRD configuration reproduces the Complex-20D benchmark policy: 2,560 tempered
particles locate the modes, standardized farthest-point selection retains
coverage, and 100-neighbour local full covariances initialize the ParisMC
processes. A configurable persistent-low-ESS rule then hands
the raw ParisMC state to the relaxed defensive finalizer. In the recorded run
this rule fired at iteration 340; that observed iteration is not hard-coded.
The benchmark enabled bounded reseeding, although the low-ESS finalizer handoff
occurred first in the recorded Complex-20D run. The full-covariance finalizer
spends half of the exploration budget on five defensive-IS batches and the
remainder on dimension-scaled MCMC, capped at 2,000 chains. Its posterior
groups are weighted by their measured ESS. Batched proposal evaluation keeps
the point-by-component calculation bounded in GPU memory.

For this target, keep the dimension-scaled original configuration intact. This
makes the comparison show the public original workflow rather than a
target-specific evaluation-matched variant. Convergence is checked only when
ParisMC has produced a fresh evidence update.

```{code-cell}
complex20_original_config = blackjax.parismc.original_recommended_config(
    complex20_target.ndim,
    expected_num_modes=4,
    init_cov_scale=0.0064,
)
complex20_original_stop = {"threshold": 0.01, "warmup": 1_000, "patience": 8}

complex20_trd_config = blackjax.parismc.TRDConfig(
    n_seed=100,
    max_iterations=13_083,
    gamma=100,
    alpha=200,
    trail_size=3_333,
    lhs_num=4_100,
    merge_dist=0.5,
    merge_warmup_steps=10,
    merge_interval=1,
    evidence_fraction=0.25,
    merge_strategy="js",
    convergence_threshold=0.01,
    convergence_warmup=200,
    convergence_patience=8,
    low_ess_handoff_enabled=True,
    low_ess_handoff_start=300,
    low_ess_handoff_end=500,
    low_ess_handoff_max_fraction=0.01,
    low_ess_handoff_patience=5,
    low_ess_handoff_check_interval=10,
    reseed_enabled=True,
    reseed_live_threshold=8,
    reseed_stability_iterations=100,
    reseed_num_new_seeds=100,
    reseed_sigma=5.0,
    tempered=blackjax.parismc.TRDTemperedConfig(
        num_particles=2_560,  # 128 * dimension
        num_mcmc_steps=2,
        num_integration_steps=8,
        max_tempering_steps=60,
        target_ess=0.8,
        step_size=0.03,
        seed_diversity_radius=0.15,
        seed_selection_strategy="standardized_farthest",
        seed_quality_quantile=0.10,
        local_covariance_neighbours=100,
        local_covariance_shrinkage=0.20,
    ),
    finalizer=blackjax.parismc.TRDFinalizerConfig(
        num_importance_samples=None,
        num_mcmc_chains=None,
        num_mcmc_steps=10,
        uniform_proposal_weight=0.01,
        covariance_inflation=1.0,
        global_proposal_weight=0.1,
        use_local_laplace_covariances=False,
        stratified_component_sampling=True,
        systematic_resampling=True,
        use_component_local_mcmc=True,
        component_weight_exponent=1.0,
        local_covariance_inflation=1.0,
        local_covariance_jitter=1e-6,
        adaptive_full_covariance_is=True,
        max_mcmc_chains=2_000,
        evaluation_batch_size=4_096,
    ),
)

display(pd.Series(complex20_original_config, name="Original ParisMC"))
display(pd.Series({
    "tempered particles": complex20_trd_config.tempered.num_particles,
    "ParisMC maximum iterations": complex20_trd_config.max_iterations,
    "merge strategy": complex20_trd_config.merge_strategy,
    "merge interval": complex20_trd_config.merge_interval,
}, name="TRD-ParisMC"))
```

Run both workflows. These are independent live calculations and use separate
cache files.

```{code-cell}
RUN_COMPLEX20 = True
COMPLEX20_ORIGINAL_CACHE = Path("parismc_original_complex20_v1.npz")
COMPLEX20_TRD_CACHE = Path("parismc_trd_complex20_benchmark_v6.npz")

if RUN_COMPLEX20:
    complex20_progress_bars = {}

    def show_complex20_progress(phase, completed, total):
        if phase not in complex20_progress_bars:
            complex20_progress_bars[phase] = tqdm(total=total, desc=f"Complex 20D {phase}")
        bar = complex20_progress_bars[phase]
        bar.total = total
        bar.update(max(0, completed - bar.n))
        if completed >= total:
            bar.close()

    complex20_original_algorithm = blackjax.parismc(
        complex20_target.logdensity, **complex20_original_config
    )
    complex20_key = jax.random.key(20260725)
    complex20_key, complex20_init_key = jax.random.split(complex20_key)
    complex20_state = complex20_original_algorithm.init(
        jnp.full(complex20_target.ndim, 0.5), complex20_init_key
    )
    complex20_step = jax.jit(complex20_original_algorithm.step)
    complex20_trace = []
    complex20_stable = 0
    complex20_last_logz_iteration = -1
    for iteration in trange(
        complex20_original_config["max_iterations"], desc="Original ParisMC Complex 20D"
    ):
        complex20_key, complex20_step_key = jax.random.split(complex20_key)
        complex20_state, complex20_info = complex20_step(complex20_step_key, complex20_state)
        complex20_trace.append(complex20_info.logZ)
        fresh_logz = int(complex20_state.last_logZ_iter) > complex20_last_logz_iteration
        if fresh_logz:
            complex20_last_logz_iteration = int(complex20_state.last_logZ_iter)
        if fresh_logz and iteration + 1 >= complex20_original_stop["warmup"]:
            complex20_stable = (
                complex20_stable + 1
                if float(complex20_info.dlogZ) <= complex20_original_stop["threshold"]
                else 0
            )
            if complex20_stable >= complex20_original_stop["patience"]:
                break
    complex20_original_samples, complex20_original_weights = blackjax.parismc.weighted_samples(
        complex20_state
    )
    complex20_original_result = SimpleNamespace(
        samples=complex20_original_samples,
        weights=complex20_original_weights,
        log_evidence=complex20_info.logZ,
        total_target_evaluations=complex20_state.total_evals,
        log_evidence_trace=jnp.asarray(complex20_trace),
    )
    np.savez_compressed(
        COMPLEX20_ORIGINAL_CACHE,
        samples=np.asarray(complex20_original_result.samples),
        weights=np.asarray(complex20_original_result.weights),
        log_evidence=float(complex20_original_result.log_evidence),
        total_target_evaluations=int(complex20_original_result.total_target_evaluations),
        log_evidence_trace=np.asarray(complex20_original_result.log_evidence_trace),
    )

    complex20_workflow = blackjax.parismc.trd(
        complex20_target.logdensity, complex20_target.ndim, config=complex20_trd_config
    ).run(
        jax.random.key(20260726),
        jnp.full(complex20_target.ndim, 0.5),
        progress_fn=show_complex20_progress,
    )
    complex20_trd_result = SimpleNamespace(
        samples=complex20_workflow.samples,
        weights=complex20_workflow.weights,
        log_evidence=complex20_workflow.info.log_evidence,
        total_target_evaluations=complex20_workflow.info.target_evaluations,
        log_evidence_trace=complex20_workflow.info.log_evidence_trace,
        tempered_target_evaluations=complex20_workflow.info.tempered_target_evaluations,
        parismc_target_evaluations=complex20_workflow.info.parismc_target_evaluations,
        finalizer_target_evaluations=complex20_workflow.info.finalizer_target_evaluations,
        low_ess_handoff_iteration=complex20_workflow.info.low_ess_handoff_iteration,
    )
    np.savez_compressed(
        COMPLEX20_TRD_CACHE,
        samples=np.asarray(complex20_trd_result.samples),
        weights=np.asarray(complex20_trd_result.weights),
        log_evidence=float(complex20_trd_result.log_evidence),
        total_target_evaluations=int(complex20_trd_result.total_target_evaluations),
        log_evidence_trace=np.asarray(complex20_trd_result.log_evidence_trace),
        tempered_target_evaluations=int(complex20_trd_result.tempered_target_evaluations),
        parismc_target_evaluations=int(complex20_trd_result.parismc_target_evaluations),
        finalizer_target_evaluations=int(complex20_trd_result.finalizer_target_evaluations),
        low_ess_handoff_iteration=int(complex20_trd_result.low_ess_handoff_iteration),
    )
else:
    original_cached = np.load(COMPLEX20_ORIGINAL_CACHE)
    trd_cached = np.load(COMPLEX20_TRD_CACHE)
    complex20_original_result = SimpleNamespace(
        **{name: original_cached[name] for name in original_cached.files}
    )
    complex20_trd_result = SimpleNamespace(
        **{name: trd_cached[name] for name in trd_cached.files}
    )
```

The diagnostic below checks evidence, posterior allocation across the four
known modes, and the first four dimensions against direct reference draws.

```{code-cell}
def complex20_mode_masses(result):
    samples, weights = normalized_sample_view(result)
    nearest = np.argmin(
        np.sum((samples[:, None, :] - complex20_target.modes[None, :, :]) ** 2, axis=2),
        axis=1,
    )
    return np.bincount(nearest, weights=weights, minlength=len(complex20_target.modes))


complex20_rows = []
for label, result in {
    "Original ParisMC": complex20_original_result,
    "TRD-ParisMC": complex20_trd_result,
}.items():
    masses = complex20_mode_masses(result)
    complex20_rows.append({
        "method": label,
        "log Z": float(result.log_evidence),
        "absolute log Z error": abs(float(result.log_evidence) - complex20_target.reference_logz),
        "target evaluations": int(result.total_target_evaluations),
        "covered modes above 1%": int(np.sum(masses > 0.01)),
        "mode-mass L1 error": float(np.sum(np.abs(masses - 0.25))),
    })
display(pd.DataFrame(complex20_rows).set_index("method"))

display(pd.Series({
    "tempered initialization": int(complex20_trd_result.tempered_target_evaluations),
    "raw ParisMC": int(complex20_trd_result.parismc_target_evaluations),
    "TRD finalizer": int(complex20_trd_result.finalizer_target_evaluations),
    "ESS-triggered handoff iteration": int(complex20_trd_result.low_ess_handoff_iteration),
}, name="TRD evaluation breakdown"))

complex20_tradeoff = pd.DataFrame(complex20_rows)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for _, row in complex20_tradeoff.iterrows():
    axes[0].scatter(row["target evaluations"], row["absolute log Z error"], s=70, label=row["method"])
    axes[1].scatter(row["target evaluations"], row["mode-mass L1 error"], s=70, label=row["method"])
axes[0].set(xlabel="target evaluations", ylabel="absolute log Z error", yscale="log", title="Evidence accuracy")
axes[1].set(xlabel="target evaluations", ylabel="mode-mass L1 error", title="Posterior allocation accuracy")
for axis in axes:
    axis.grid(alpha=0.2)
    axis.legend()
fig.suptitle("Complex 20D: cost versus accuracy")
fig.tight_layout()

comparison_corner_plot(
    {
        "Reference": complex20_reference_result,
        "Original ParisMC": complex20_original_result,
        "TRD-ParisMC": complex20_trd_result,
    },
    "Complex 20D: first four dimensions",
)

mass_table = pd.DataFrame({
    "Reference": complex20_mode_masses(complex20_reference_result),
    "Original ParisMC": complex20_mode_masses(complex20_original_result),
    "TRD-ParisMC": complex20_mode_masses(complex20_trd_result),
})
mass_table.plot.bar(figsize=(9, 4), ylabel="posterior mass", xlabel="mode", title="Complex 20D mode allocation")
plt.axhline(0.25, color="black", linestyle="--", linewidth=1)
plt.show()
```

## 6. Run the 8D chirp-mass ridge

The chirp-mass benchmark is a single connected posterior represented by 24
overlapping narrow components along a curved ridge. Recovering one high-density
point is not sufficient: posterior draws should extend along the full ridge.

Here the first cached original run also stopped at iteration 209 and missed the
reference evidence by 1.30 nats. With the same original algorithm, running the
validated 3,100-iteration cap gives `log Z = -27.27938` versus the analytic
`-27.27626` at 111,391 target evaluations. The cell therefore uses that cap
instead of treating unchanged intermediate `dlogZ` values as convergence.

```{code-cell}
chirp_target = targets_by_name["Chirp-Mass Ridge 8D"]
chirp_reference_samples = chirp_target.reference_sampler(12_000)
chirp_reference_result = SimpleNamespace(
    samples=chirp_reference_samples,
    weights=np.full(len(chirp_reference_samples), 1.0 / len(chirp_reference_samples)),
)

chirp_original_config = blackjax.parismc.original_recommended_config(
    chirp_target.ndim,
    expected_num_modes=1,
    init_cov_scale=0.0001,
)
chirp_original_config["max_iterations"] = 3_100
chirp_original_stop = {"threshold": 0.01, "warmup": 200, "patience": 8}
chirp_original_stop["warmup"] = max(
    chirp_original_config["max_iterations"] + 1,
    int(chirp_original_config["alpha"]),
)

chirp_trd_config = blackjax.parismc.TRDConfig(
    n_seed=100,
    max_iterations=10_838,
    gamma=100,
    alpha=200,
    trail_size=2_000,
    lhs_num=900,
    merge_dist=0.5,
    merge_warmup_steps=10,
    merge_interval=1,
    evidence_fraction=0.25,
    merge_strategy="js",
    convergence_threshold=0.01,
    convergence_warmup=200,
    convergence_patience=8,
    reseed_enabled=True,
    reseed_live_threshold=8,
    reseed_stability_iterations=100,
    reseed_num_new_seeds=100,
    reseed_sigma=5.0,
    tempered=blackjax.parismc.TRDTemperedConfig(
        num_particles=1_024,  # 128 * dimension
        num_mcmc_steps=2,
        num_integration_steps=8,
        max_tempering_steps=60,
        target_ess=0.8,
        step_size=0.03,
        seed_diversity_radius=0.08,
        seed_selection_strategy="standardized_farthest",
        seed_quality_quantile=0.10,
        local_covariance_neighbours=None,
        local_covariance_shrinkage=0.20,
    ),
    finalizer=blackjax.parismc.TRDFinalizerConfig(
        num_importance_samples=None,
        num_mcmc_chains=None,
        num_mcmc_steps=10,
        uniform_proposal_weight=0.01,
        covariance_inflation=1.0,
        global_proposal_weight=0.1,
        use_local_laplace_covariances=False,
        stratified_component_sampling=True,
        systematic_resampling=True,
        use_component_local_mcmc=True,
        component_weight_exponent=1.0,
        local_covariance_inflation=1.0,
        local_covariance_jitter=1e-6,
        adaptive_full_covariance_is=True,
        max_mcmc_chains=2_000,
        evaluation_batch_size=4_096,
    ),
)
```

```{code-cell}
RUN_CHIRP8 = True
CHIRP_ORIGINAL_CACHE = Path("parismc_original_chirp8_iter3100_v3.npz")
CHIRP_TRD_CACHE = Path("parismc_trd_chirp8_standard18_v2.npz")

if RUN_CHIRP8:
    chirp_original = blackjax.parismc(
        chirp_target.logdensity, **chirp_original_config
    )
    chirp_key = jax.random.key(20260727)
    chirp_key, chirp_init_key = jax.random.split(chirp_key)
    chirp_state = chirp_original.init(
        jnp.full(chirp_target.ndim, 0.5), chirp_init_key
    )
    chirp_step = jax.jit(chirp_original.step)
    chirp_trace, chirp_stable = [], 0
    chirp_last_logz_iteration = -1
    for iteration in trange(
        chirp_original_config["max_iterations"], desc="Original ParisMC chirp ridge 8D"
    ):
        chirp_key, chirp_step_key = jax.random.split(chirp_key)
        chirp_state, chirp_info = chirp_step(chirp_step_key, chirp_state)
        chirp_trace.append(chirp_info.logZ)
        fresh_logz = int(chirp_state.last_logZ_iter) > chirp_last_logz_iteration
        if fresh_logz:
            chirp_last_logz_iteration = int(chirp_state.last_logZ_iter)
        if fresh_logz and iteration + 1 >= chirp_original_stop["warmup"]:
            chirp_stable = (
                chirp_stable + 1
                if float(chirp_info.dlogZ) <= chirp_original_stop["threshold"]
                else 0
            )
            if chirp_stable >= chirp_original_stop["patience"]:
                break
    chirp_samples, chirp_weights = blackjax.parismc.weighted_samples(chirp_state)
    chirp_original_result = SimpleNamespace(
        samples=chirp_samples,
        weights=chirp_weights,
        log_evidence=chirp_info.logZ,
        total_target_evaluations=chirp_state.total_evals,
        log_evidence_trace=jnp.asarray(chirp_trace),
    )
    np.savez_compressed(
        CHIRP_ORIGINAL_CACHE,
        samples=np.asarray(chirp_samples),
        weights=np.asarray(chirp_weights),
        log_evidence=float(chirp_info.logZ),
        total_target_evaluations=int(chirp_state.total_evals),
        log_evidence_trace=np.asarray(chirp_trace),
    )

    chirp_progress_bars = {}
    def show_chirp_progress(phase, completed, total):
        if phase not in chirp_progress_bars:
            chirp_progress_bars[phase] = tqdm(total=total, desc=f"Chirp 8D {phase}")
        bar = chirp_progress_bars[phase]
        bar.total = total
        bar.update(max(0, completed - bar.n))
        if completed >= total:
            bar.close()

    chirp_workflow = blackjax.parismc.trd(
        chirp_target.logdensity, chirp_target.ndim, config=chirp_trd_config
    ).run(
        jax.random.key(20260728),
        jnp.full(chirp_target.ndim, 0.5),
        progress_fn=show_chirp_progress,
    )
    chirp_trd_result = SimpleNamespace(
        samples=chirp_workflow.samples,
        weights=chirp_workflow.weights,
        log_evidence=chirp_workflow.info.log_evidence,
        total_target_evaluations=chirp_workflow.info.target_evaluations,
        log_evidence_trace=chirp_workflow.info.log_evidence_trace,
    )
    np.savez_compressed(
        CHIRP_TRD_CACHE,
        samples=np.asarray(chirp_trd_result.samples),
        weights=np.asarray(chirp_trd_result.weights),
        log_evidence=float(chirp_trd_result.log_evidence),
        total_target_evaluations=int(chirp_trd_result.total_target_evaluations),
        log_evidence_trace=np.asarray(chirp_trd_result.log_evidence_trace),
    )
else:
    original_cached = np.load(CHIRP_ORIGINAL_CACHE)
    trd_cached = np.load(CHIRP_TRD_CACHE)
    chirp_original_result = SimpleNamespace(
        **{name: original_cached[name] for name in original_cached.files}
    )
    chirp_trd_result = SimpleNamespace(
        **{name: trd_cached[name] for name in trd_cached.files}
    )
```

Convert unit-cube coordinates back to the benchmark's physical coordinates for
the ridge plots. The panels show the mass pair and tidal-deformability pair;
grey draws are the known reference, not a fitted curve.

```{code-cell}
def chirp_physical(samples):
    lower = np.asarray(chirp_target.domain_lower)
    upper = np.asarray(chirp_target.domain_upper)
    return lower + np.asarray(samples) * (upper - lower)


def ridge_anchor_coverage(result, threshold=0.005):
    samples, weights = normalized_sample_view(result)
    anchors = np.asarray(chirp_target.modes)
    nearest = np.argmin(
        np.sum((samples[:, None, :] - anchors[None, :, :]) ** 2, axis=2), axis=1
    )
    masses = np.bincount(nearest, weights=weights, minlength=len(anchors))
    return int(np.sum(masses > threshold)), masses


chirp_rows = []
for label, result in {
    "Original ParisMC": chirp_original_result,
    "TRD-ParisMC": chirp_trd_result,
}.items():
    covered, _ = ridge_anchor_coverage(result)
    chirp_rows.append({
        "method": label,
        "log Z": float(result.log_evidence),
        "absolute log Z error": abs(float(result.log_evidence) - chirp_target.reference_logz),
        "target evaluations": int(result.total_target_evaluations),
        "ridge anchors above 0.5% mass": covered,
    })
display(pd.DataFrame(chirp_rows).set_index("method"))

chirp_tradeoff = pd.DataFrame(chirp_rows)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for _, row in chirp_tradeoff.iterrows():
    axes[0].scatter(row["target evaluations"], row["absolute log Z error"], s=70, label=row["method"])
    axes[1].scatter(row["target evaluations"], row["ridge anchors above 0.5% mass"], s=70, label=row["method"])
axes[0].set(xlabel="target evaluations", ylabel="absolute log Z error", yscale="log", title="Evidence accuracy")
axes[1].set(xlabel="target evaluations", ylabel="ridge anchors above 0.5% mass", title="Ridge coverage")
for axis in axes:
    axis.grid(alpha=0.2)
    axis.legend()
fig.suptitle("Chirp-mass ridge 8D: cost versus accuracy")
fig.tight_layout()

reference_physical = chirp_physical(chirp_reference_result.samples)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for label, result, color in [
    ("Reference", chirp_reference_result, "#999999"),
    ("Original ParisMC", chirp_original_result, "#4C78A8"),
    ("TRD-ParisMC", chirp_trd_result, "#E45756"),
]:
    samples, weights = normalized_sample_view(result)
    rng = np.random.default_rng(20260729)
    draw = rng.choice(len(samples), size=min(2_000, len(samples)), p=weights)
    physical = chirp_physical(samples[draw])
    axes[0].scatter(physical[:, 0], physical[:, 1], s=3, alpha=0.12, label=label, color=color)
    axes[1].scatter(physical[:, 4], physical[:, 5], s=3, alpha=0.12, label=label, color=color)
axes[0].set(xlabel="m1", ylabel="m2", title="Mass ridge")
axes[1].set(xlabel="Lambda1", ylabel="Lambda2", title="Tidal ridge")
axes[0].legend(markerscale=3)
fig.tight_layout()

comparison_corner_plot(
    {
        "Reference": chirp_reference_result,
        "Original ParisMC": chirp_original_result,
        "TRD-ParisMC": chirp_trd_result,
    },
    "Chirp-mass ridge 8D: first four unit-cube dimensions",
)
```

## 7. Compare the algorithms on hard targets

Now look at recorded runs on targets with multiple peaks, narrow regions, or correlated parameters. Each target has three rows:

1. **Original ParisMC** uses the original project's recommended settings.
2. **Evaluation-matched ParisMC** uses the original algorithm with more work assigned to parallel processes and stops near the TRD evaluation count.
3. **TRD-ParisMC** uses the three-stage workflow described above.

The table reports absolute log-evidence error, marginal posterior L1 error against reference draws, and known-mode coverage. Lower error is better. Before comparing accuracy, the following cost table verifies that evaluation-matched ParisMC and TRD used nearly the same number of target evaluations.

```{code-cell}
RESULT = REPO / 'benchmarks' / 'parismc_modes' / 'examples' / 'data' / 'original_evalmatched_trd_summary.csv'
comparison = pd.read_csv(RESULT)
comparison['absolute logZ error'] = comparison.logz_diff.abs()

hard_targets = [
    'GMM 2D',
    'Sophisticated Multimodal 5D',
    'Complex Islands 6D',
    'Mixture 10D',
    'Correlated Gaussian 20D',
    'Complex 20D',
]
shown = comparison[comparison.target.isin(hard_targets)].copy()
shown[['target', 'comparison_method', 'total_evals', 'absolute logZ error', 'pdf_l1', 'covered_modes']].sort_values(['target', 'comparison_method'])
```

```{code-cell}
cost = shown.pivot(index='target', columns='comparison_method', values='total_evals')
cost['evaluation-matched / TRD'] = cost['Eval-matched parallel ParisMC'] / cost['TRD-ParisMC']
cost[['Original ParisMC', 'Eval-matched parallel ParisMC', 'TRD-ParisMC', 'evaluation-matched / TRD']].round(3)
```

```{code-cell}
method_order = ['Original ParisMC', 'Eval-matched parallel ParisMC', 'TRD-ParisMC']
colors = ['#777777', '#4C78A8', '#E45756']
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for ax, metric, title in [
    (axes[0], 'absolute logZ error', 'Evidence error'),
    (axes[1], 'pdf_l1', 'Posterior marginal error'),
]:
    table = shown.pivot(index='target', columns='comparison_method', values=metric).reindex(hard_targets)
    table[method_order].plot.bar(ax=ax, color=colors, width=0.8)
    ax.set_yscale('log')
    ax.set(xlabel='', ylabel=metric, title=title)
    ax.tick_params(axis='x', rotation=35)
    ax.legend(title='')
fig.tight_layout()
```

For each target, the grey bar is original ParisMC, the blue bar is the evaluation-matched extension of the original run, and the red bar is TRD at approximately the same cost as the blue bar. The log scale keeps both small and catastrophic errors visible.

This is one reproducible seed, not a universal ranking. For an application, repeat several PRNG seeds and inspect joint structure, mode occupancy, evidence stability, and the parameter summaries relevant to the physical model.

## 8. Use the benchmark targets

The analytic targets used for the comparison are included in `targets.py`. Each target provides a JAX log density, dimension, reference evidence, and reference-sampling information. The same target object can be passed to either API shown above. The full research runner is intentionally not part of the public package; the compact measured table used by this notebook is versioned beside it.

```{code-cell}
from benchmarks.parismc_modes.targets import make_targets

targets = {target.name: target for target in make_targets(reference_samples=2**12)}
selected_target = targets['Sophisticated Multimodal 5D']
pd.Series({
    'name': selected_target.name,
    'dimension': selected_target.ndim,
    'reference logZ': selected_target.reference_logz,
    'expected modes': selected_target.expected_num_modes,
})
```

## Use this with your model

To reproduce the original quick start, use `original_corrected_config`. For a new problem, start with `original_recommended_config` and pass the returned dictionary to `blackjax.parismc`.

To use TRD, pass the same log-density function and an explicit
`blackjax.parismc.TRDConfig` to `blackjax.parismc.trd`, as demonstrated above.
The result contains the evidence estimate, equal-weight posterior samples, the
evaluation count, and the final ParisMC state. Start by plotting the samples
and checking several random keys before changing individual settings.
