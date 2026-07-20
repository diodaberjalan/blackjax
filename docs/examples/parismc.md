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

See {doc}`../parismc` for the algorithms and {doc}`../parismc_modes` for the
API, configuration, and result fields.

The examples report posterior geometry, mode allocation, log-evidence, and
target-evaluation cost on analytic targets.

- `blackjax.parismc(...)` runs the original ParisMC algorithm.
- `blackjax.parismc.trd(...)` wraps ParisMC with tempered initialization and a relaxed defensive-importance-sampling finalizer.

The 2D example has an exact reference. The 10D mixture, Complex 20D target,
and 8D chirp ridge compare original ParisMC with TRD. The longer examples can
take hours on CPU; their progress bars report each active stage.

Configuration cells use three labels:

- `USER-ADJUSTABLE SETTINGS`: routine controls that may be changed;
- `REPLACE WITH YOUR MODEL`: target-specific definitions; and
- `FIXED COMPARISON SETTINGS`: values held constant for the reported comparison.

`USER RUN CONTROL` selects a fresh run or cache reuse and does not change the
sampling algorithm.

## Original ParisMC reference

PARIS stands for **Parallel Adaptive Reweighting Importance Sampling**. The
method is available as [source code](https://github.com/mx-Liu123/parismc) and a
[Python package](https://pypi.org/project/parismc/). If you use the original
method, cite:

> Miaoxin Liu and Alvin J. K. Chua (2025), *Parallel Adaptive Reweighting Importance Sampling (PARIS)*, https://github.com/mx-Liu123/parismc.

BlackJAX provides ParisMC through its standard `init` and `step` API. TRD adds
tempered initialization and posterior finalization.

```{code-cell}
from dataclasses import replace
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
assert (REPO / 'benchmarks' / 'parismc_modes').exists(), 'Run from the BlackJAX source tree.'
sys.path.insert(0, str(REPO))

import blackjax

print('BlackJAX:', blackjax.__version__)
print('JAX device:', jax.devices()[0])
```

## 1. Run original ParisMC on a separated mixture

A separated two-dimensional mixture makes the algorithm's job visible: it must discover both regions, assign them comparable posterior mass, and recover the integral over the unit square.

`original_corrected_config` returns an ordinary dictionary, so every effective setting remains inspectable and editable. BlackJAX rejects proposed points outside the unit cube; this is a correctness fix relative to the original implementation.
Section 2 lists additional ParisMC controls; this first run changes only the
four controls needed for the 2D target.

```{code-cell}
NDIM = 2

# -------- USER-ADJUSTABLE ORIGINAL PARISMC SETTINGS --------
num_seeds_2d = 20          # Increase if separated regions are missed.
initial_covariance_2d = 0.01**2  # Increase if local proposals move too slowly.
lhs_points_2d = 20_000     # Increase if initialization misses a mode.
max_iterations_2d = 2_000 # Reduce to cap the sequential runtime.
# -----------------------------------------------------------

original_config = blackjax.parismc.original_corrected_config(
    NDIM, n_seed=num_seeds_2d, init_cov_scale=initial_covariance_2d
)
original_config.update(
    lhs_num=lhs_points_2d,
    max_iterations=max_iterations_2d,
)
pd.Series(original_config, name='effective value').to_frame()
```

### Define, run, and check the mixture

The two components have equal shape and sit well inside the unit square. Their
finite-box integrals and one-dimensional marginals are available analytically,
so the posterior plots and `logZ` estimate have known references.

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

diagnostic_key = jax.random.key(41)
diagnostic_key, diagnostic_init_key = jax.random.split(diagnostic_key)
diagnostic_state = algorithm.init(jnp.full(NDIM, 0.5), diagnostic_init_key)
step = jax.jit(algorithm.step)
trace = []
for iteration in range(200):
    diagnostic_key, step_key = jax.random.split(diagnostic_key)
    diagnostic_state, info = step(step_key, diagnostic_state)
    trace.append((iteration + 1, float(info.logZ), int(info.alive_count)))
trace = pd.DataFrame(trace, columns=["iteration", "logZ", "live processes"])


def plot_alive_processes(axis, values, title="Alive processes"):
    values = np.asarray(values)
    iterations = np.arange(1, len(values) + 1)
    axis.step(iterations, values, where="post", color="#2ca02c", linewidth=2)
    if len(values):
        axis.set_ylim(
            bottom=max(0, float(np.min(values)) - 2),
            top=max(12, float(np.max(values)) + 5),
        )
    axis.set(xlabel="iteration", ylabel="n_live", title=title)
    axis.grid(alpha=0.2)


def plot_evidence_diagnostic(axis, values, reference_logz, title="Evidence evolution"):
    values = np.asarray(values, dtype=float)
    iterations = np.arange(1, len(values) + 1)
    finite = np.isfinite(values)
    axis.plot(iterations[finite], values[finite], color="#D62728", linewidth=1.5)
    axis.axhline(reference_logz, color="black", linestyle="--", linewidth=1.2)
    axis.set(xlabel="iteration", ylabel="log Z", title=title)
    axis.grid(alpha=0.2)
    visible = values[finite]
    if len(visible) >= 2:
        lower, upper = np.percentile(visible, [2, 98])
        lower = min(float(lower), float(reference_logz))
        upper = max(float(upper), float(reference_logz))
        span = max(float(upper - lower), 1e-6)
        axis.set_ylim(float(lower - 0.1 * span), float(upper + 0.1 * span))


FULL_PROGRESS_INTERVAL = 100


def run_original_with_heartbeat(algorithm, state, rng_key, total, description):
    """Run the raw kernel without device diagnostics, updating infrequently."""
    step = jax.jit(algorithm.step)
    bar = tqdm(total=total, desc=description, mininterval=0.5)
    for completed in range(1, total + 1):
        rng_key, step_key = jax.random.split(rng_key)
        state, _ = step(step_key, state)
        if completed % FULL_PROGRESS_INTERVAL == 0 or completed == total:
            bar.update(completed - bar.n)
    bar.close()
    return state, rng_key


def sparse_workflow_progress(description):
    """Create stage bars for a diagnostics-free TRD run."""
    bars = {}

    def update(phase, completed, total):
        if phase not in bars:
            bars[phase] = tqdm(total=total, desc=f"{description}: {phase}", mininterval=0.5)
        bar = bars[phase]
        bar.total = total
        bar.update(max(0, completed - bar.n))
        if completed >= total:
            bar.close()

    return update

# The full result is an independent fixed-length run. The sparse bar uses only
# the Python iteration count; no sampler diagnostics are transferred.
key = jax.random.key(42)
key, init_key = jax.random.split(key)
state = algorithm.init(jnp.full(NDIM, 0.5), init_key)
state, key = run_original_with_heartbeat(
    algorithm, state, key, original_config["max_iterations"], "Original ParisMC 2D"
)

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

fig, axes = plt.subplots(1, 5, figsize=(19, 3.5))
axes[0].plot(trace.iteration, trace.logZ, color="#4C78A8", linewidth=1.6, label="ParisMC")
axes[0].axhline(reference_logz, color="black", linestyle="--", linewidth=1.2, label="analytic")
axes[0].set(xlabel="iteration", ylabel="log Z", title="Evidence")
axes[0].grid(alpha=0.2)

plot_alive_processes(axes[1], trace["live processes"])

axes[2].hist2d(samples[:, 0], samples[:, 1], bins=45, weights=weights, density=True)
axes[2].scatter(mixture_means[:, 0], mixture_means[:, 1], marker="x", color="red")
axes[2].set(xlabel="x0", ylabel="x1", title="Weighted posterior")

for dimension, axis in enumerate(axes[3:]):
    axis.hist(samples[:, dimension], bins=35, weights=weights, density=True, histtype="step", linewidth=1.8, color="#4C78A8", label="ParisMC")
    axis.plot(grid, reference_marginals[dimension], "k--", linewidth=1.2, label="analytic")
    axis.set(xlabel=f"x{dimension}", ylabel="density", title=f"Marginal {dimension + 1}")
    axis.grid(alpha=0.15)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.94))

nearest_mode = np.argmin(
    np.sum((samples[:, None, :] - np.asarray(mixture_means)[None, :, :]) ** 2, axis=2),
    axis=1,
)
recovered_mode_mass = np.bincount(nearest_mode, weights=weights, minlength=2)

pd.Series({
    "estimated log Z": float(state.last_logZ),
    "analytic log Z": reference_logz,
    "absolute log Z error": abs(float(state.last_logZ) - reference_logz),
    "posterior ESS": 1.0 / np.sum(weights**2),
    "mode 0 posterior mass": recovered_mode_mass[0],
    "mode 1 posterior mass": recovered_mode_mass[1],
    "target evaluations": int(state.total_evals),
})
```

## 2. Set up ParisMC for another target

For your own problem, provide a scalar JAX-compatible log density on `[0, 1]^d`. Transform physical parameters to the unit cube and include the corresponding Jacobian unless it is already represented by your prior transform.

For a larger problem, `original_recommended_config` scales the configuration
with dimension and expected mode count. It returns an ordinary dictionary that
can be inspected, serialized, and updated before constructing the algorithm.

Set `expected_num_modes`, `mode_fraction`, and `initial_covariance` from prior
knowledge when available. Leave the additional settings unchanged initially.

```{code-cell}
# ---------------- REPLACE WITH YOUR MODEL ----------------
ndim = 5
mean = jnp.full(ndim, 0.5)
scale = jnp.linspace(0.03, 0.12, ndim)

def logdensity(x):
    inside = jnp.all((x >= 0) & (x <= 1))
    log_likelihood = -0.5 * jnp.sum(((x - mean) / scale) ** 2)
    return jnp.where(inside, log_likelihood, -jnp.inf)
# ---------------------------------------------------------

# -------- USER-ADJUSTABLE ORIGINAL PARISMC SETTINGS --------
expected_num_modes = 1       # Approximate separated regions, if known.
mode_fraction = None         # Smallest mode's prior-volume fraction, if known.
initial_covariance = None    # Covariance scale; None uses dimension guidance.
# -----------------------------------------------------------
config = blackjax.parismc.original_recommended_config(
    ndim,
    expected_num_modes=expected_num_modes,
    mode_fraction=mode_fraction,
    init_cov_scale=initial_covariance,
)

# ---------------- ADDITIONAL PARISMC SETTINGS --------------
# Leave unchanged initially; adjust from the diagnostics described below.
config.update(
    n_seed=config["n_seed"],             # Parallel adaptive processes.
    lhs_num=config["lhs_num"],           # Global initialization candidates.
    max_iterations=config["max_iterations"],  # Sequential safety cap.
    alpha=1_000,                         # Recent samples in the weight window.
    trail_size=1_000,                    # Maximum proposal attempts per step.
    gamma=100,                           # Covariance-update interval.
    init_cov_scale=config["init_cov_scale"],  # Initial proposal covariance.
    seed_selection="top_density",        # Original LHS seed selection.
    merge_strategy="single",             # Original cross-weight merge rule.
    evidence_fraction=0.5,               # Latter half of each history for logZ.
    boundary_limiting=True,              # Enforce the unit-cube boundary.
    use_beta=True,                       # Boundary-truncation correction.
    integral_num=100_000,                # MC draws for beta estimation.
    cov_jitter=1e-10,                    # Covariance numerical regularization.
)
# -----------------------------------------------------------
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

`trd_config(ndim)` returns the standard dimension-scaled configuration. It sets
particle count, ParisMC history,
iteration limits, seed selection, merging, and finalization from `ndim`.

```{code-cell}
trd_config = blackjax.parismc.trd_config(ndim)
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

### User-adjustable TRD settings

> **Edit only the marked values for routine tuning.** Leave
> them unchanged for the first run.

Start with the standard values below. Change a value only when the associated
diagnostic appears. The rest of the TRD configuration stays at its tested
default.

```{code-cell}
# ---------------- USER-ADJUSTABLE SETTINGS ----------------
particles_per_dimension = 128  # Increase to 192 if narrow modes are missed.
tempering_mcmc_steps = 2       # Increase to 4 if tempered particles move poorly.
max_parismc_iterations = trd_config.max_iterations  # Reduce to cap exploration cost.
num_seeds = trd_config.n_seed  # Increase if many separated regions are expected.
finalizer_batch_size = 4_096   # Reduce to 2_048 or 1_024 after a device OOM.
TRD_DIAGNOSTICS = True         # False: no progress, traces, or early stopping.
# ----------------------------------------------------------

trd_config = replace(
    trd_config,
    max_iterations=max_parismc_iterations,
    n_seed=num_seeds,
    tempered=replace(
        trd_config.tempered,
        num_particles=particles_per_dimension * ndim,
        num_mcmc_steps=tempering_mcmc_steps,
    ),
    finalizer=replace(
        trd_config.finalizer,
        evaluation_batch_size=finalizer_batch_size,
    ),
)
trd = blackjax.parismc.trd(logdensity, ndim=ndim, config=trd_config)
```

For a smaller budget, reduce `max_iterations` first so tempered discovery keeps
its standard coverage. `finalizer_batch_size` changes memory use but not the
target-evaluation budget. The default already scales particles, ParisMC history,
and finalizer relaxation length with `ndim`.
Keep the finalizer sample and chain counts automatic; TRD sets them after it
measures the tempering and ParisMC cost.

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
# result = trd.run(jax.random.key(2), mean, diagnostics=TRD_DIAGNOSTICS)
# result.samples                 # equal-weight posterior draws
# result.info.log_evidence       # defensive-IS log evidence
# result.info.target_evaluations # all three stages
```

## 4. Run the 10D Gaussian Mixture Model benchmark

The 10D experiment defines the target and analytic reference, configures both
algorithms, runs them, and compares their fresh results. The default settings
perform the full calculation. Local caches allow the plots to be regenerated
without repeating a completed run.

### Step 1 — Define the target and its reference log-evidence

The target has the ten mode centres, curvature, and prior transform used by the
ParisMC 10D multimodal example. It is an equal mixture of ten narrow Gaussian
components. The physical box $[-0.2, 1.2]^{10}$ is mapped to the unit cube. The
analytic finite-box integral provides the reference `log_evidence`.

```{code-cell}
from types import SimpleNamespace

original_modes_physical = np.array([
    [0.85, 0.05, 0.85, 0.65, 0.05, 0.45, 0.55, 0.85, 0.45, 0.65],
    [0.45, 0.75, 0.25, 0.35, 0.45, 0.95, 0.45, 0.65, 0.95, 0.85],
    [0.05, 0.95, 0.35, 0.15, 0.95, 0.75, 0.65, 0.25, 0.25, 0.35],
    [0.15, 0.65, 0.55, 0.05, 0.55, 0.25, 0.25, 0.95, 0.15, 0.75],
    [0.95, 0.45, 0.15, 0.25, 0.15, 0.35, 0.85, 0.45, 0.65, 0.55],
    [0.65, 0.55, 0.75, 0.95, 0.35, 0.55, 0.05, 0.75, 0.75, 0.25],
    [0.35, 0.35, 0.95, 0.55, 0.65, 0.15, 0.35, 0.55, 0.05, 0.95],
    [0.75, 0.15, 0.05, 0.85, 0.85, 0.85, 0.75, 0.15, 0.55, 0.05],
    [0.55, 0.25, 0.45, 0.45, 0.25, 0.05, 0.15, 0.05, 0.35, 0.45],
    [0.25, 0.85, 0.65, 0.75, 0.75, 0.65, 0.95, 0.35, 0.85, 0.15],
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
                axis.hist(samples[:, column], bins=35, weights=weights, density=True, color="#4C78A8", alpha=0.75)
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
            if row >= column:
                axis.grid(alpha=0.12)
    figure.suptitle(title, y=0.995)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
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
            axis.grid(alpha=0.12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=len(labels),
        frameon=False,
        fontsize=9,
    )
    figure.suptitle(title, y=0.995)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    return figure


rng = np.random.default_rng(7)
reference_mode = rng.integers(0, len(original_modes_physical), size=8_000)
reference_physical = original_modes_physical[reference_mode] + component_sigma * rng.normal(size=(8_000, 10))
reference_unit = (reference_physical + 0.2) / 1.4
reference_result = SimpleNamespace(samples=reference_unit, weights=np.ones(8_000) / 8_000)
corner_plot(reference_result, "Reference mixture: first four dimensions");
```

#### Step 2a — Configure original ParisMC

The configuration uses 100 seeds, 100,000 LHS points, and `single` merging.
Increasing
`gamma` moves more work into parallel proposals per sequential iteration;
`max_iterations` is only a safety cap because the run checks convergence.

```{code-cell}
# -------- USER-ADJUSTABLE ORIGINAL PARISMC SETTINGS --------
original_10d_num_seeds = 100            # Increase if modes are missed.
original_10d_max_iterations = 10_000    # Reduce to cap sequential runtime.
original_10d_parallel_proposals = 100  # More work per sequential iteration.
original_10d_lhs_points = 100_000      # Increase if initialization misses modes.
original_10d_initial_covariance = 0.01**2  # Initial proposal covariance.
# -----------------------------------------------------------

original_10d_config = {
    "n_seed": original_10d_num_seeds,
    "max_iterations": original_10d_max_iterations,
    "gamma": original_10d_parallel_proposals,
    "alpha": 1_000,
    "trail_size": 1_000,
    "lhs_num": original_10d_lhs_points,
    "init_cov_scale": original_10d_initial_covariance,
    "seed_selection": "top_density",
    "merge_strategy": "single",
    "evidence_fraction": 0.5,
    "boundary_limiting": True,
    "use_beta": True,
    "integral_num": 100_000,
    "cov_jitter": 1e-10,
}
pd.Series({
    "seed particles": original_10d_config["n_seed"],
    "maximum sequential iterations": original_10d_config["max_iterations"],
    "parallel proposals per iteration (gamma)": original_10d_config["gamma"],
    "initial Latin-hypercube points": original_10d_config["lhs_num"],
    "merge strategy": original_10d_config["merge_strategy"],
})
```

#### Step 2b — Inspect a short original ParisMC evolution

The short run records evidence and live-process counts for plotting. It is not
used as the benchmark result. The live count changes only when processes
merge, so its diagnostic is a step plot; a flat section is expected.

```{code-cell}
def run_original_diagnostic(logdensity, ndim, config, rng_key, num_steps=200):
    algorithm = blackjax.parismc(logdensity, **config)
    rng_key, init_key = jax.random.split(rng_key)
    state = algorithm.init(jnp.full(ndim, 0.5), init_key)
    step = jax.jit(algorithm.step)
    logz_trace, alive_trace = [], []
    for _ in range(num_steps):
        rng_key, step_key = jax.random.split(rng_key)
        state, info = step(step_key, state)
        logz_trace.append(info.logZ)
        alive_trace.append(info.alive_count)
    return np.asarray(logz_trace), np.asarray(alive_trace)


ORIGINAL_DIAGNOSTIC_STEPS = 200
original_10d_diagnostic_trace, original_10d_alive_trace = run_original_diagnostic(
    paper_target.logdensity,
    paper_target.ndim,
    original_10d_config,
    jax.random.key(20260718),
    ORIGINAL_DIAGNOSTIC_STEPS,
)

fig, axes = plt.subplots(1, 2, figsize=(10, 3))
plot_evidence_diagnostic(axes[0], original_10d_diagnostic_trace, paper_target.reference_logz)
plot_alive_processes(axes[1], original_10d_alive_trace)
plt.tight_layout()
plt.show()
```

#### Step 2c — Run the full original ParisMC calculation

The full run uses the configured iteration count without progress printing,
trace collection, or host scalar reads inside the loop. The fresh result is
cached only after completion.

```{code-cell}
# ---------------- USER RUN CONTROL ----------------
RUN_ORIGINAL_10D = True  # Set False only when intentionally reusing the cache.
# --------------------------------------------------
ORIGINAL_CACHE = Path("parismc_original_gmm10_v5.npz")
original_10d_result = None

if RUN_ORIGINAL_10D:
    original_algorithm = blackjax.parismc(
        paper_target.logdensity,
        **original_10d_config,
    )
    key = jax.random.key(20260719)
    key, init_key = jax.random.split(key)
    state = original_algorithm.init(jnp.full(paper_target.ndim, 0.5), init_key)
    state, key = run_original_with_heartbeat(
        original_algorithm,
        state,
        key,
        original_10d_config["max_iterations"],
        "Original ParisMC 10D",
    )
    samples, weights = blackjax.parismc.weighted_samples(state)
    original_10d_result = SimpleNamespace(
        samples=samples,
        weights=weights,
        log_evidence=state.last_logZ,
        total_target_evaluations=state.total_evals,
        log_evidence_trace=jnp.empty((0,)),
        iterations=original_10d_config["max_iterations"],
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

#### Step 2d — Inspect original ParisMC

Check the numerical log-evidence error, target-evaluation cost, posterior ESS,
mode allocation, and corner plot. A useful recovery has non-negligible mass in
all ten modes and sampled clusters aligned with the red component centres.

```{code-cell}
if original_10d_result is not None:
    display(pd.DataFrame([result_summary("Original ParisMC", original_10d_result)]))
    display(pd.Series(mode_masses(original_10d_result), name="posterior mass", index=[f"mode {i}" for i in range(10)]))
    corner_plot(original_10d_result, "Original ParisMC posterior: first four dimensions");
```

#### Step 2e — Configure the TRD extension

The standard 10D configuration uses 1,280 tempered particles and derives the
remaining dimension-dependent settings automatically. The finalizer derives
its evaluation budget from the completed tempering and ParisMC stages. No
target-specific TRD adjustment is used here; apply changes through the
user-adjustable block in Section 3.

```{code-cell}
trd_10d_config = blackjax.parismc.trd_config(paper_target.ndim)

pd.Series({
    "tempering particles": trd_10d_config.tempered.num_particles,
    "tempering MCMC steps": trd_10d_config.tempered.num_mcmc_steps,
    "ParisMC trail size": trd_10d_config.trail_size,
    "ParisMC maximum iterations": trd_10d_config.max_iterations,
    "finalizer budget": "automatic",
})
```

#### Step 2f — Inspect a short TRD evolution

Run a small number of ParisMC iterations with diagnostics enabled. This run is
only for inspecting the evolution; its posterior is not used in the comparison.

```{code-cell}
TRD_DIAGNOSTIC_STEPS = 200
trd_10d_diagnostic_config = replace(
    trd_10d_config,
    max_iterations=TRD_DIAGNOSTIC_STEPS,
    convergence_warmup=TRD_DIAGNOSTIC_STEPS + 1,
    reseed_enabled=False,
    low_ess_handoff_enabled=False,
)
trd_10d_diagnostic = blackjax.parismc.trd(
    paper_target.logdensity,
    paper_target.ndim,
    config=trd_10d_diagnostic_config,
).run(
    jax.random.key(20260719),
    jnp.full(paper_target.ndim, 0.5),
    diagnostics=True,
)

fig, axes = plt.subplots(1, 2, figsize=(10, 3))
plot_evidence_diagnostic(
    axes[0], trd_10d_diagnostic.info.log_evidence_trace, paper_target.reference_logz
)
plot_alive_processes(axes[1], trd_10d_diagnostic.info.alive_process_trace)
plt.tight_layout()
plt.show()
```

#### Step 2g — Run the full TRD calculation

Execute this cell to run the complete TRD workflow: tempered initialization, ParisMC exploration, defensive importance sampling, and MCMC relaxation. It writes a separate cache after completion, so the original and TRD results remain independent.

```{code-cell}
# ---------------- USER RUN CONTROL ----------------
RUN_TRD_10D = True  # Set False only when intentionally reusing the cache.
# --------------------------------------------------
TRD_CACHE = Path("parismc_trd_gmm10_v12.npz")
trd_10d_result = None

if RUN_TRD_10D:
    trd_algorithm = blackjax.parismc.trd(
        paper_target.logdensity,
        paper_target.ndim,
        config=trd_10d_config,
    )
    workflow_result = trd_algorithm.run(
        jax.random.key(20260720),
        jnp.full(paper_target.ndim, 0.5),
        progress_fn=sparse_workflow_progress("TRD 10D"),
        diagnostics=False,
        progress_interval=FULL_PROGRESS_INTERVAL,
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

#### Step 2h — Inspect TRD and compare both live runs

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
    fig, axis = plt.subplots(figsize=(8, 3.8))
    axis.bar(x - 0.2, masses[0], width=0.4, color="#4C78A8", label="Original ParisMC")
    axis.bar(x + 0.2, masses[1], width=0.4, color="#E45756", label="TRD-ParisMC")
    axis.axhline(0.1, color="black", linestyle="--", linewidth=1.2, label="equal-mode mass")
    axis.set(xlabel="nearest mixture mode", ylabel="posterior mass", xticks=x)
    axis.grid(axis="y", alpha=0.2)
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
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
    fig, axis = plt.subplots(figsize=(6, 4))
    method_colors = {"Original ParisMC": "#4C78A8", "TRD-ParisMC": "#E45756"}
    for _, row in tradeoff.iterrows():
        axis.scatter(row["target evaluations"], abs(row["log Z error"]), s=70,
                     color=method_colors[row["method"]], label=row["method"], zorder=3)
    axis.set(yscale="log", xlabel="target evaluations", ylabel="absolute log Z error",
             title="10D mixture: cost versus evidence accuracy")
    axis.grid(alpha=0.2)
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    plt.show()
```

## 5. Run the four-mode Complex 20D target

The versioned `Complex 20D` benchmark has four narrow Gaussian modes and an
analytic finite-cube reference evidence. The comparison reports evidence,
mode allocation, target-evaluation cost, and four-dimensional corner plots.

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

Both configurations come from their public dimension-scaled helpers. At 20D,
TRD uses 2,560 tempered particles and enables the persistent-low-ESS handoff.
The recorded benchmark reached that handoff at iteration 340; the iteration is
determined from the run. Finalizer evaluations remain below the combined
tempering and ParisMC cost.

For this target, the original run uses the public dimension-scaled
configuration without target-specific evaluation matching. Convergence is
checked only when ParisMC has produced a fresh evidence update.

```{code-cell}
# -------- USER-ADJUSTABLE ORIGINAL PARISMC SETTINGS --------
complex20_expected_modes = 4          # Approximate separated regions.
complex20_initial_covariance = 0.0064 # Initial local proposal scale.
# -----------------------------------------------------------
complex20_original_config = blackjax.parismc.original_recommended_config(
    complex20_target.ndim,
    expected_num_modes=complex20_expected_modes,
    init_cov_scale=complex20_initial_covariance,
)
complex20_trd_config = blackjax.parismc.trd_config(complex20_target.ndim)
# No target-specific TRD override. Section 3 contains the user-adjustable block.

display(pd.Series(complex20_original_config, name="Original ParisMC"))
display(pd.Series({
    "tempered particles": complex20_trd_config.tempered.num_particles,
    "ParisMC maximum iterations": complex20_trd_config.max_iterations,
    "low-ESS handoff": complex20_trd_config.low_ess_handoff_enabled,
    "finalizer budget": "automatic",
}, name="TRD-ParisMC"))
```

Run both workflows. These are independent live calculations and use separate
cache files.

First inspect 200 ParisMC iterations with diagnostics enabled. The full result
below is produced by a separate run.

```{code-cell}
COMPLEX20_DIAGNOSTIC_STEPS = 200
complex20_original_logz_trace, complex20_original_alive_trace = run_original_diagnostic(
    complex20_target.logdensity,
    complex20_target.ndim,
    complex20_original_config,
    jax.random.key(20260723),
    COMPLEX20_DIAGNOSTIC_STEPS,
)
complex20_diagnostic_config = replace(
    complex20_trd_config,
    max_iterations=COMPLEX20_DIAGNOSTIC_STEPS,
    convergence_warmup=COMPLEX20_DIAGNOSTIC_STEPS + 1,
    reseed_enabled=False,
    low_ess_handoff_enabled=False,
)
complex20_diagnostic = blackjax.parismc.trd(
    complex20_target.logdensity,
    complex20_target.ndim,
    config=complex20_diagnostic_config,
).run(
    jax.random.key(20260724),
    jnp.full(complex20_target.ndim, 0.5),
    diagnostics=True,
)

fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
plot_evidence_diagnostic(
    axes[0, 0], complex20_original_logz_trace, complex20_target.reference_logz, "Original: evidence"
)
plot_alive_processes(axes[0, 1], complex20_original_alive_trace, "Original: alive processes")
plot_evidence_diagnostic(
    axes[1, 0], complex20_diagnostic.info.log_evidence_trace,
    complex20_target.reference_logz, "TRD: evidence"
)
plot_alive_processes(
    axes[1, 1],
    complex20_diagnostic.info.alive_process_trace,
    "TRD: alive processes",
)
plt.tight_layout()
plt.show()
```

Now run the full configurations. TRD diagnostics are disabled to avoid
per-iteration host transfers and callback overhead.

```{code-cell}
# ---------------- USER RUN CONTROL ----------------
RUN_COMPLEX20 = True
# --------------------------------------------------
COMPLEX20_ORIGINAL_CACHE = Path("parismc_original_complex20_v2.npz")
COMPLEX20_TRD_CACHE = Path("parismc_trd_complex20_benchmark_v6.npz")

if RUN_COMPLEX20:
    complex20_original_algorithm = blackjax.parismc(
        complex20_target.logdensity, **complex20_original_config
    )
    complex20_key = jax.random.key(20260725)
    complex20_key, complex20_init_key = jax.random.split(complex20_key)
    complex20_state = complex20_original_algorithm.init(
        jnp.full(complex20_target.ndim, 0.5), complex20_init_key
    )
    complex20_state, complex20_key = run_original_with_heartbeat(
        complex20_original_algorithm,
        complex20_state,
        complex20_key,
        complex20_original_config["max_iterations"],
        "Original ParisMC Complex 20D",
    )
    complex20_original_samples, complex20_original_weights = blackjax.parismc.weighted_samples(
        complex20_state
    )
    complex20_original_result = SimpleNamespace(
        samples=complex20_original_samples,
        weights=complex20_original_weights,
        log_evidence=complex20_state.last_logZ,
        total_target_evaluations=complex20_state.total_evals,
        log_evidence_trace=jnp.empty((0,)),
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
        progress_fn=sparse_workflow_progress("TRD Complex 20D"),
        diagnostics=False,
        progress_interval=FULL_PROGRESS_INTERVAL,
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
method_colors = {"Original ParisMC": "#4C78A8", "TRD-ParisMC": "#E45756"}
for _, row in complex20_tradeoff.iterrows():
    color = method_colors[row["method"]]
    axes[0].scatter(row["target evaluations"], row["absolute log Z error"], s=70, color=color, label=row["method"], zorder=3)
    axes[1].scatter(row["target evaluations"], row["mode-mass L1 error"], s=70, color=color, label=row["method"], zorder=3)
axes[0].set(xlabel="target evaluations", ylabel="absolute log Z error", yscale="log", title="Evidence accuracy")
axes[1].set(xlabel="target evaluations", ylabel="mode-mass L1 error", title="Posterior allocation accuracy")
for axis in axes:
    axis.grid(alpha=0.2)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=2, frameon=False)
fig.suptitle("Complex 20D: cost versus accuracy", y=1.04)
fig.tight_layout(rect=(0, 0, 1, 0.88))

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
fig, axis = plt.subplots(figsize=(9, 4))
mass_table.plot.bar(ax=axis, ylabel="posterior mass", xlabel="mode",
                    color=["#777777", "#4C78A8", "#E45756"])
axis.axhline(0.25, color="black", linestyle="--", linewidth=1.2, label="equal-mode mass")
axis.grid(axis="y", alpha=0.2)
handles, labels = axis.get_legend_handles_labels()
axis.get_legend().remove()
fig.suptitle("Complex 20D mode allocation", y=1.03)
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.86))
plt.show()
```

## 6. Run the 8D chirp-mass ridge

The chirp-mass benchmark is a single connected posterior represented by 24
overlapping narrow components along a curved ridge. Recovering one high-density
point is not sufficient: posterior draws should extend along the full ridge.

Here the first cached original run also stopped at iteration 209 and missed the
reference evidence by 1.30 nats. With the same original algorithm, running the
3,100-iteration cap gives `log Z = -27.27938` versus the analytic
`-27.27626` at 111,391 target evaluations. The cell therefore uses that cap
instead of treating unchanged intermediate `dlogZ` values as convergence.

```{code-cell}
chirp_target = targets_by_name["Chirp-Mass Ridge 8D"]
chirp_reference_samples = chirp_target.reference_sampler(12_000)
chirp_reference_result = SimpleNamespace(
    samples=chirp_reference_samples,
    weights=np.full(len(chirp_reference_samples), 1.0 / len(chirp_reference_samples)),
)

# -------- USER-ADJUSTABLE ORIGINAL PARISMC SETTING --------
chirp_initial_covariance = 0.0001  # Initial local proposal scale.
# -----------------------------------------------------------
chirp_original_config = blackjax.parismc.original_recommended_config(
    chirp_target.ndim,
    expected_num_modes=1,
    init_cov_scale=chirp_initial_covariance,
)
chirp_original_config["max_iterations"] = 3_100

chirp_trd_config = blackjax.parismc.trd_config(chirp_target.ndim)
# No target-specific TRD override. Section 3 contains the user-adjustable block.
```

Inspect a short evolution before running the full calculation.

```{code-cell}
CHIRP8_DIAGNOSTIC_STEPS = 200
chirp_original_logz_trace, chirp_original_alive_trace = run_original_diagnostic(
    chirp_target.logdensity,
    chirp_target.ndim,
    chirp_original_config,
    jax.random.key(20260725),
    CHIRP8_DIAGNOSTIC_STEPS,
)
chirp_diagnostic_config = replace(
    chirp_trd_config,
    max_iterations=CHIRP8_DIAGNOSTIC_STEPS,
    convergence_warmup=CHIRP8_DIAGNOSTIC_STEPS + 1,
    reseed_enabled=False,
    low_ess_handoff_enabled=False,
)
chirp_diagnostic = blackjax.parismc.trd(
    chirp_target.logdensity,
    chirp_target.ndim,
    config=chirp_diagnostic_config,
).run(
    jax.random.key(20260726),
    jnp.full(chirp_target.ndim, 0.5),
    diagnostics=True,
)

fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
plot_evidence_diagnostic(
    axes[0, 0], chirp_original_logz_trace, chirp_target.reference_logz, "Original: evidence"
)
plot_alive_processes(axes[0, 1], chirp_original_alive_trace, "Original: alive processes")
plot_evidence_diagnostic(
    axes[1, 0], chirp_diagnostic.info.log_evidence_trace,
    chirp_target.reference_logz, "TRD: evidence"
)
plot_alive_processes(
    axes[1, 1],
    chirp_diagnostic.info.alive_process_trace,
    "TRD: alive processes",
)
plt.tight_layout()
plt.show()
```

The full TRD run disables diagnostics. Its returned posterior and evidence are
used in the comparisons below.

```{code-cell}
# ---------------- USER RUN CONTROL ----------------
RUN_CHIRP8 = True
# --------------------------------------------------
CHIRP_ORIGINAL_CACHE = Path("parismc_original_chirp8_iter3100_v4.npz")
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
    chirp_state, chirp_key = run_original_with_heartbeat(
        chirp_original,
        chirp_state,
        chirp_key,
        chirp_original_config["max_iterations"],
        "Original ParisMC chirp ridge 8D",
    )
    chirp_samples, chirp_weights = blackjax.parismc.weighted_samples(chirp_state)
    chirp_original_result = SimpleNamespace(
        samples=chirp_samples,
        weights=chirp_weights,
        log_evidence=chirp_state.last_logZ,
        total_target_evaluations=chirp_state.total_evals,
        log_evidence_trace=jnp.empty((0,)),
    )
    np.savez_compressed(
        CHIRP_ORIGINAL_CACHE,
        samples=np.asarray(chirp_samples),
        weights=np.asarray(chirp_weights),
        log_evidence=float(chirp_state.last_logZ),
        total_target_evaluations=int(chirp_state.total_evals),
        log_evidence_trace=np.empty((0,)),
    )

    chirp_workflow = blackjax.parismc.trd(
        chirp_target.logdensity, chirp_target.ndim, config=chirp_trd_config
    ).run(
        jax.random.key(20260728),
        jnp.full(chirp_target.ndim, 0.5),
        progress_fn=sparse_workflow_progress("TRD Chirp 8D"),
        diagnostics=False,
        progress_interval=FULL_PROGRESS_INTERVAL,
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
method_colors = {"Original ParisMC": "#4C78A8", "TRD-ParisMC": "#E45756"}
for _, row in chirp_tradeoff.iterrows():
    color = method_colors[row["method"]]
    axes[0].scatter(row["target evaluations"], row["absolute log Z error"], s=70, color=color, label=row["method"], zorder=3)
    axes[1].scatter(row["target evaluations"], row["ridge anchors above 0.5% mass"], s=70, color=color, label=row["method"], zorder=3)
axes[0].set(xlabel="target evaluations", ylabel="absolute log Z error", yscale="log", title="Evidence accuracy")
axes[1].set(xlabel="target evaluations", ylabel="ridge anchors above 0.5% mass", title="Ridge coverage")
for axis in axes:
    axis.grid(alpha=0.2)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=2, frameon=False)
fig.suptitle("Chirp-mass ridge 8D: cost versus accuracy", y=1.04)
fig.tight_layout(rect=(0, 0, 1, 0.88))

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
for axis in axes:
    axis.grid(alpha=0.15)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3,
           frameon=False, markerscale=3)
fig.tight_layout(rect=(0, 0, 1, 0.9))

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

1. **Original ParisMC** uses the dimension-scaled configuration.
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
handles, labels = axes[0].get_legend_handles_labels()
for ax in axes:
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.9))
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

Use `original_corrected_config` for the compact configuration shown in Section
1. For a new problem, start with `original_recommended_config` and pass the
returned dictionary to `blackjax.parismc`.

For TRD, create the dimension-scaled configuration with `trd_config(ndim)`,
apply any required overrides, and pass it to `blackjax.parismc.trd`.
The result contains the evidence estimate, equal-weight posterior samples, the
evaluation count, and the final ParisMC state. Start by plotting the samples
and checking several random keys before changing individual settings.
