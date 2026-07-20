# ParisMC

ParisMC implements Parallel Adaptive Reweighting Importance Sampling (PARIS)
in JAX {cite:p}`liu2026paris`. It targets multimodal distributions on the unit
cube and returns weighted posterior samples and a Bayesian evidence estimate.

## Original ParisMC configuration

`original_corrected_config` selects top-density LHS seeds, weight-based
`single` merging, and the latter half of each process history for evidence
estimation:

```python
config = blackjax.parismc.original_corrected_config(ndim=2)
algorithm = blackjax.parismc(logdensity_fn, **config)
```

Proposals outside the unit cube are rejected. Supply
`external_seed_covariances` with shape
`(n_seed, ndim, ndim)` when each process needs a distinct initial covariance.

## 10D Gaussian Mixture Model benchmark

The 10D target contains ten equally weighted narrow Gaussian components in the
physical box $[-0.2, 1.2]^{10}$. Its configuration uses 100 seeds, 100,000 LHS
points, a 1,000-sample weight window, a 1,000-attempt proposal limit, and
covariance updates every 100 iterations. The finite-box integral and component
locations provide direct evidence and mode-coverage checks.

See {doc}`examples/parismc` for the target definition, live ParisMC and TRD
runs, evidence traces, mode allocation, and corner plots.

## Core algorithm

Each active process owns a sample-centred Gaussian mixture. A mixture component
is centred at every retained sample, its coefficient is derived from that
sample's current importance weight, and its covariance is periodically updated
from weighted local moments. One iteration performs the following operations:

1. Draw proposal candidates independently for every active process.
2. Evaluate the target and accept the first candidate inside the unit cube.
3. Update deterministic-mixture proposal denominators for the sliding window.
4. Recompute local importance weights and periodically update covariance.
5. Merge processes whose proposal geometry indicates that they cover the same
   region.
6. Estimate evidence from the weighted process histories.

The rolling denominator adds the new proposal contribution and removes the
expired contribution. This avoids a full quadratic recomputation over all
historical proposals. Samples outside the window become fixed history while
recent samples continue to adapt.

## Computational controls

- State is a fixed-shape `ParisMCState` pytree. Preallocated arrays and masks
  make the transition compatible with `jax.jit`, `jax.vmap`, and accelerators.
- Proposal generation and process updates use batched JAX primitives.
- Proposal denominators are maintained in log space. Unsafe rolling
  subtraction triggers an exact window repair, preventing silent underflow in
  high dimensions.
- The default seed selector balances density and spatial diversity. Set
  `seed_selection="top_density"` to select candidates by density rank.
- Mahalanobis, symmetric-KL, and unscented Jensen-Shannon merge rules are
  available. `merge_dist` sets the corresponding merge threshold directly.
- Covariance validity uses a log-determinant floor of `-100`, diagonal jitter,
  and finite-value guards.

## TRD extension

TRD adds tempered discovery and a bounded posterior finalizer around ParisMC.

### 1. Tempered discovery

Adaptive tempered SMC moves particles from the unit-cube prior to the target.
The particle count is `128 * ndim`. After tempering, TRD removes the lowest
10% of finite-density particles and selects `n_seed` locations by iterative
farthest-point selection in posterior-standardized coordinates. This prevents
one well-populated region from occupying the entire seed set.

Each seed receives a local full covariance estimated from nearby tempered
particles. The automatic neighbourhood size is

```text
min(max(2 * ndim + 1, 4 * num_particles // n_seed), num_particles)
```

and the estimate is regularized as 80% full covariance, 20% diagonal
covariance, plus diagonal jitter.

### 2. ParisMC exploration

ParisMC starts from the selected locations and local covariances. The standard
dimension rules are:

- `trail_size = 500` through 3D;
- `trail_size = 2_000` from 4D through 11D;
- `trail_size = floor(2_000 * ndim / 12)` from 12D upward;
- `max_iterations = 2_000` through 3D; otherwise
  `10_000 + 20 * ndim + 30 * ndim * sqrt(ndim)`;
- `lhs_num = 100 + max(100 * ndim, 10 * ndim**2)`; and
- Jensen--Shannon merging is checked after a 10-iteration warmup.

For 20D and higher, the standard configuration also monitors raw posterior
ESS between iterations 300 and 500. Five checks below 1% trigger finalization.
The handoff iteration is determined from the observed ESS sequence.

### 3. Bounded finalization

The finalizer budget is computed only after tempering and ParisMC have run.
Let `E` be their combined target-evaluation count. For adaptive
full-covariance finalization, a pilot of approximately `E / 10` points is used
within five defensive-IS-equivalent batches. These batches consume at most
half of `E`. The remaining budget funds random-walk MCMC, using at least
`12 * ndim` transitions per chain and at most 2,000 chains. The implementation
checks the invariant

```text
finalizer target evaluations < tempered + ParisMC target evaluations.
```

The pilot and relaxed particles fit a broad full-covariance proposal. Fresh
adaptive draws provide the evidence estimate. The returned posterior combines
fresh defensive-IS draws, relaxed MCMC particles, and adaptive
full-covariance IS draws. Each group receives mass proportional to its measured
ESS, so group size alone does not determine its influence. Proposal generation,
target evaluation, and mixture-density evaluation are batched to bound device
memory.

`blackjax.parismc.trd_mcmc_steps` and `blackjax.parismc.trd_budget` expose the
basic dimension and budget calculations. The full five-batch policy is selected
by `TRDFinalizerConfig(adaptive_full_covariance_is=True)` and is already enabled
by `trd_config(ndim)`.

Raw `dlogZ` measures movement of the evidence estimate, not posterior quality.
When repeated raw runs show incomplete mode coverage or persistent weight
concentration, compare TRD against raw ParisMC at approximately matched target
evaluations.

## API levels

`blackjax.parismc` exposes the BlackJAX `init`/`step` interface for the core
transition. TRD is available as `blackjax.parismc.trd`, with
dimension-scaled settings from `blackjax.parismc.trd_config(ndim)`. Configuration
objects are immutable dataclasses and can be overridden explicitly with
`dataclasses.replace`.

`algorithm.run(..., diagnostics=False)` disables trace collection, convergence
checks, low-ESS handoff, and reseeding during the ParisMC stage. Without a
progress interval it also disables callbacks. The stage runs to `max_iterations`
without per-iteration device-to-host diagnostic transfers. Final posterior and
evidence fields remain available.

For a low-overhead heartbeat, pass a callback and a sparse interval:

```python
result = algorithm.run(
    key,
    position,
    progress_fn=progress,
    diagnostics=False,
    progress_interval=100,
)
```

These updates contain only the phase and Python loop count; they do not restore
trace collection or device diagnostic reads.

See {doc}`examples/parismc` for a minimal kernel example and
{doc}`parismc_modes` for complete workflow commands.
