# ParisMC

## Corrected original configuration

The original repository's README configuration is available as an opt-in
preset without changing BlackJAX's existing defaults:

```python
config = blackjax.parismc.original_corrected_config(ndim=2)
algorithm = blackjax.parismc(logdensity_fn, **config)
```

This selects top-density LHS seeds, the original weight-based `single` merge
rule, and its latter-50% evidence window. BlackJAX deliberately retains valid
unit-cube rejection rather than accepting out-of-bounds proposals as the
upstream implementation can. Supply `external_seed_covariances` with shape
`(n_seed, ndim, ndim)` when each process needs a distinct initial covariance.

ParisMC is a JAX implementation of Parallel Adaptive Reweighting Importance
Sampling (PARIS) {cite:p}`liu2026paris`. It targets multimodal distributions on
the unit cube and estimates both posterior expectations and Bayesian evidence.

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

The rolling denominator is the important computational device. Adding the new
proposal contribution and removing the expired contribution avoids a full
quadratic recomputation over all historical proposals. Samples outside the
window become fixed history while recent samples continue to adapt.

## Differences from the reference implementation

The implementation follows the paper's sample-centred mixtures, rolling
denominators, covariance updates, parallel processes, and merging structure,
but it is not a line-for-line port of
[mx-Liu123/parismc](https://github.com/mx-Liu123/parismc):

- State is a fixed-shape `ParisMCState` pytree. Preallocated arrays and masks
  make the transition compatible with `jax.jit`, `jax.vmap`, and accelerators.
- Proposal generation and process updates are batched with JAX primitives
  rather than Python multiprocessing.
- Proposal denominators are maintained in log space. Unsafe rolling
  subtraction triggers an exact window repair, preventing silent underflow in
  high dimensions.
- The default seed selector balances density and spatial diversity. Set
  `seed_selection="top_density"` for the reference implementation's top-density
  behaviour.
- Mahalanobis, symmetric-KL, and unscented Jensen-Shannon merge rules are
  available. An explicit `merge_dist=4.0` provides the reference-compatible
  Mahalanobis threshold.
- Covariance validity uses a conservative log-determinant floor of `-100`
  rather than the reference code's `-500`, plus diagonal jitter and finite-value
  guards.

These changes preserve the adaptive importance-sampling mechanism while making
the transition functional and numerically stable on CPU, GPU, and TPU.

## TRD extension

TRD is a finite workflow around the original transition. Its standard
configuration is the one validated by the completed 18-target benchmark.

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
This is a data-dependent handoff; iteration 340 in the validation run was an
outcome, not a fixed stopping iteration.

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

`blackjax.parismc` exposes the standard BlackJAX `init`/`step` interface for the
core transition. The extension is available as `blackjax.parismc.trd`, with
dimension-scaled settings from `blackjax.parismc.trd_config(ndim)`. Configuration
objects are immutable dataclasses and can be overridden explicitly with
`dataclasses.replace`.

See {doc}`examples/parismc` for a minimal kernel example and
{doc}`parismc_modes` for complete workflow commands.
