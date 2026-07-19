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

TRD is a finite workflow around the original transition:

1. Adaptive tempered SMC supplies dispersed seed positions and covariance
   estimates.
2. ParisMC adapts its parallel local proposals from those seeds.
3. A Gaussian mixture extracted from the live processes, together with a small
   uniform component, provides defensive importance draws for evidence
   estimation. Importance-resampled particles are relaxed with random-walk
   MCMC to return equal-weight posterior draws.

The relaxation length scales as at least `12 * ndim`. Its evaluation budget is
resolved from the evaluations already used by ParisMC and is strictly smaller
than the ParisMC stage. These policies are exposed by
`blackjax.parismc.trd_mcmc_steps` and `blackjax.parismc.trd_budget`.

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
