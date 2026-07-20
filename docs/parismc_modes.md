# ParisMC and TRD workflows

BlackJAX exposes the original ParisMC transition and the TRD extension from the
same `blackjax.parismc` namespace.

## Original ParisMC

The original transition uses the standard BlackJAX `SamplingAlgorithm`
interface:

```python
import jax
import jax.numpy as jnp
import blackjax

def logdensity(position):
    return -0.5 * jnp.sum(position**2)

config = blackjax.parismc.original_corrected_config(ndim=2)
algorithm = blackjax.parismc(logdensity, **config)

key = jax.random.key(42)
key, init_key = jax.random.split(key)
state = algorithm.init(jnp.full((2,), 0.5), init_key)
step = jax.jit(algorithm.step)

for _ in range(config["max_iterations"]):
    key, step_key = jax.random.split(key)
    state, info = step(step_key, state)

samples, weights = blackjax.parismc.weighted_samples(state)
```

The raw `init`/`step` API does not print or invoke host callbacks. `ParisMCInfo`
remains on the JAX device until application code converts or prints its fields.

`original_corrected_config` uses top-density initialization, `single` merging,
and a latter-50% evidence window. Proposals outside the unit cube are rejected.
For a new target, `original_recommended_config` scales seed count, initialization
size, and iteration limits with dimension and expected mode count:

```python
config = blackjax.parismc.original_recommended_config(
    ndim=8,
    expected_num_modes=3,
)
```

PARIS is Parallel Adaptive Reweighting Importance Sampling
{cite:p}`liu2026paris`. [Source code](https://github.com/mx-Liu123/parismc) is
available with the method reference.

## TRD extension

TRD combines three stages:

1. Adaptive tempered SMC discovers separated regions and supplies local
   full-covariance seed proposals.
2. ParisMC adapts parallel local importance proposals.
3. A budget-bounded finalizer performs defensive importance sampling,
   dimension-scaled MCMC relaxation, and adaptive full-covariance importance
   sampling.

Construct it through the ParisMC API:

```python
ndim = 20
config = blackjax.parismc.trd_config(ndim)
algorithm = blackjax.parismc.trd(
    logdensity,
    ndim=ndim,
    config=config,
)
result = algorithm.run(jax.random.key(42), jnp.full((ndim,), 0.5))
```

Set `diagnostics=False` to run the ParisMC stage without progress callbacks,
trace collection, convergence checks, low-ESS checks, or reseeding:

```python
result = algorithm.run(
    jax.random.key(42),
    jnp.full((ndim,), 0.5),
    diagnostics=False,
)
```

This mode avoids per-iteration device-to-host diagnostic transfers and runs
ParisMC to `config.max_iterations`. Final evidence, posterior, acceptance, and
evaluation-count fields are still returned.

Add sparse heartbeat updates without enabling diagnostics:

```python
result = algorithm.run(
    jax.random.key(42),
    jnp.full((ndim,), 0.5),
    progress_fn=progress,
    diagnostics=False,
    progress_interval=100,
)
```

The callback receives stage boundaries and every 100th ParisMC iteration. It
does not cause device-to-host transfers of sampler statistics.

The result provides:

- `result.samples` and `result.weights`: the final posterior approximation;
- `result.info.log_evidence`: the defensive-IS evidence estimate;
- `result.info.importance_ess` and `mcmc_acceptance_rate`: finalizer diagnostics;
- per-stage and total target-evaluation counts;
- ParisMC evidence and live-process traces; and
- `result.parismc_state`: the final raw ParisMC state.

The factory returns an `AdaptationAlgorithm` because `run` represents a finite
initialization, adaptation, and finalization schedule. Raw ParisMC remains a
`SamplingAlgorithm` with pure `init` and `step` functions.

## Configuration

`trd_config(ndim)` returns the standard dimension-scaled configuration:

- `128 * ndim` tempered particles;
- standardized farthest-point seed selection after a 10% density-tail cut;
- local covariance neighbourhoods that grow with dimension and particles per
  seed;
- trail sizes of 500 through 3D, 2,000 through 11D, and approximately
  `2_000 * ndim / 12` thereafter;
- at least `12 * ndim` MCMC relaxation steps;
- adaptive full-covariance defensive IS; and
- an ESS-triggered early finalizer handoff for dimensions 20 and above.

The settings are immutable nested dataclasses. Use `dataclasses.replace` to
record an override explicitly:

```python
from dataclasses import replace

config = blackjax.parismc.trd_config(ndim)
config = replace(
    config,
    tempered=replace(config.tempered, num_mcmc_steps=3),
    finalizer=replace(config.finalizer, evaluation_batch_size=2_048),
)
```

The main user-facing controls are:

| Goal | Parameter |
|---|---|
| Limit ParisMC exploration | `max_iterations` |
| Increase tempered mode coverage | `tempered.num_particles` |
| Improve tempered movement on correlated targets | `tempered.num_mcmc_steps` |
| Add parallel region proposals | `n_seed` |
| Reduce finalizer device memory | `finalizer.evaluation_batch_size` |

Keep the defaults unless diagnostics indicate a coverage, movement, or memory
problem. Reducing `max_iterations` preserves the standard tempered discovery
stage when a smaller evaluation budget is required.

### Evaluation budget

The standard finalizer resolves its size from the complete exploration cost:
tempered initialization plus ParisMC. In the adaptive full-covariance path,
five defensive-IS-equivalent batches receive at most half of that budget. The
remainder funds MCMC, after converting evaluations to chains using the
dimension-scaled relaxation length and applying the 2,000-chain cap.

The returned posterior contains three independently evaluated groups:
defensive IS, relaxed MCMC, and adaptive full-covariance IS. Their posterior
mass fractions are proportional to measured group ESS, not sample count.

For the simpler non-adaptive finalizer, `trd_budget` exposes the strict
sub-exploration allocation for planning and inspection:

```python
budget = blackjax.parismc.trd_budget(
    parismc_evaluations=100_000,  # exploration evaluations available to finalization
    ndim=20,
)
assert budget.target_evaluations < 100_000
```

For every automatic path, finalizer evaluations must remain below exploration
evaluations. The relaxation length is at least `12 * ndim`; inspect it with
`blackjax.parismc.trd_mcmc_steps(requested_steps, ndim)`.

The lower-level `tempered_initialization` and `relaxed_defensive_is` functions
remain available from `blackjax.adaptation.parismc_workflow` for applications
that need custom orchestration.

## Target convention and cost accounting

ParisMC targets are represented on `[0, 1]^d`. Include the Jacobian of any
parameter transform in the supplied log density unless it is already encoded
by the prior transform.

Reported target evaluations count calls to the supplied log density. The TRD
total includes tempered initialization, ParisMC, covariance construction,
defensive and adaptive importance draws, and posterior MCMC proposals. Reused
seed log densities are not counted twice. The result reports the tempered,
ParisMC, and finalizer counts separately so the budget invariant can be checked
directly.

Use raw ParisMC when the original weighted transition is the object of study.
Consider TRD when repeated raw runs show incomplete mode coverage, persistent
weight concentration, or biased marginals. Compare methods using repeated keys
and approximately matched target-evaluation counts.

See {doc}`examples/parismc` for executable API examples and cost-matched
comparisons on analytic targets.
