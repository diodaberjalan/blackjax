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

`original_corrected_config` reproduces the upstream quick-start controls while
retaining BlackJAX's valid rejection of proposals outside the unit cube. For a
new target, `original_recommended_config` applies the upstream dimension and
expected-mode guidance:

```python
config = blackjax.parismc.original_recommended_config(
    ndim=8,
    expected_num_modes=3,
)
```

The implementation follows PARIS, Parallel Adaptive Reweighting Importance
Sampling {cite:p}`liu2026paris`, and the public
[reference implementation](https://github.com/mx-Liu123/parismc).

## TRD extension

TRD combines three stages:

1. Adaptive tempered SMC supplies seed positions and covariance estimates.
2. ParisMC adapts parallel local importance proposals.
3. A relaxed defensive-importance-sampling finalizer estimates evidence and
   returns equal-weight posterior draws.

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

The result provides:

- `result.samples` and `result.weights`: the final posterior approximation;
- `result.info.log_evidence`: the defensive-IS evidence estimate;
- `result.info.importance_ess` and `mcmc_acceptance_rate`: finalizer
  diagnostics;
- per-stage and total target-evaluation counts;
- ParisMC evidence and live-process traces; and
- `result.parismc_state`: the final raw ParisMC state.

The factory returns an `AdaptationAlgorithm` because `run` represents a finite
initialization, adaptation, and finalization schedule. Raw ParisMC remains a
`SamplingAlgorithm` with pure `init` and `step` functions.

## Configuration

`trd_config(ndim)` is the public dimension-scaled preset. It uses `128 * ndim`
tempered particles and immutable nested dataclasses. Use `dataclasses.replace`
to record an override explicitly:

```python
from dataclasses import replace

config = blackjax.parismc.trd_config(ndim)
config = replace(
    config,
    tempered=replace(config.tempered, num_mcmc_steps=3),
    finalizer=replace(config.finalizer, uniform_proposal_weight=0.02),
)
```

The finalizer normally resolves its sample counts from the evaluations used by
the ParisMC stage. `trd_budget` exposes the same strict sub-ParisMC allocation
for planning and inspection:

```python
budget = blackjax.parismc.trd_budget(
    parismc_evaluations=100_000,
    ndim=20,
)
assert budget.target_evaluations < 100_000
```

The relaxation length is at least `12 * ndim`; inspect it with
`blackjax.parismc.trd_mcmc_steps(requested_steps, ndim)`.

The lower-level `tempered_initialization` and `relaxed_defensive_is` functions
remain available from `blackjax.adaptation.parismc_workflow` for applications
that need custom orchestration.

## Target convention and cost accounting

ParisMC targets are represented on `[0, 1]^d`. Include the Jacobian of any
parameter transform in the supplied log density unless it is already encoded
by the prior transform.

Reported target evaluations count calls to the supplied log density. The TRD
total includes tempered initialization, ParisMC, local/global covariance
construction, defensive importance draws, and posterior MCMC proposals.
Reused seed log densities are not counted twice.

Use raw ParisMC when the original weighted transition is the object of study.
TRD is intended for cases where repeated raw runs show incomplete mode
coverage, persistent weight concentration, or biased marginals. Compare methods
using repeated keys and approximately matched target-evaluation counts.

The executable {doc}`examples/parismc` tutorial demonstrates both APIs and a
cost-matched comparison on analytic targets.
