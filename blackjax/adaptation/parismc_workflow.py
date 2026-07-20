# Copyright 2020- The Blackjax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tempered initialization and relaxed defensive-IS for ParisMC."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple, Protocol, cast

import jax
import jax.numpy as jnp
import numpy as np

from blackjax.base import AdaptationAlgorithm
from blackjax.mcmc import parismc
from blackjax.types import Array, PRNGKey

__all__ = [
    "ParisMCWorkflowConfig",
    "ParisMCWorkflowInfo",
    "ParisMCWorkflowResult",
    "RelaxedDefensiveISResult",
    "TemperedInitializationConfig",
    "TemperedInitializationResult",
    "RelaxedDefensiveISConfig",
    "TRDBudget",
    "build_workflow",
    "default_config",
    "relaxed_defensive_is",
    "tempered_initialization",
    "trd_budget",
    "trd_config",
    "trd_mcmc_steps",
    "as_top_level_api",
]


class LogDensity(Protocol):
    """Callable protocol for scalar log-density functions."""

    def __call__(self, position: Array) -> Array:
        """Evaluate the scalar log density at ``position``."""


ProgressCallback = Callable[[str, int, int], None]


@dataclass(frozen=True, slots=True)
class TemperedInitializationConfig:
    """Settings for the adaptive tempered-SMC seed discovery phase.

    Parameters
    ----------
    num_particles
        Number of SMC particles.
    num_mcmc_steps
        HMC mutations at each temperature.
    num_integration_steps
        Leapfrog steps per HMC mutation.
    max_tempering_steps
        Safety cap for the adaptive temperature schedule.
    target_ess
        Relative ESS used to select the next temperature.
    step_size
        HMC leapfrog step size on the unit cube.
    seed_diversity_radius
        Minimum Euclidean separation used for the first density-ordered seed
        pass. Remaining slots are then filled in density order.
    seed_selection_strategy
        ``"density_diverse"`` uses the radius-based selection above.
        ``"standardized_farthest"`` discards the lowest-density tail, then
        selects farthest points in posterior-standardized coordinates.
    """

    num_particles: int = 512
    num_mcmc_steps: int = 2
    num_integration_steps: int = 8
    max_tempering_steps: int = 60
    target_ess: float = 0.8
    step_size: float = 0.03
    seed_diversity_radius: float = 0.15
    seed_selection_strategy: str = "density_diverse"
    seed_quality_quantile: float = 0.10
    local_covariance_neighbours: int | None = None
    local_covariance_shrinkage: float = 0.20


@dataclass(frozen=True, slots=True)
class RelaxedDefensiveISConfig:
    """Settings for evidence estimation and posterior relaxation.

    Parameters
    ----------
    num_importance_samples
        Draws used by the defensive evidence estimator. ``None`` uses 50% of
        the target evaluations performed by the raw ParisMC phase.
    num_mcmc_chains
        Equal-weight posterior chains returned by the workflow. ``None`` uses
        5% of the target evaluations performed by the raw ParisMC phase.
    num_mcmc_steps
        Random-walk mutations per chain.
    random_walk_scale
        Proposal scale. ``None`` uses ``min(2.38 / sqrt(ndim), 1)``.
    uniform_proposal_weight
        Unit-cube uniform mass guaranteeing global proposal support.
    covariance_inflation
        Multiplier applied to the regularized global proposal covariance.
    global_proposal_weight
        Mixture mass assigned to the broad tempered component. The remaining
        Gaussian mass is distributed over live ParisMC processes.
    use_local_laplace_covariances
        Replace adaptive process covariances with local Hessian estimates.
    stratified_component_sampling
        Allocate importance draws stratified by mixture-component mass.
    systematic_resampling
        Use low-variance systematic resampling. ``False`` selects multinomial
        resampling.
    use_component_local_mcmc
        Relax each chain with its selected component covariance instead of one
        global posterior covariance.
    component_weight_exponent
        Power applied to live-process weights before normalization. ``0``
        allocates equally across live modes; ``1`` preserves process weights.
    local_covariance_inflation
        Multiplier applied to each local Laplace covariance.
    local_covariance_jitter
        Diagonal regularization added to every local covariance.
    importance_sample_fraction
        Optional importance-draw fraction of the complete exploration cost.
        ``None`` uses the generic strict sub-exploration budget allocator.
    mcmc_evaluation_fraction
        Optional fraction of exploration evaluations assigned to MCMC. The
        workflow divides this budget by the dimension-scaled number of MCMC
        steps to obtain a chain count, then applies ``max_mcmc_chains``.
    evaluation_batch_size
        Maximum points evaluated together in defensive mixture operations.
    """

    num_importance_samples: int | None = None
    num_mcmc_chains: int | None = None
    num_mcmc_steps: int = 10
    random_walk_scale: float | None = None
    uniform_proposal_weight: float = 0.01
    covariance_inflation: float = 1.0
    global_proposal_weight: float = 0.1
    use_local_laplace_covariances: bool = True
    stratified_component_sampling: bool = True
    systematic_resampling: bool = True
    use_component_local_mcmc: bool = True
    component_weight_exponent: float = 1.0
    local_covariance_inflation: float = 1.0
    local_covariance_jitter: float = 1e-6
    importance_sample_fraction: float | None = None
    mcmc_evaluation_fraction: float | None = None
    max_mcmc_chains: int = 2_000
    evaluation_batch_size: int = 4_096
    adaptive_full_covariance_is: bool = False


@dataclass(frozen=True, slots=True)
class ParisMCWorkflowConfig:
    """Complete configuration for tempered relaxed-defIS ParisMC.

    ``merge_warmup_steps`` protects distinct seed clusters from merging for the
    requested number of ParisMC iterations. Default seeds each form a separate
    cluster, so this acts as a merge delay. ``merge_interval`` controls merge
    frequency; one checks every iteration, while larger values reduce cost.

    The optional persistent-low-ESS handoff is target-agnostic. Between
    ``low_ess_handoff_start`` and ``low_ess_handoff_end``, it measures the ESS
    fraction at the configured interval and enters the finalizer after the
    requested number of consecutive low-ESS checks. ``None`` leaves the end of
    the checking window open.
    """

    n_seed: int = 100
    max_iterations: int = 10_000
    gamma: int = 100
    alpha: int = 200
    trail_size: int = 2_000
    lhs_num: int = 4_000
    merge_dist: float = 0.5
    merge_warmup_steps: int = 10
    merge_interval: int = 1
    evidence_fraction: float = 0.25
    merge_strategy: str = "js"
    convergence_threshold: float = 0.01
    convergence_warmup: int = 200
    convergence_patience: int = 8
    low_ess_handoff_enabled: bool = False
    low_ess_handoff_start: int = 300
    low_ess_handoff_end: int | None = 500
    low_ess_handoff_max_fraction: float = 0.01
    low_ess_handoff_patience: int = 5
    low_ess_handoff_check_interval: int = 10
    reseed_enabled: bool = True
    reseed_live_threshold: int = 8
    reseed_stability_iterations: int = 100
    reseed_num_new_seeds: int = 100
    reseed_sigma: float = 5.0
    tempered: TemperedInitializationConfig = field(
        default_factory=TemperedInitializationConfig
    )
    finalizer: RelaxedDefensiveISConfig = field(
        default_factory=RelaxedDefensiveISConfig
    )


class ParisMCWorkflowInfo(NamedTuple):
    """Diagnostics and target-evaluation accounting for a workflow run."""

    log_evidence: Array
    tempered_log_evidence: Array
    importance_ess: Array
    mcmc_acceptance_rate: Array
    parismc_iterations: Array
    tempering_steps: Array
    target_evaluations: Array
    log_evidence_trace: Array
    alive_process_trace: Array
    tempered_target_evaluations: Array
    parismc_target_evaluations: Array
    finalizer_target_evaluations: Array
    reseed_count: Array
    reseed_iteration: Array
    low_ess_handoff_triggered: Array
    low_ess_handoff_iteration: Array


class ParisMCWorkflowResult(NamedTuple):
    """Posterior, evidence, and final ParisMC state returned by the workflow."""

    samples: Array
    weights: Array
    parismc_state: parismc.ParisMCState
    info: ParisMCWorkflowInfo


class TemperedInitializationResult(NamedTuple):
    """Seed geometry and evidence returned by tempered initialization."""

    seed_points: Array
    seed_logdensities: Array
    seed_covariances: Array
    global_mean: Array
    global_covariance: Array
    num_steps: int
    target_evaluations: int
    log_evidence: Array


class RelaxedDefensiveISResult(NamedTuple):
    """Evidence and posterior returned by relaxed defensive importance sampling."""

    samples: Array
    weights: Array
    log_evidence: Array
    importance_ess: Array
    mcmc_acceptance_rate: Array
    target_evaluations: int


class TRDBudget(NamedTuple):
    """Resolved target-evaluation budget for the TRD finalizer."""

    num_importance_samples: int
    num_mcmc_chains: int
    num_mcmc_steps: int
    target_evaluations: int


def trd_mcmc_steps(requested_steps: int, ndim: int) -> int:
    """Return the dimension-scaled TRD relaxation length."""
    if requested_steps < 1 or ndim < 1:
        raise ValueError("requested_steps and ndim must be positive")
    return max(int(requested_steps), 12 * int(ndim))


def trd_budget(
    parismc_evaluations: int,
    ndim: int,
    *,
    requested_mcmc_steps: int = 10,
    importance_evaluations_per_draw: int = 1,
    overhead_evaluations: int = 0,
    max_mcmc_chains: int = 2_000,
) -> TRDBudget:
    """Allocate a strict sub-ParisMC TRD finalizer budget.

    Two thirds of the available evaluations are assigned to defensive
    importance sampling and one third to dimension-scaled MCMC relaxation.
    ``importance_evaluations_per_draw`` accounts for adaptive proposal paths
    that evaluate a pilot and additional fitted-proposal draws.
    """
    if parismc_evaluations < 2:
        raise ValueError("parismc_evaluations must be at least two")
    if ndim < 1 or importance_evaluations_per_draw < 1:
        raise ValueError("ndim and importance_evaluations_per_draw must be positive")
    if overhead_evaluations < 0 or max_mcmc_chains < 1:
        raise ValueError("overhead_evaluations must be non-negative")
    available = max(int(parismc_evaluations) - 1 - int(overhead_evaluations), 1)
    n_is = max(
        1,
        (2 * available) // (3 * int(importance_evaluations_per_draw)),
    )
    n_steps = min(
        trd_mcmc_steps(requested_mcmc_steps, ndim),
        max(1, available // 3),
    )
    remaining = max(
        available - int(importance_evaluations_per_draw) * n_is,
        0,
    )
    n_chains = min(max(1, remaining // n_steps), int(max_mcmc_chains))
    total = (
        int(overhead_evaluations)
        + int(importance_evaluations_per_draw) * n_is
        + n_chains * n_steps
    )
    if total >= parismc_evaluations:
        raise RuntimeError("TRD finalizer budget must be smaller than ParisMC")
    return TRDBudget(n_is, n_chains, n_steps, total)


def trd_config(ndim: int) -> ParisMCWorkflowConfig:
    """Return the standard dimension-scaled TRD configuration.

    Parameters
    ----------
    ndim
        Number of target dimensions.

    Returns
    -------
    A complete immutable workflow configuration.
    """
    if ndim < 1:
        raise ValueError("ndim must be positive")
    if ndim <= 3:
        trail_size = 500
        max_iterations = 2_000
    else:
        trail_size = 2_000 if ndim < 12 else int(2_000 * ndim / 12)
        max_iterations = int(10_000 + 20 * ndim + 30 * ndim * math.sqrt(ndim))
    lhs_num = 100 + max(100 * ndim, 10 * ndim**2)
    return ParisMCWorkflowConfig(
        trail_size=trail_size,
        max_iterations=max_iterations,
        lhs_num=lhs_num,
        low_ess_handoff_enabled=ndim >= 20,
        tempered=TemperedInitializationConfig(
            num_particles=128 * ndim,
            seed_selection_strategy="standardized_farthest",
            seed_quality_quantile=0.10,
            local_covariance_neighbours=None,
            local_covariance_shrinkage=0.20,
        ),
        finalizer=RelaxedDefensiveISConfig(
            use_local_laplace_covariances=False,
            adaptive_full_covariance_is=True,
        ),
    )


def default_config(ndim: int) -> ParisMCWorkflowConfig:
    """Return the default tempered relaxed-defIS configuration."""
    return trd_config(ndim)


def _validate_config(ndim: int, config: ParisMCWorkflowConfig) -> None:
    if ndim < 1:
        raise ValueError("ndim must be positive")
    if config.n_seed < 1:
        raise ValueError("n_seed must be positive")
    if config.tempered.num_particles < config.n_seed:
        raise ValueError("tempered num_particles must be at least n_seed")
    if config.tempered.seed_diversity_radius < 0.0:
        raise ValueError("seed_diversity_radius must be non-negative")
    if config.tempered.seed_selection_strategy not in {
        "density_diverse",
        "standardized_farthest",
    }:
        raise ValueError("unknown tempered seed_selection_strategy")
    if not 0.0 <= config.tempered.seed_quality_quantile < 1.0:
        raise ValueError("seed_quality_quantile must be in [0, 1)")
    if (
        config.tempered.local_covariance_neighbours is not None
        and config.tempered.local_covariance_neighbours < 2
    ):
        raise ValueError("local_covariance_neighbours must be at least two")
    if not 0.0 <= config.tempered.local_covariance_shrinkage <= 1.0:
        raise ValueError("local_covariance_shrinkage must be in [0, 1]")
    if config.merge_warmup_steps < 0:
        raise ValueError("merge_warmup_steps must be non-negative")
    if config.merge_interval < 1:
        raise ValueError("merge_interval must be positive")
    if config.merge_strategy not in {"single", "distance", "js", "kl"}:
        raise ValueError("merge_strategy must be single, distance, js, or kl")
    if config.reseed_live_threshold < 1:
        raise ValueError("reseed_live_threshold must be positive")
    if config.reseed_stability_iterations < 1:
        raise ValueError("reseed_stability_iterations must be positive")
    if config.reseed_num_new_seeds < 1:
        raise ValueError("reseed_num_new_seeds must be positive")
    if config.reseed_sigma <= 0.0:
        raise ValueError("reseed_sigma must be positive")
    if config.low_ess_handoff_start < 1:
        raise ValueError("low_ess_handoff_start must be positive")
    if (
        config.low_ess_handoff_end is not None
        and config.low_ess_handoff_end < config.low_ess_handoff_start
    ):
        raise ValueError("low_ess_handoff_end must not precede its start")
    if not 0.0 < config.low_ess_handoff_max_fraction <= 1.0:
        raise ValueError("low_ess_handoff_max_fraction must be in (0, 1]")
    if config.low_ess_handoff_patience < 1:
        raise ValueError("low_ess_handoff_patience must be positive")
    if config.low_ess_handoff_check_interval < 1:
        raise ValueError("low_ess_handoff_check_interval must be positive")
    if not 0.0 < config.evidence_fraction <= 1.0:
        raise ValueError("evidence_fraction must be in (0, 1]")
    beta = config.finalizer.uniform_proposal_weight
    if not 0.0 < beta < 1.0:
        raise ValueError("uniform_proposal_weight must be between zero and one")
    global_weight = config.finalizer.global_proposal_weight
    if not 0.0 <= global_weight < 1.0:
        raise ValueError("global_proposal_weight must be in [0, 1)")
    if config.finalizer.component_weight_exponent < 0.0:
        raise ValueError("component_weight_exponent must be non-negative")
    if config.finalizer.local_covariance_inflation <= 0.0:
        raise ValueError("local_covariance_inflation must be positive")
    if config.finalizer.local_covariance_jitter < 0.0:
        raise ValueError("local_covariance_jitter must be non-negative")
    for field_name in ("importance_sample_fraction", "mcmc_evaluation_fraction"):
        fraction = getattr(config.finalizer, field_name)
        if fraction is not None and not 0.0 < fraction <= 1.0:
            raise ValueError(f"{field_name} must be in (0, 1] or None")
    if config.finalizer.max_mcmc_chains < 1:
        raise ValueError("max_mcmc_chains must be positive")
    if config.finalizer.evaluation_batch_size < 1:
        raise ValueError("evaluation_batch_size must be positive")
    for field_name in ("num_importance_samples", "num_mcmc_chains"):
        value = getattr(config.finalizer, field_name)
        if value is not None and value < 1:
            raise ValueError(f"{field_name} must be positive or None")
    if config.finalizer.num_mcmc_steps < 1:
        raise ValueError("num_mcmc_steps must be positive")


def _unit_cube_logprior(position: Array) -> Array:
    return jnp.where(jnp.all((position >= 0.0) & (position <= 1.0)), 0.0, -jnp.inf)


def _bounded_reseed(
    rng_key: PRNGKey,
    logdensity_fn: LogDensity,
    state: parismc.ParisMCState,
    num_new_seeds: int,
    sigma: float,
) -> tuple[Array, Array, Array, int]:
    """Keep live seeds and add an LHS design inside their joint sigma box."""
    alive_indices = np.flatnonzero(np.asarray(state.alive))
    if alive_indices.size == 0:
        raise RuntimeError("bounded reseeding requires at least one live process")
    live = jnp.asarray(alive_indices)
    survivor_points = state.now_means[live]
    survivor_covariances = state.now_covariances[live]
    survivor_logdensities = state.max_logden[live]
    diagonals = jnp.clip(jnp.diagonal(survivor_covariances, axis1=1, axis2=2), 1e-12)
    radii = sigma * jnp.sqrt(diagonals)
    lower = jnp.clip(jnp.min(survivor_points - radii, axis=0), 0.0, 1.0)
    upper = jnp.clip(jnp.max(survivor_points + radii, axis=0), 0.0, 1.0)
    center = 0.5 * (lower + upper)
    too_narrow = (upper - lower) < 1e-4
    lower = jnp.where(too_narrow, jnp.maximum(0.0, center - 5e-5), lower)
    upper = jnp.where(too_narrow, jnp.minimum(1.0, center + 5e-5), upper)

    jitter_key, permutation_key = jax.random.split(rng_key)
    jitter = jax.random.uniform(jitter_key, (num_new_seeds, state.ndim))
    strata = (jnp.arange(num_new_seeds)[:, None] + jitter) / num_new_seeds
    permutation_keys = jax.random.split(permutation_key, state.ndim)
    permutations = jax.vmap(lambda key: jax.random.permutation(key, num_new_seeds))(
        permutation_keys
    ).T
    unit_lhs = jnp.take_along_axis(strata, permutations, axis=0)
    new_points = lower + unit_lhs * (upper - lower)
    new_logdensities = jax.vmap(logdensity_fn)(new_points)
    new_variance = jnp.maximum(jnp.median(diagonals, axis=0), 1e-8)
    new_covariances = jnp.broadcast_to(
        jnp.diag(new_variance),
        (num_new_seeds, state.ndim, state.ndim),
    )
    seed_points = jnp.concatenate([survivor_points, new_points], axis=0)
    seed_logdensities = jnp.concatenate(
        [survivor_logdensities, new_logdensities], axis=0
    )
    seed_covariances = jnp.concatenate([survivor_covariances, new_covariances], axis=0)
    return seed_points, seed_logdensities, seed_covariances, num_new_seeds


def _density_diverse_seed_indices(
    particles: Array,
    logdensities: Array,
    n_seed: int,
    radius: float,
) -> Array:
    """Select separated high-density particles, then fill by density rank."""
    particle_array = np.asarray(particles)
    logdensity_array = np.asarray(logdensities)
    ranked = np.argsort(
        np.where(np.isfinite(logdensity_array), logdensity_array, -np.inf)
    )[::-1]
    selected: list[int] = []
    selected_set: set[int] = set()
    for index in ranked:
        if len(selected) >= n_seed:
            break
        if not np.isfinite(logdensity_array[index]):
            continue
        if (
            not selected
            or np.min(
                np.linalg.norm(
                    particle_array[np.asarray(selected)] - particle_array[index], axis=1
                )
            )
            >= radius
        ):
            selected.append(int(index))
            selected_set.add(int(index))
    for index in ranked:
        if len(selected) >= n_seed:
            break
        if int(index) not in selected_set and np.isfinite(logdensity_array[index]):
            selected.append(int(index))
    if len(selected) != n_seed:
        raise RuntimeError(f"only {len(selected)} finite tempered seeds were available")
    return jnp.asarray(selected)


def tempered_initialization(
    rng_key: PRNGKey,
    logdensity_fn: LogDensity,
    ndim: int,
    n_seed: int,
    config: TemperedInitializationConfig,
    progress_fn: ProgressCallback | None = None,
) -> TemperedInitializationResult:
    """Run adaptive tempered SMC and summarize particles as ParisMC seeds.

    Parameters
    ----------
    rng_key
        Key used for prior particles and SMC transitions.
    logdensity_fn
        Scalar log density on the unit cube.
    ndim
        Number of target dimensions.
    n_seed
        Number of ParisMC seed processes to return.
    config
        Tempered-SMC numerical configuration.
    progress_fn
        Optional callback receiving ``("tempering", completed, total)``.

    Returns
    -------
    Seed positions, log densities, covariance estimates, and SMC diagnostics.
    """
    from blackjax.mcmc import hmc
    from blackjax.smc import adaptive_tempered, tempered
    from blackjax.smc.resampling import systematic

    key_particles, key_run = jax.random.split(rng_key)
    particles = jax.random.uniform(key_particles, (config.num_particles, ndim))
    parameters = {
        "step_size": jnp.asarray([config.step_size]),
        "inverse_mass_matrix": jnp.eye(ndim)[None, :, :],
        "num_integration_steps": jnp.asarray([config.num_integration_steps]),
    }
    algorithm = adaptive_tempered.as_top_level_api(
        _unit_cube_logprior,
        logdensity_fn,
        hmc.build_kernel(),
        hmc.init,
        parameters,
        systematic,
        target_ess=config.target_ess,
        num_mcmc_steps=config.num_mcmc_steps,
    )
    state = adaptive_tempered.init(particles)
    step = jax.jit(algorithm.step)
    steps = 0
    log_evidence = jnp.asarray(0.0)
    for steps in range(1, config.max_tempering_steps + 1):
        key_run, key_step = jax.random.split(key_run)
        next_state, info = step(key_step, state)
        state = cast(tempered.TemperedSMCState, next_state)
        log_evidence = log_evidence + info.log_likelihood_increment
        if progress_fn is not None:
            progress_fn("tempering", steps, config.max_tempering_steps)
        if float(state.tempering_param) >= 1.0 - 1e-6:
            break
    if progress_fn is not None:
        progress_fn("tempering", steps, steps)

    smc_particles = cast(Array, state.particles)
    logdensities = jax.vmap(logdensity_fn)(smc_particles)
    particle_array = np.asarray(smc_particles)
    logdensity_array = np.asarray(logdensities)
    if config.seed_selection_strategy == "standardized_farthest":
        finite = np.isfinite(logdensity_array)
        quality_cut = np.quantile(
            logdensity_array[finite], config.seed_quality_quantile
        )
        candidate_indices = np.flatnonzero(finite & (logdensity_array >= quality_cut))
        if len(candidate_indices) < n_seed:
            raise RuntimeError("not enough tempered particles above the quality cut")
        candidates = particle_array[candidate_indices]
        scale = np.maximum(np.std(candidates, axis=0), 1e-6)
        standardized = candidates / scale[None, :]
        first = int(np.argmax(logdensity_array[candidate_indices]))
        chosen = [first]
        minimum_distance = np.sum((standardized - standardized[first]) ** 2, axis=1)
        minimum_distance[first] = -np.inf
        for _ in range(1, n_seed):
            next_index = int(np.argmax(minimum_distance))
            chosen.append(next_index)
            distance = np.sum((standardized - standardized[next_index]) ** 2, axis=1)
            minimum_distance = np.minimum(minimum_distance, distance)
            minimum_distance[chosen] = -np.inf
        seed_indices = jnp.asarray(candidate_indices[np.asarray(chosen)])
    else:
        seed_indices = _density_diverse_seed_indices(
            smc_particles,
            logdensities,
            n_seed,
            config.seed_diversity_radius,
        )
        scale = np.maximum(np.std(particle_array, axis=0), 1e-6)
    seed_points = smc_particles[seed_indices]
    seed_logdensities = logdensities[seed_indices]

    centered = smc_particles - jnp.mean(smc_particles, axis=0)
    global_cov = centered.T @ centered / config.num_particles
    global_cov = global_cov + 1e-6 * jnp.eye(ndim)
    global_mean = jnp.sum(state.weights[:, None] * smc_particles, axis=0)
    local_k = config.local_covariance_neighbours
    if local_k is None:
        local_k = min(
            max(2 * ndim + 1, config.num_particles // n_seed * 4), config.num_particles
        )
    local_k = min(local_k, config.num_particles)
    shrinkage = config.local_covariance_shrinkage
    local_covariances = []
    for point in np.asarray(seed_points):
        distance = np.sum(((particle_array - point) / scale[None, :]) ** 2, axis=1)
        neighbours = particle_array[np.argpartition(distance, local_k - 1)[:local_k]]
        covariance = np.cov(neighbours, rowvar=False, ddof=0)
        diagonal = np.diag(np.diag(covariance))
        local_covariances.append(
            (1.0 - shrinkage) * covariance + shrinkage * diagonal + np.eye(ndim) * 1e-6
        )
    seed_covariances = jnp.asarray(np.stack(local_covariances))
    # Each adaptive step evaluates the likelihood for ESS adaptation, SMC
    # reweighting, HMC initialization, and every leapfrog integration step.
    # The final term evaluates the returned particles for ParisMC seeding.
    evaluations = config.num_particles * (
        1 + steps * (3 + config.num_mcmc_steps * config.num_integration_steps)
    )
    return TemperedInitializationResult(
        seed_points,
        seed_logdensities,
        seed_covariances,
        global_mean,
        global_cov,
        steps,
        evaluations,
        log_evidence,
    )


def _extract_mixture(state: parismc.ParisMCState) -> tuple[Array, Array, Array]:
    # This workflow runs outside JIT, so compact the preallocated ParisMC
    # storage before Hessians and mixture operations. Evaluating every dead
    # slot can otherwise dominate both runtime and the accounting budget.
    alive_indices = jnp.asarray(np.flatnonzero(np.asarray(state.alive)))
    means = state.now_means[alive_indices]
    symmetrized_covariances = (
        0.5
        * (
            state.now_covariances[alive_indices]
            + jnp.swapaxes(state.now_covariances[alive_indices], -1, -2)
        )
        + state.eye_ndim[None, :, :] * 1e-6
    )
    component_weights = state.element_num[alive_indices]
    component_weights = component_weights / jnp.sum(component_weights)
    return means, symmetrized_covariances, component_weights


def _laplace_covariance(
    logdensity_fn: LogDensity, position: Array, fallback: Array
) -> Array:
    """Return a regularized local covariance, or an empirical fallback."""
    precision = -jax.hessian(logdensity_fn)(position)
    precision = 0.5 * (precision + precision.T)
    eigenvalues, eigenvectors = jnp.linalg.eigh(precision)
    valid = jnp.all(jnp.isfinite(eigenvalues)) & jnp.all(eigenvalues > 1e-8)
    safe_eigenvalues = jnp.clip(eigenvalues, 1e-6, 1e6)
    covariance = (eigenvectors / safe_eigenvalues[None, :]) @ eigenvectors.T
    return jnp.where(valid, covariance, fallback)


def _gaussian_mixture_logpdf(
    points: Array, means: Array, covariances: Array, weights: Array
) -> Array:
    ndim = points.shape[-1]
    signs, logdets = jnp.linalg.slogdet(covariances)
    precisions = jnp.linalg.inv(covariances)
    differences = points[:, None, :] - means[None, :, :]
    quadratic = jnp.einsum("nkd,kde,nke->nk", differences, precisions, differences)
    component_logpdf = -0.5 * (
        ndim * jnp.log(2.0 * jnp.pi) + logdets[None, :] + quadratic
    )
    component_logpdf = jnp.where(signs[None, :] > 0, component_logpdf, -jnp.inf)
    return jax.scipy.special.logsumexp(
        jnp.log(jnp.maximum(weights, 1e-300))[None, :] + component_logpdf, axis=1
    )


def _mixture_logpdf(
    points: Array, means: Array, covariances: Array, weights: Array, beta: float
) -> Array:
    gaussian_logpdf = _gaussian_mixture_logpdf(points, means, covariances, weights)
    in_cube = jnp.all((points >= 0.0) & (points <= 1.0), axis=1)
    uniform_logpdf = jnp.where(in_cube, 0.0, -jnp.inf)
    return jnp.logaddexp(
        jnp.log1p(-beta) + gaussian_logpdf,
        jnp.log(beta) + uniform_logpdf,
    )


def _batched_mixture_logpdf(
    points: Array,
    means: Array,
    covariances: Array,
    weights: Array,
    beta: float,
    batch_size: int,
) -> Array:
    """Evaluate a defensive mixture without materializing all point-component pairs."""
    chunks = [
        _mixture_logpdf(
            points[start : start + batch_size], means, covariances, weights, beta
        )
        for start in range(0, int(points.shape[0]), batch_size)
    ]
    return jnp.concatenate(chunks)


def relaxed_defensive_is(
    rng_key: PRNGKey,
    logdensity_fn: LogDensity,
    state: parismc.ParisMCState,
    config: RelaxedDefensiveISConfig,
    tempered_mean: Array,
    tempered_covariance: Array,
    parismc_evaluations_override: int | None = None,
) -> RelaxedDefensiveISResult:
    """Estimate evidence and relax posterior draws from a ParisMC state.

    Parameters
    ----------
    rng_key
        Key used for proposal, resampling, and MCMC draws.
    logdensity_fn
        Scalar log density on the unit cube.
    state
        Final raw ParisMC state.
    config
        Defensive importance-sampling and MCMC configuration.
    tempered_mean
        Global posterior location estimated during tempered initialization.
    tempered_covariance
        Empirical global covariance estimated during tempered initialization.

    Returns
    -------
    Equal-weight posterior samples and defensive-IS evidence diagnostics.
    """
    means, covariances, component_weights = _extract_mixture(state)
    parismc_evaluations = (
        int(state.total_evals)
        if parismc_evaluations_override is None
        else int(parismc_evaluations_override)
    )
    alive_count = int(jnp.sum(state.alive))
    use_local_laplace = bool(
        config.use_local_laplace_covariances and parismc_evaluations > alive_count + 3
    )
    component_weights = jnp.power(component_weights, config.component_weight_exponent)
    component_weights = component_weights / jnp.sum(component_weights)
    if use_local_laplace:
        local_covariances = jax.vmap(
            lambda mean, covariance: _laplace_covariance(
                logdensity_fn, mean, covariance
            )
        )(means, covariances)
        covariances = (
            config.local_covariance_inflation * local_covariances
            + config.local_covariance_jitter * state.eye_ndim[None, :, :]
        )
    # Retain a broad full-covariance component from tempered SMC. ParisMC local
    # processes can become narrow before finalization, especially in high
    # dimensions; this component preserves the globally identified geometry.
    global_covariance = (
        _laplace_covariance(logdensity_fn, tempered_mean, tempered_covariance)
        if use_local_laplace
        else tempered_covariance
    )
    means = jnp.concatenate([tempered_mean[None, :], means], axis=0)
    covariances = jnp.concatenate(
        [
            (config.covariance_inflation * global_covariance)[None, :, :],
            covariances,
        ],
        axis=0,
    )
    global_weight = config.global_proposal_weight
    component_weights = jnp.concatenate(
        [
            jnp.asarray([global_weight]),
            (1.0 - global_weight) * component_weights,
        ],
        axis=0,
    )
    laplace_evaluations = 1 if use_local_laplace else 0
    if use_local_laplace:
        # Mixture extraction compacts storage, so only live processes incur a
        # local Hessian evaluation.
        laplace_evaluations += alive_count
    automatic_budget = (
        config.num_importance_samples is None and config.num_mcmc_chains is None
    )
    fractional_budget = (
        config.importance_sample_fraction is not None
        or config.mcmc_evaluation_fraction is not None
    )
    resolved_budget = (
        trd_budget(
            parismc_evaluations,
            means.shape[1],
            requested_mcmc_steps=config.num_mcmc_steps,
            overhead_evaluations=laplace_evaluations,
        )
        if automatic_budget
        and not fractional_budget
        and not config.adaptive_full_covariance_is
        else None
    )
    n_is = config.num_importance_samples
    if n_is is None:
        if config.adaptive_full_covariance_is:
            n_is = max(1, (parismc_evaluations - 1 - laplace_evaluations) // 10)
        elif config.importance_sample_fraction is not None:
            n_is = max(
                1,
                math.ceil(config.importance_sample_fraction * parismc_evaluations),
            )
        else:
            n_is = (
                resolved_budget.num_importance_samples
                if resolved_budget is not None
                else max(1, math.ceil(0.50 * parismc_evaluations))
            )
    beta = config.uniform_proposal_weight
    (
        key_kind,
        key_component,
        key_gaussian,
        key_uniform,
        key_resample,
        key_mcmc,
    ) = jax.random.split(rng_key, 6)
    use_uniform = jax.random.bernoulli(key_kind, beta, (n_is,))
    if config.stratified_component_sampling:
        component_offset = jax.random.uniform(key_component) / n_is
        component_quantiles = component_offset + jnp.arange(n_is) / n_is
        component_ids = jnp.searchsorted(
            jnp.cumsum(component_weights), component_quantiles, side="right"
        )
        component_ids = jnp.minimum(component_ids, len(component_weights) - 1)
    else:
        component_ids = jax.random.categorical(
            key_component,
            jnp.log(jnp.maximum(component_weights, 1e-300)),
            shape=(n_is,),
        )
    normals = jax.random.normal(key_gaussian, (n_is, means.shape[1]))
    cholesky = jnp.linalg.cholesky(covariances)
    gaussian_points = jnp.concatenate(
        [
            means[component_ids[start : start + config.evaluation_batch_size]]
            + jnp.einsum(
                "nij,nj->ni",
                cholesky[component_ids[start : start + config.evaluation_batch_size]],
                normals[start : start + config.evaluation_batch_size],
            )
            for start in range(0, n_is, config.evaluation_batch_size)
        ]
    )
    uniform_points = jax.random.uniform(key_uniform, gaussian_points.shape)
    proposal_points = jnp.where(use_uniform[:, None], uniform_points, gaussian_points)
    log_proposal = _batched_mixture_logpdf(
        proposal_points,
        means,
        covariances,
        component_weights,
        beta,
        config.evaluation_batch_size,
    )
    in_cube = jnp.all((proposal_points >= 0.0) & (proposal_points <= 1.0), axis=1)
    log_target = jnp.concatenate(
        [
            jax.vmap(logdensity_fn)(
                proposal_points[start : start + config.evaluation_batch_size]
            )
            for start in range(0, n_is, config.evaluation_batch_size)
        ]
    )
    log_target = jnp.where(in_cube, log_target, -jnp.inf)
    log_weights = log_target - log_proposal
    log_evidence = jax.scipy.special.logsumexp(log_weights) - jnp.log(n_is)
    normalized_weights = jax.nn.softmax(log_weights)
    importance_ess = 1.0 / jnp.sum(normalized_weights**2)

    n_chains = config.num_mcmc_chains
    if n_chains is None:
        if config.adaptive_full_covariance_is:
            adaptive_steps = trd_mcmc_steps(config.num_mcmc_steps, means.shape[1])
            remaining = max(parismc_evaluations - 1 - laplace_evaluations - 5 * n_is, 0)
            n_chains = min(config.max_mcmc_chains, max(1, remaining // adaptive_steps))
        elif config.mcmc_evaluation_fraction is not None:
            fractional_steps = trd_mcmc_steps(config.num_mcmc_steps, means.shape[1])
            n_chains = min(
                config.max_mcmc_chains,
                max(
                    1,
                    math.floor(
                        config.mcmc_evaluation_fraction
                        * parismc_evaluations
                        / fractional_steps
                    ),
                ),
            )
        else:
            n_chains = (
                resolved_budget.num_mcmc_chains
                if resolved_budget is not None
                else max(1, math.ceil(0.05 * parismc_evaluations))
            )
    if config.systematic_resampling:
        resample_offset = jax.random.uniform(key_resample) / n_chains
        resample_quantiles = resample_offset + jnp.arange(n_chains) / n_chains
        indices = jnp.searchsorted(
            jnp.cumsum(normalized_weights), resample_quantiles, side="right"
        )
        indices = jnp.minimum(indices, n_is - 1)
    else:
        indices = jax.random.choice(
            key_resample,
            n_is,
            shape=(n_chains,),
            p=normalized_weights,
            replace=True,
        )
    positions = proposal_points[indices]
    current_logdensity = log_target[indices]
    ndim = positions.shape[1]
    n_steps = (
        resolved_budget.num_mcmc_steps
        if resolved_budget is not None
        else (
            trd_mcmc_steps(config.num_mcmc_steps, ndim)
            if fractional_budget or config.adaptive_full_covariance_is
            else config.num_mcmc_steps
        )
    )
    scale = config.random_walk_scale or min(2.38 / jnp.sqrt(ndim), 1.0)
    if config.use_component_local_mcmc:
        chain_covariances = covariances[component_ids[indices]]
        proposal_cholesky = jnp.linalg.cholesky(chain_covariances) * scale
    else:
        weighted_mean = jnp.sum(normalized_weights[:, None] * proposal_points, axis=0)
        differences = proposal_points - weighted_mean
        proposal_covariance = jnp.einsum(
            "n,ni,nj->ij", normalized_weights, differences, differences
        ) + 1e-6 * jnp.eye(ndim)
        global_cholesky = jnp.linalg.cholesky(proposal_covariance) * scale
        proposal_cholesky = jnp.broadcast_to(global_cholesky, (n_chains, ndim, ndim))

    def mcmc_step(carry, step_key):
        current, current_ld, accepted = carry
        key_noise, key_accept = jax.random.split(step_key)
        noise = jax.random.normal(key_noise, current.shape)
        proposed = current + jnp.einsum("nij,nj->ni", proposal_cholesky, noise)
        proposed_in_cube = jnp.all((proposed >= 0.0) & (proposed <= 1.0), axis=1)
        proposed_ld = jnp.where(
            proposed_in_cube, jax.vmap(logdensity_fn)(proposed), -jnp.inf
        )
        accept = jnp.log(jax.random.uniform(key_accept, (n_chains,))) < (
            proposed_ld - current_ld
        )
        return (
            jnp.where(accept[:, None], proposed, current),
            jnp.where(accept, proposed_ld, current_ld),
            accepted + jnp.sum(accept),
        ), None

    step_keys = jax.random.split(key_mcmc, n_steps)
    (samples, _, accepted), _ = jax.lax.scan(
        mcmc_step, (positions, current_logdensity, jnp.asarray(0)), step_keys
    )
    acceptance_rate = accepted / (n_chains * n_steps)

    def draw_defensive(draw_key, count, draw_means, draw_covariances, draw_weights):
        key_kind, key_component, key_normal, key_uniform = jax.random.split(draw_key, 4)
        draw_uniform = jax.random.bernoulli(key_kind, beta, (count,))
        draw_components = jax.random.categorical(
            key_component,
            jnp.log(jnp.maximum(draw_weights, 1e-300)),
            shape=(count,),
        )
        draw_normals = jax.random.normal(key_normal, (count, ndim))
        draw_cholesky = jnp.linalg.cholesky(draw_covariances)
        gaussian_chunks = [
            draw_means[draw_components[start : start + config.evaluation_batch_size]]
            + jnp.einsum(
                "nij,nj->ni",
                draw_cholesky[
                    draw_components[start : start + config.evaluation_batch_size]
                ],
                draw_normals[start : start + config.evaluation_batch_size],
            )
            for start in range(0, count, config.evaluation_batch_size)
        ]
        gaussian = jnp.concatenate(gaussian_chunks)
        uniform = jax.random.uniform(key_uniform, gaussian.shape)
        return jnp.where(draw_uniform[:, None], uniform, gaussian)

    def evaluate_defensive(points, eval_means, eval_covariances, eval_weights):
        log_q = _batched_mixture_logpdf(
            points,
            eval_means,
            eval_covariances,
            eval_weights,
            beta,
            config.evaluation_batch_size,
        )
        point_in_cube = jnp.all((points >= 0.0) & (points <= 1.0), axis=1)
        log_pi = jnp.concatenate(
            [
                jax.vmap(logdensity_fn)(
                    points[start : start + config.evaluation_batch_size]
                )
                for start in range(
                    0, int(points.shape[0]), config.evaluation_batch_size
                )
            ]
        )
        log_pi = jnp.where(point_in_cube, log_pi, -jnp.inf)
        return log_pi - log_q, point_in_cube

    # Combine independently evaluated posterior groups in direct proportion to
    # measured ESS.
    mcmc_weights = jnp.full((n_chains,), 1.0 / n_chains)
    mcmc_ess = jnp.asarray(n_chains, dtype=importance_ess.dtype)
    if config.adaptive_full_covariance_is:
        pilot_fraction = importance_ess / (importance_ess + mcmc_ess)
        fit_samples = jnp.concatenate([proposal_points, samples], axis=0)
        fit_weights = jnp.concatenate(
            [pilot_fraction * normalized_weights, (1.0 - pilot_fraction) * mcmc_weights]
        )
        adaptive_mean = jnp.sum(fit_weights[:, None] * fit_samples, axis=0)
        adaptive_difference = fit_samples - adaptive_mean
        adaptive_covariance = jnp.einsum(
            "n,ni,nj->ij", fit_weights, adaptive_difference, adaptive_difference
        )
        adaptive_covariance = 0.5 * (
            adaptive_covariance + adaptive_covariance.T
        ) + 1e-6 * jnp.eye(ndim)
        adaptive_means = jnp.concatenate([adaptive_mean[None, :], means], axis=0)
        adaptive_covariances = jnp.concatenate(
            [adaptive_covariance[None, :, :], covariances], axis=0
        )
        adaptive_weights = jnp.concatenate(
            [jnp.asarray([0.5]), 0.5 * component_weights]
        )
        adaptive_count = 2 * n_is
        adaptive_points = draw_defensive(
            jax.random.fold_in(rng_key, 91),
            adaptive_count,
            adaptive_means,
            adaptive_covariances,
            adaptive_weights,
        )
        adaptive_log_weights, adaptive_in_cube = evaluate_defensive(
            adaptive_points,
            adaptive_means,
            adaptive_covariances,
            adaptive_weights,
        )
        log_evidence = jax.scipy.special.logsumexp(adaptive_log_weights) - jnp.log(
            adaptive_count
        )
        posterior_count = 2 * n_is
        posterior_points = draw_defensive(
            jax.random.fold_in(rng_key, 92),
            posterior_count,
            means,
            covariances,
            component_weights,
        )
        posterior_log_weights, posterior_in_cube = evaluate_defensive(
            posterior_points, means, covariances, component_weights
        )
        group_points = []
        group_weights = []
        group_ess = []
        for group_samples, group_log_weights, group_valid in (
            (posterior_points, posterior_log_weights, posterior_in_cube),
            (adaptive_points, adaptive_log_weights, adaptive_in_cube),
        ):
            valid_indices = jnp.asarray(
                np.flatnonzero(
                    np.asarray(group_valid & jnp.isfinite(group_log_weights))
                )
            )
            normalized = jax.nn.softmax(group_log_weights)[valid_indices]
            normalized = normalized / jnp.sum(normalized)
            group_points.append(group_samples[valid_indices])
            group_weights.append(normalized)
            group_ess.append(1.0 / jnp.sum(normalized * normalized))
        group_points.insert(1, samples)
        group_weights.insert(1, mcmc_weights)
        group_ess.insert(1, mcmc_ess)
        reliability = jnp.asarray(group_ess)
        reliability = reliability / jnp.sum(reliability)
        samples = jnp.concatenate(group_points, axis=0)
        weights = jnp.concatenate(
            [weight * reliability[index] for index, weight in enumerate(group_weights)]
        )
        importance_ess = group_ess[2]
        evaluations = laplace_evaluations + 5 * n_is + n_chains * n_steps
    else:
        is_group_weight = importance_ess / (importance_ess + mcmc_ess)
        valid_is_indices = jnp.asarray(
            np.flatnonzero(np.asarray(in_cube & jnp.isfinite(log_weights)))
        )
        valid_is_samples = proposal_points[valid_is_indices]
        valid_is_weights = normalized_weights[valid_is_indices]
        valid_is_weights = valid_is_weights / jnp.sum(valid_is_weights)
        samples = jnp.concatenate([valid_is_samples, samples], axis=0)
        weights = jnp.concatenate(
            [
                is_group_weight * valid_is_weights,
                (1.0 - is_group_weight) * mcmc_weights,
            ]
        )
        evaluations = laplace_evaluations + n_is + n_chains * n_steps
    weights = weights / jnp.sum(weights)
    if automatic_budget and evaluations >= parismc_evaluations:
        raise RuntimeError("TRD finalizer must be cheaper than its ParisMC phase")
    return RelaxedDefensiveISResult(
        samples,
        weights,
        log_evidence,
        importance_ess,
        acceptance_rate,
        evaluations,
    )


def build_workflow(
    logdensity_fn: LogDensity,
    ndim: int,
    config: ParisMCWorkflowConfig,
) -> AdaptationAlgorithm:
    """Build a configured tempered relaxed-defIS ParisMC workflow.

    Parameters
    ----------
    logdensity_fn
        Scalar log density on the unit cube.
    ndim
        Number of target dimensions.
    config
        Complete workflow configuration.

    Returns
    -------
    An adaptation algorithm whose ``run`` method accepts ``rng_key``,
    ``position``, ``progress_fn``, ``diagnostics``, and ``progress_interval``.
    When diagnostics are enabled, ``progress_fn`` receives every update. With
    diagnostics disabled, a positive ``progress_interval`` enables sparse
    progress updates without collecting diagnostic fields.
    """
    _validate_config(ndim, config)

    def run(
        rng_key: PRNGKey,
        position: Array,
        progress_fn: ProgressCallback | None = None,
        diagnostics: bool = True,
        progress_interval: int | None = None,
    ) -> ParisMCWorkflowResult:
        if position.shape != (ndim,):
            raise ValueError(f"position must have shape ({ndim},)")
        if progress_interval is not None and progress_interval < 1:
            raise ValueError("progress_interval must be positive or None")
        key_tempered, key_parismc, key_loop, key_finalizer = jax.random.split(
            rng_key, 4
        )
        active_progress_fn = (
            progress_fn if diagnostics or progress_interval is not None else None
        )
        tempered_result = tempered_initialization(
            key_tempered,
            logdensity_fn,
            ndim,
            config.n_seed,
            config.tempered,
            active_progress_fn,
        )

        def make_raw(seed_points, seed_logdensities, seed_covariances):
            return parismc.as_top_level_api(
                logdensity_fn,
                n_seed=int(seed_points.shape[0]),
                max_iterations=config.max_iterations,
                gamma=config.gamma,
                alpha=config.alpha,
                trail_size=config.trail_size,
                lhs_num=config.lhs_num,
                merge_dist=config.merge_dist,
                use_kl_merge=config.merge_strategy == "kl",
                use_js_merge=config.merge_strategy == "js",
                external_seed_points=seed_points,
                external_seed_logdensities=seed_logdensities,
                external_seed_covariances=seed_covariances,
                merge_warmup_steps=config.merge_warmup_steps,
                merge_interval=config.merge_interval,
                evidence_fraction=config.evidence_fraction,
                merge_strategy=(
                    "single" if config.merge_strategy == "single" else "distance"
                ),
            )

        raw = make_raw(
            tempered_result.seed_points,
            tempered_result.seed_logdensities,
            tempered_result.seed_covariances,
        )
        state = cast(parismc.ParisMCState, raw.init(position, key_parismc))
        step = jax.jit(raw.step)
        stable_count = 0
        logz_trace = []
        alive_trace = []
        iterations = 0
        low_alive_count = 0
        reseed_count = 0
        reseed_iteration = -1
        low_ess_count = 0
        low_ess_handoff_iteration = -1
        prior_parismc_evaluations = 0
        last_progress_iteration = 0
        for iterations in range(1, config.max_iterations + 1):
            key_loop, key_step = jax.random.split(key_loop)
            next_state, info = step(key_step, state)
            state = cast(parismc.ParisMCState, next_state)
            if diagnostics:
                logz_trace.append(info.logZ)
                alive_trace.append(info.alive_count)
                alive_count = int(info.alive_count)
                low_alive_count = (
                    low_alive_count + 1
                    if alive_count < config.reseed_live_threshold
                    else 0
                )
            if (
                diagnostics
                and config.reseed_enabled
                and reseed_count == 0
                and low_alive_count >= config.reseed_stability_iterations
            ):
                key_loop, key_reseed, key_reinit = jax.random.split(key_loop, 3)
                seed_points, seed_lds, seed_covs, reseed_evaluations = _bounded_reseed(
                    key_reseed,
                    logdensity_fn,
                    state,
                    config.reseed_num_new_seeds,
                    config.reseed_sigma,
                )
                prior_parismc_evaluations += int(state.total_evals) + reseed_evaluations
                raw = make_raw(seed_points, seed_lds, seed_covs)
                state = cast(parismc.ParisMCState, raw.init(position, key_reinit))
                step = jax.jit(raw.step)
                reseed_count = 1
                reseed_iteration = iterations
                low_alive_count = 0
                stable_count = 0
                continue
            report_progress = diagnostics or (
                progress_interval is not None
                and (
                    iterations == 1
                    or iterations % progress_interval == 0
                    or iterations == config.max_iterations
                )
            )
            if active_progress_fn is not None and report_progress:
                active_progress_fn("ParisMC", iterations, config.max_iterations)
                last_progress_iteration = iterations
            in_low_ess_window = iterations >= config.low_ess_handoff_start and (
                config.low_ess_handoff_end is None
                or iterations <= config.low_ess_handoff_end
            )
            if (
                diagnostics
                and config.low_ess_handoff_enabled
                and in_low_ess_window
                and iterations % config.low_ess_handoff_check_interval == 0
            ):
                _, raw_weights = parismc.weighted_samples(state)
                valid_count = int(jnp.sum(raw_weights > 0.0))
                raw_ess = float(
                    1.0 / jnp.maximum(jnp.sum(raw_weights * raw_weights), 1e-300)
                )
                ess_fraction = raw_ess / max(valid_count, 1)
                low_ess_count = (
                    low_ess_count + 1
                    if ess_fraction <= config.low_ess_handoff_max_fraction
                    else 0
                )
                if low_ess_count >= config.low_ess_handoff_patience:
                    low_ess_handoff_iteration = iterations
                    break
            if diagnostics and iterations >= config.convergence_warmup:
                stable_count = (
                    stable_count + 1
                    if float(info.dlogZ) <= config.convergence_threshold
                    else 0
                )
                if stable_count >= config.convergence_patience:
                    break
        if active_progress_fn is not None and last_progress_iteration != iterations:
            active_progress_fn("ParisMC", iterations, iterations)

        if active_progress_fn is not None:
            active_progress_fn("TRD finalizer", 0, 1)
        parismc_evals = prior_parismc_evaluations + int(state.total_evals)
        exploration_evals = tempered_result.target_evaluations + parismc_evals
        finalizer_result = relaxed_defensive_is(
            key_finalizer,
            logdensity_fn,
            state,
            config.finalizer,
            tempered_result.global_mean,
            tempered_result.global_covariance,
            parismc_evaluations_override=exploration_evals,
        )
        if active_progress_fn is not None:
            active_progress_fn("TRD finalizer", 1, 1)
        info = ParisMCWorkflowInfo(
            finalizer_result.log_evidence,
            tempered_result.log_evidence,
            finalizer_result.importance_ess,
            finalizer_result.mcmc_acceptance_rate,
            jnp.asarray(iterations),
            jnp.asarray(tempered_result.num_steps),
            jnp.asarray(
                tempered_result.target_evaluations
                + parismc_evals
                + finalizer_result.target_evaluations
            ),
            jnp.asarray(logz_trace),
            jnp.asarray(alive_trace),
            jnp.asarray(tempered_result.target_evaluations),
            jnp.asarray(parismc_evals),
            jnp.asarray(finalizer_result.target_evaluations),
            jnp.asarray(reseed_count),
            jnp.asarray(reseed_iteration),
            jnp.asarray(low_ess_handoff_iteration >= 0),
            jnp.asarray(low_ess_handoff_iteration),
        )
        return ParisMCWorkflowResult(
            finalizer_result.samples,
            finalizer_result.weights,
            state,
            info,
        )

    return AdaptationAlgorithm(run)


def as_top_level_api(
    logdensity_fn: LogDensity,
    ndim: int,
    *,
    config: ParisMCWorkflowConfig | None = None,
) -> AdaptationAlgorithm:
    """Configure tempered relaxed-defIS ParisMC for a unit-cube target.

    The returned object provides a finite ``run(rng_key, position)`` operation
    covering initialization, adaptation, evidence estimation, and posterior
    finalization.

    Parameters
    ----------
    logdensity_fn
        Scalar log density on the unit cube.
    ndim
        Number of target dimensions.
    config
        Optional complete configuration. Dimension-scaled defaults are used
        when omitted.

    Returns
    -------
    An adaptation algorithm whose ``run`` method accepts ``rng_key``,
    ``position``, ``progress_fn``, ``diagnostics``, and ``progress_interval``.
    Setting ``diagnostics=False`` disables trace collection, convergence
    checks, low-ESS handoff, and reseeding during the ParisMC stage. ParisMC
    then runs to ``config.max_iterations`` without per-iteration device-to-host
    diagnostic transfers. Supply a positive ``progress_interval`` with
    ``progress_fn`` for sparse, iteration-only heartbeat updates without
    restoring diagnostic transfers.
    """
    return build_workflow(logdensity_fn, ndim, config or default_config(ndim))
