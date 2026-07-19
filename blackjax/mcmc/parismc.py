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
"""ParisMC: Parallel Adaptive Reweighting Importance Sampling.

Implements the PARIS (Parallel Adaptive Reweighting Importance Sampling) algorithm
for high-dimensional multi-modal Bayesian inference :cite:p:`liu2026paris`.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from blackjax.base import SamplingAlgorithm
from blackjax.types import Array, ArrayTree, PRNGKey

__all__ = [
    "ParisMCState",
    "ParisMCInfo",
    "ParisMCModeConfig",
    "available_modes",
    "mode_config",
    "original_corrected_config",
    "weighted_samples",
    "init",
    "build_kernel",
    "as_top_level_api",
]


@dataclass(frozen=True, slots=True)
class ParisMCModeConfig:
    """User-facing workflow preset layered on top of the ParisMC kernel."""

    name: str
    relaxed_defis: bool
    tempered_init: bool
    adaptive_full_covariance_is: bool
    persistent_low_ess_handoff: bool
    bounded_reseed: bool
    tempered_particles: int = 512
    tempered_mcmc_steps: int = 2
    tempered_integration_steps: int = 8
    low_ess_start_iter: int = 300
    low_ess_end_iter: int = 500
    low_ess_max_pct: float = 1.0
    low_ess_min_points: int = 5


_PARISMC_MODES = ("raw", "relaxed-defis", "tempered-relaxed-defis")


def available_modes() -> tuple[str, ...]:
    """Return the supported end-user ParisMC workflow modes."""

    return _PARISMC_MODES


def mode_config(mode: str) -> ParisMCModeConfig:
    """Resolve a named ParisMC workflow mode.

    ``raw`` runs only the adaptive ParisMC kernel. ``relaxed-defis`` adds the
    defensive-IS/MCMC finalizer. ``tempered-relaxed-defis`` additionally uses
    tempered initialization, adaptive full-covariance IS, and an early handoff
    when raw importance ESS remains persistently degenerate.
    """

    normalized = str(mode).strip().lower().replace("_", "-")
    if normalized == "raw":
        return ParisMCModeConfig("raw", False, False, False, False, False)
    if normalized == "relaxed-defis":
        return ParisMCModeConfig("relaxed-defis", True, False, False, False, False)
    if normalized == "tempered-relaxed-defis":
        return ParisMCModeConfig("tempered-relaxed-defis", True, True, True, True, True)
    choices = ", ".join(_PARISMC_MODES)
    raise ValueError(f"Unknown ParisMC mode {mode!r}. Choose one of: {choices}")


def original_corrected_config(
    ndim: int, *, n_seed: int = 5, init_cov_scale: float = 0.1
) -> dict[str, object]:
    """Return the original README configuration with correctness fixes.

    The returned mapping selects the original top-density initialization,
    weight-based ``single`` merging, and latter-50% evidence window. BlackJAX's
    valid boundary rejection is retained instead of reproducing the upstream
    acceptance of out-of-bounds proposals.
    """
    if ndim < 1:
        raise ValueError("ndim must be positive")
    return {
        "n_seed": n_seed,
        "max_iterations": 500,
        "gamma": 100,
        "alpha": 1_000,
        "trail_size": 1_000,
        "lhs_num": 1_000,
        "init_cov_scale": init_cov_scale,
        "seed_selection": "top_density",
        "merge_strategy": "single",
        "evidence_fraction": 0.5,
        "boundary_limiting": True,
        "use_beta": True,
        "integral_num": 100_000,
    }


def original_recommended_config(
    ndim: int,
    *,
    expected_num_modes: int = 1,
    mode_fraction: float | None = None,
    init_cov_scale: float | None = None,
) -> dict[str, object]:
    """Return problem-scaled controls recommended by the original project.

    The original user guide recommends ten seeds per expected mode, an LHS
    budget of at least ``50 / mode_fraction`` when a fractional mode volume is
    known, and diagonal covariance in the ``0.05**2`` to ``0.1**2`` range when
    neither inverse-Fisher nor mode-scale information is available. Dimension
    tiers select the guide's documented ``1e3`` to ``1e5`` LHS range.

    ``init_cov_scale`` is a covariance, not a standard deviation.
    """
    if ndim < 1:
        raise ValueError("ndim must be positive")
    if expected_num_modes < 1:
        raise ValueError("expected_num_modes must be positive")
    if mode_fraction is not None and not 0.0 < mode_fraction <= 1.0:
        raise ValueError("mode_fraction must be in (0, 1]")
    if init_cov_scale is not None and init_cov_scale <= 0.0:
        raise ValueError("init_cov_scale must be positive")

    if ndim <= 3:
        n_seed = max(20, 10 * expected_num_modes)
        lhs_num = 20_000
        max_iterations = 2_000
    elif ndim <= 10:
        n_seed = max(50, 10 * expected_num_modes)
        lhs_num = 100_000
        max_iterations = 10_000 + 20 * ndim + int(30 * ndim * math.sqrt(ndim))
    else:
        n_seed = max(20, 10 * expected_num_modes)
        lhs_num = 100_000
        max_iterations = 10_000 + 20 * ndim + int(30 * ndim * math.sqrt(ndim))
    lhs_num = max(lhs_num, 1_000 * n_seed)
    if mode_fraction is not None:
        lhs_num = max(lhs_num, math.ceil(50.0 / mode_fraction))

    config = original_corrected_config(
        ndim,
        n_seed=n_seed,
        init_cov_scale=(
            (0.025 if ndim >= 12 else 0.075**2)
            if init_cov_scale is None
            else init_cov_scale
        ),
    )
    config.update(max_iterations=max_iterations, lhs_num=lhs_num)
    return config


# Floor for log-determinant of adaptive proposal covariances. -100 is a
# conservative floor that prevents degenerate covariances while allowing genuine
# adaptation to narrow targets. The original parismc uses -500.
MIN_LOG_DET_COV = -100.0
_ZERO_EXP_THRESHOLD = 1e-7  # threshold for self-proposal zero-exponent clamping


class ParisMCState(NamedTuple):
    idx: Array  # (max_samples,) — pre-allocated for masking
    eye_ndim: Array  # (ndim, ndim) — identity for jitter
    points: Array
    log_densities: Array
    means: Array
    wdeno: Array
    log_wdeno: Array
    inv_covariances: Array
    gaussian_normterms: Array
    call_num: Array
    proposalcoeff: Array
    now_covariances: Array
    now_normterms: Array
    now_means: Array
    max_logden: Array
    element_num: Array
    alive: Array
    n_proc: int
    max_samples: int
    ndim: int
    max_cov: int
    loglike_normalization: float
    current_iter: int
    total_evals: int
    initialization_evals: int
    last_logZ: float
    last_logZ_iter: int
    last_dlogZ: float
    last_logZ_all: float  # last finite all-samples evidence estimate
    last_max_ld: float
    max_ld_stable_count: int
    merge_dist: float
    gamma: int
    cov_update_count: int
    alpha: int
    batch_point_num: int
    boundary_limiting: bool
    use_beta: bool
    integral_num: int
    trail_size: int
    cov_jitter: float
    lhs_num: int  # number of LHS candidates to generate
    tail_length: int  # size of logZ circular buffer
    logZ_history: Array  # (tail_length,) circular buffer of recent logZ estimates
    logZ_history_idx: int  # current position in circular buffer
    merge_warmup_steps: int
    """Number of initial iterations where merging is disabled or cluster-constrained."""
    merge_interval: int
    """Only run merge detection every *merge_interval* iterations (1 = every iter)."""
    seed_cluster_ids: Array
    """Per-process cluster IDs from initialization, shape ``(n_proc,)``.
    When ``merge_warmup_steps > 0`` and ``seed_cluster_ids`` is not all -1,
    merging within the same cluster is still allowed during warmup, but
    cross-cluster merging is blocked."""
    external_cov_used: Array
    """Boolean array indicating which processes use externally-provided
    initial covariances, shape ``(n_proc,)``."""


class ParisMCInfo(NamedTuple):
    logZ: float
    dlogZ: float
    n_proc: int
    total_evals: int
    max_logden: float
    merged: bool
    logZ_all: float  # evidence using full-sample window [0, nj-batch_point_num]
    # Diagnostic estimator components
    logZ_sum: float
    Nsum: float
    proposal_window: float
    alive_count: int
    loglike_norm: float


def weighted_samples(
    state: ParisMCState, *, include_dead: bool = False
) -> tuple[Array, Array]:
    """Return the fixed-shape weighted sample history from a ParisMC state.

    Slots that have not yet been populated, belong to the current incomplete
    batch, or contain a non-finite density receive zero weight. Keeping the
    process and history axes flattened but shape-static makes this helper
    compatible with JAX transformations; callers may remove zero-weight rows
    for plotting after transferring the arrays to the host.

    Parameters
    ----------
    state
        Current ParisMC state.
    include_dead
        Include histories from processes that have been absorbed by merging.
        The default matches original ParisMC result extraction and returns
        samples from active processes only.

    Returns
    -------
    Flattened points with shape ``(n_seed * max_samples, ndim)`` and normalized
    importance weights with shape ``(n_seed * max_samples,)``.
    """
    history_index = jnp.arange(state.points.shape[1])[None, :]
    completed_count = jnp.maximum(state.element_num - state.batch_point_num, 0)
    valid = history_index < completed_count[:, None]
    if not include_dead:
        valid = valid & state.alive[:, None]
    log_weights = state.log_densities - state.loglike_normalization - state.log_wdeno
    valid = valid & jnp.isfinite(log_weights)
    valid = valid & jnp.all(jnp.isfinite(state.points), axis=-1)
    flat_log_weights = jnp.where(valid, log_weights, -jnp.inf).reshape(-1)
    weights = jax.nn.softmax(flat_log_weights)
    weights = jnp.where(jnp.isfinite(weights), weights, 0.0)
    return state.points.reshape(-1, state.ndim), weights


# ---------------------------------------------------------------------------
# Core math
# ---------------------------------------------------------------------------


def weighting_seeds_manycov(
    points: Array,
    means: Array,
    inv_covariances: Array,
    norm_terms: Array,
    proposalcoeff: Array,
    mean_mask: Array | None = None,
) -> Array:
    """Gaussian mixture weight denominator — per-mean historical covariances.

    Each mean k uses its own covariance inv_covariances[k], norm_terms[k].
    """
    diff = points[:, None, :] - means[None, :, :]
    exponent = -0.5 * jnp.einsum("...j,...jk,...k->...", diff, inv_covariances, diff)
    w = norm_terms[None, :] * jnp.exp(exponent) * proposalcoeff[None, :]
    if mean_mask is not None:
        w = w * mean_mask[None, :]
    return jnp.sum(w, axis=1)


def weighting_seeds_manypoint(
    points: Array,
    means: Array,
    inv_cov: Array,
    norm_term: float,
    proposalcoeff: Array,
    mean_mask: Array | None = None,
) -> Array:
    """Gaussian mixture weight denominator."""
    diff = points[:, None, :] - means[None, :, :]
    exponent = -0.5 * jnp.einsum("...j,jk,...k->...", diff, inv_cov, diff)
    exponent = jnp.where(
        exponent == 0.0,
        -points.shape[-1] / 2.0,
        exponent,
    )
    w = norm_term * jnp.exp(exponent) * proposalcoeff[None, :]
    if mean_mask is not None:
        w = w * mean_mask[None, :]
    return jnp.sum(w, axis=1)


def _gaussian_logpdf(
    points: Array, mean: Array, inv_cov: Array, logdet: Array
) -> Array:
    """Log-density of a Gaussian up to the exact normalizing constant."""
    diff = points - mean
    quad = jnp.einsum("...d,df,...f->...", diff, inv_cov, diff)
    ndim = mean.shape[0]
    return -0.5 * (ndim * jnp.log(2.0 * jnp.pi) + logdet + quad)


def _unscented_sigma_points(mean: Array, cov: Array) -> tuple[Array, Array]:
    """Deterministic sigma points for a Gaussian with positive weights.

    Uses a lightweight unscented rule with ``kappa=2`` so the central point
    carries positive mass.  This is an approximation used only for the
    optional JS merge criterion.  Use axis-aligned covariance radii instead of
    a Cholesky factor so JS merge detection cannot fail on marginally
    non-positive-definite adaptive covariances.
    """
    ndim = mean.shape[0]
    kappa = 2.0
    scale = jnp.sqrt(ndim + kappa)
    std = jnp.sqrt(jnp.maximum(jnp.diag(cov), 1e-12))
    offsets = scale * jnp.eye(ndim, dtype=mean.dtype) * std[None, :]
    pts = [mean]
    for i in range(ndim):
        off = offsets[i]
        pts.append(mean + off)
        pts.append(mean - off)
    points = jnp.stack(pts, axis=0)
    w0 = kappa / (ndim + kappa)
    wi = 1.0 / (2.0 * (ndim + kappa))
    weights = jnp.concatenate(
        [
            jnp.array([w0], dtype=mean.dtype),
            jnp.full((2 * ndim,), wi, dtype=mean.dtype),
        ]
    )
    return points, weights


def _symmetrized_gaussian_kl(
    diff: Array,
    inv_covs: Array,
    covs: Array,
    logdets: Array,
    ndim: int,
) -> Array:
    """Symmetric KL divergence between Gaussian proposals.

    Returns 0.5 * (KL(p_i || p_j) + KL(p_j || p_i)) for all pairs (i, j).
    """
    quad_ij = jnp.einsum("ijd,jde,ije->ij", diff, inv_covs, diff)
    quad_ji = jnp.einsum("ijd,ide,ije->ij", diff, inv_covs, diff)
    # trace_ij = Tr(Σ_j^{-1} Σ_i), trace_ji = Tr(Σ_i^{-1} Σ_j)
    trace_ij = jnp.einsum("jde,ide->ij", inv_covs, covs)
    trace_ji = jnp.einsum("ide,jde->ij", inv_covs, covs)

    kl_ij = 0.5 * ((logdets[None, :] - logdets[:, None]) - ndim + trace_ij + quad_ij)
    kl_ji = 0.5 * ((logdets[:, None] - logdets[None, :]) - ndim + trace_ji + quad_ji)
    return 0.5 * (kl_ij + kl_ji)


def _compute_weighted_mean_and_cov(
    points: Array,
    log_densities: Array,
    wdeno: Array,
    mask: Array,
    loglike_normalization: float,
    eye_ndim: Array,
    cov_jitter: float,
    init_cov: Array,
) -> tuple[Array, Array, float]:
    """Weighted mean & covariance using a validity mask."""
    valid = mask & jnp.isfinite(log_densities) & jnp.isfinite(wdeno) & (wdeno > 0.0)
    logits = jnp.where(
        valid,
        log_densities - loglike_normalization - jnp.log(wdeno),
        -jnp.inf,
    )
    log_norm = jax.scipy.special.logsumexp(logits)
    n_valid = jnp.sum(mask.astype(jnp.int32))
    fallback = mask.astype(points.dtype) / jnp.maximum(n_valid, 1)
    probs = jnp.where(jnp.isfinite(log_norm), jnp.exp(logits - log_norm), fallback)
    ndim = points.shape[-1]
    mean = jnp.average(points, weights=probs, axis=0)
    diff = points - mean
    cov = jnp.einsum("i,ij,ik->jk", probs, diff, diff)
    cov = (cov + cov.T) / 2.0 + eye_ndim * cov_jitter
    sign, log_det = jnp.linalg.slogdet(cov)
    cov_has_nan = jnp.any(jnp.isnan(cov))
    # Effective sample size guard: weighted covariance from imbalanced
    # importance weights can be near-singular, freezing the proposal.
    # Require ndim+1 effective samples (minimum for full-rank covariance
    # in ndim dimensions); otherwise fall back to init_cov.
    ess = 1.0 / jnp.maximum(jnp.sum(probs * probs), 1e-300)
    cov_bad = (
        (sign <= 0)
        | (log_det < MIN_LOG_DET_COV)
        | cov_has_nan
        | ~jnp.isfinite(log_det)
        | (n_valid <= 1)
        | (ess < ndim + 1)
    )
    cov = jnp.where(cov_bad, init_cov, cov)
    log_det = jnp.where(cov_bad, jnp.linalg.slogdet(init_cov)[1], log_det)
    norm_term = jnp.exp(-0.5 * log_det) / jnp.sqrt((2 * jnp.pi) ** ndim)
    return mean, cov, norm_term


def _compute_weighted_mean_and_cov_log(
    points: Array,
    log_densities: Array,
    log_wdeno: Array,
    mask: Array,
    loglike_normalization: float,
    eye_ndim: Array,
    cov_jitter: float,
    init_cov: Array,
) -> tuple[Array, Array, float]:
    """Weighted moments with proposal denominators represented in log space."""
    valid = mask & jnp.isfinite(log_densities) & jnp.isfinite(log_wdeno)
    logits = jnp.where(
        valid, log_densities - loglike_normalization - log_wdeno, -jnp.inf
    )
    log_norm = jax.scipy.special.logsumexp(logits)
    n_valid = jnp.sum(mask.astype(jnp.int32))
    fallback = mask.astype(points.dtype) / jnp.maximum(n_valid, 1)
    probs = jnp.where(jnp.isfinite(log_norm), jnp.exp(logits - log_norm), fallback)
    ndim = points.shape[-1]
    mean = jnp.average(points, weights=probs, axis=0)
    diff = points - mean
    cov = jnp.einsum("i,ij,ik->jk", probs, diff, diff)
    cov = (cov + cov.T) / 2.0 + eye_ndim * cov_jitter
    sign, log_det = jnp.linalg.slogdet(cov)
    cov_has_nan = jnp.any(jnp.isnan(cov))
    ess = 1.0 / jnp.maximum(jnp.sum(probs * probs), 1e-300)
    cov_bad = (
        (sign <= 0)
        | (log_det < MIN_LOG_DET_COV)
        | cov_has_nan
        | ~jnp.isfinite(log_det)
        | (n_valid <= 1)
        | (ess < ndim + 1)
    )
    cov = jnp.where(cov_bad, init_cov, cov)
    log_det = jnp.where(cov_bad, jnp.linalg.slogdet(init_cov)[1], log_det)
    norm_term = jnp.exp(-0.5 * log_det) / jnp.sqrt((2 * jnp.pi) ** ndim)
    return mean, cov, norm_term


def _estimate_log_evidence(
    state: ParisMCState,
    evidence_fraction: float = 0.25,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Estimate log evidence using the latest per-process sample window.

    Uses the latest 25% of each process's samples with alive-process count
    scaling.  This combination was found to be the most robust single formula
    across diverse targets (see sweep_window_scale.py):
      - Small window (latest 25%) drops the most biased early samples.
      - Contributions and call counts are both summed over live processes, so
        their ratio already averages the parallel estimates.
    """
    n_proc = state.alive.shape[0]
    element_num = state.element_num
    batch_point_num = state.batch_point_num
    current_iter = state.current_iter
    idx = state.idx

    def _proc_contrib(j):
        def _skip(_):
            return (-jnp.inf, 0.0)

        def _handle(_):
            nj = element_num[j]
            window = jnp.maximum(jnp.floor(nj * evidence_fraction).astype(jnp.int32), 1)
            ind1 = jnp.maximum(nj - window, 0)
            ind2 = jnp.maximum(nj - batch_point_num, 0)
            rm = (idx >= ind1) & (idx < ind2)

            def _contrib(_):
                log_wdeno = jnp.where(
                    jnp.isfinite(state.log_wdeno[j]),
                    state.log_wdeno[j],
                    jnp.where(state.wdeno[j] > 0.0, jnp.log(state.wdeno[j]), -jnp.inf),
                )
                valid = (
                    rm & jnp.isfinite(state.log_densities[j]) & jnp.isfinite(log_wdeno)
                )
                log_w = jnp.where(
                    valid,
                    state.log_densities[j] - state.loglike_normalization - log_wdeno,
                    -jnp.inf,
                )
                logZ_contrib = jax.scipy.special.logsumexp(log_w)
                return (logZ_contrib, jnp.sum(state.call_num[j] * valid))

            return lax.cond(ind2 > ind1, _contrib, _skip, None)

        return lax.cond(state.alive[j], _handle, _skip, None)

    logZ_contrib, N_contrib = jax.vmap(_proc_contrib)(jnp.arange(n_proc))
    logZ_logsum = jax.scipy.special.logsumexp(logZ_contrib)
    # Keep the public diagnostic in its historical linear-space form. Evidence
    # itself stays in log space so high-dimensional targets do not collapse to
    # the log(1e-300) floor when every individual normalized weight underflows.
    logZ_sum = jnp.exp(logZ_logsum)
    Nsum = jnp.sum(N_contrib)
    Nsum = jnp.maximum(Nsum, 1.0)
    alive_count = jnp.maximum(jnp.sum(state.alive.astype(jnp.int32)), 1)
    # Nsum and logZ_logsum both aggregate over live processes. Multiplying the
    # window by alive_count here would count that factor twice and bias logZ by
    # exactly log(n_alive). This matches the full-history estimator below.
    proposal_window = state.alpha * batch_point_num
    log_weighted_sum = logZ_logsum + jnp.log(proposal_window)
    log_weighted_sum = jnp.where(
        jnp.isneginf(log_weighted_sum), jnp.log(1e-300), log_weighted_sum
    )
    logZ = state.loglike_normalization - jnp.log(Nsum) + log_weighted_sum
    dlogZ = jnp.where(
        jnp.isfinite(logZ) & jnp.isfinite(state.last_logZ),
        jnp.abs(logZ - state.last_logZ),
        0.0,
    )
    dlogZ = dlogZ * jnp.where((current_iter - state.last_logZ_iter) >= 100, 1.0, 0.0)
    return logZ, dlogZ, logZ, logZ_sum, Nsum, proposal_window, alive_count


def _estimate_log_evidence_all_samples(state: ParisMCState) -> float:
    """Estimate logZ using the full sample history [0, nj-batch_point_num) per process.

    Unlike the sliding-window estimator which uses only the last `alpha` samples,
    this uses all available samples. This provides a lower-variance estimate when
    the alpha window is too narrow, at the cost of including stale proposals.

    Uses the current best log-density as normalization to avoid overflow when
    later samples have much higher density than the initial LHS seeds.
    """
    n_proc = state.alive.shape[0]
    element_num = state.element_num
    batch_point_num = state.batch_point_num
    idx = state.idx
    # Use the running max log-density for numerical stability across the full
    # sample history.  The initial loglike_normalization can be far below the
    # best densities discovered later, which would make exp(ld - norm) overflow
    # for high-dimensional targets.
    current_norm = jnp.maximum(state.loglike_normalization, jnp.max(state.max_logden))

    def _proc_contrib(j):
        def _skip(_):
            return (-jnp.inf, 0.0)

        def _handle(_):
            nj = element_num[j]
            ind2 = jnp.maximum(nj - batch_point_num, 0)
            rm = idx < ind2

            def _contrib(_):
                log_wdeno = jnp.where(
                    jnp.isfinite(state.log_wdeno[j]),
                    state.log_wdeno[j],
                    jnp.where(state.wdeno[j] > 0.0, jnp.log(state.wdeno[j]), -jnp.inf),
                )
                valid = (
                    rm & jnp.isfinite(state.log_densities[j]) & jnp.isfinite(log_wdeno)
                )
                log_w = jnp.where(
                    valid,
                    state.log_densities[j] - current_norm - log_wdeno,
                    -jnp.inf,
                )
                logZ_contrib = jax.scipy.special.logsumexp(log_w)
                return (
                    logZ_contrib,
                    jnp.sum(state.call_num[j] * valid),
                )

            return lax.cond(ind2 > 0, _contrib, _skip, None)

        return lax.cond(state.alive[j], _handle, _skip, None)

    logZ_contrib, N_contrib = jax.vmap(_proc_contrib)(jnp.arange(n_proc))
    logZ_logsum = jax.scipy.special.logsumexp(logZ_contrib)
    Nsum = jnp.sum(N_contrib)
    Nsum = jnp.maximum(Nsum, 1.0)
    proposal_window = jnp.maximum(state.alpha * batch_point_num, 1.0)
    log_weighted_sum = logZ_logsum + jnp.log(proposal_window)
    log_weighted_sum = jnp.where(
        jnp.isneginf(log_weighted_sum), jnp.log(1e-300), log_weighted_sum
    )
    return current_norm - jnp.log(Nsum) + log_weighted_sum


# ---------------------------------------------------------------------------
# LHS-style initialization helpers
# ---------------------------------------------------------------------------


def _find_sigma_level(ndim: int, prob: float) -> Array:
    """Approximate the radius containing ``prob`` mass for an ndim Gaussian.

    The exact radius is ``sqrt(chi2.ppf(prob, ndim))``.  This scalar is only
    used to initialize the merge threshold, so the Wilson-Hilferty approximation
    avoids compiling a JAX root-finding loop during sampler initialization.
    """
    clipped_prob = min(max(float(prob), 1e-12), 1.0 - 1e-7)
    z = NormalDist().inv_cdf(clipped_prob)
    k = max(float(ndim), 1.0)
    chi2_quantile = k * (1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)) ** 0.5) ** 3
    return jnp.asarray(max(chi2_quantile, 0.0) ** 0.5)


def _lhs_unit(rng_key, lhs_num: int, ndim: int) -> Array:
    """Latin-hypercube samples in [0, 1]^ndim using pure JAX."""
    jitter_key, perm_key = jax.random.split(rng_key)
    jitter = jax.random.uniform(jitter_key, (lhs_num, ndim))
    strata = (jnp.arange(lhs_num, dtype=jitter.dtype)[:, None] + jitter) / lhs_num
    perm_keys = jax.random.split(perm_key, ndim)
    perms = jax.vmap(lambda key: jax.random.permutation(key, lhs_num))(perm_keys).T
    return jnp.take_along_axis(strata, perms, axis=0)


def _select_seed_points(
    logdensity_fn, rng_key, ndim, n_seed, lhs_num, seed_selection="diversity"
):
    """Generate LHS candidate points, then select seeds.

    Parameters
    ----------
    seed_selection:
        "diversity" — select the highest-density point, then skip any candidate
        that is within *diversity_radius* of an already-selected point
        (JAX-native behavior).
        "top_density" — select the top *n_seed* points by density with no
        diversity constraint.  This matches the original ``parismc`` behavior.
    """
    candidates = _lhs_unit(rng_key, lhs_num, ndim)
    lds = jax.vmap(logdensity_fn)(candidates)
    order = jnp.argsort(lds)[::-1]
    sorted_candidates = candidates[order]
    sorted_lds = lds[order]

    def _take_top_n():
        """Plain top-n_seed by density (original parismc behaviour)."""
        return sorted_candidates[:n_seed], sorted_lds[:n_seed]

    def _diversity():
        """Diversity-aware selection (JAX-native)."""
        diversity_radius = jnp.minimum(
            jnp.asarray(0.6, dtype=candidates.dtype),
            jnp.asarray(0.2, dtype=candidates.dtype)
            * jnp.sqrt(jnp.asarray(ndim, dtype=candidates.dtype)),
        )

        init_points = jnp.zeros((n_seed, ndim), dtype=candidates.dtype)
        init_lds = jnp.full((n_seed,), -jnp.inf, dtype=lds.dtype)
        init_mask = jnp.zeros((n_seed,), dtype=jnp.bool_)
        init_count = jnp.int32(0)
        init_selected = jnp.zeros((lhs_num,), dtype=jnp.bool_)

        def _accept_candidate(carry, idx):
            seed_points, seed_lds, seed_mask, seed_count, chosen_mask = carry
            cand = sorted_candidates[idx]
            ld = sorted_lds[idx]
            dists = jnp.sqrt(jnp.sum((seed_points - cand) ** 2, axis=-1))
            has_seed = seed_count > 0
            too_close = jnp.any(seed_mask & (dists < diversity_radius))
            accept = (seed_count < n_seed) & (~has_seed | ~too_close)

            def _store(_):
                seed_points_new = seed_points.at[seed_count].set(cand)
                seed_lds_new = seed_lds.at[seed_count].set(ld)
                seed_mask_new = seed_mask.at[seed_count].set(True)
                chosen_mask_new = chosen_mask.at[idx].set(True)
                return (
                    seed_points_new,
                    seed_lds_new,
                    seed_mask_new,
                    seed_count + jnp.int32(1),
                    chosen_mask_new,
                )

            return lax.cond(accept, _store, lambda _: carry, operand=None)

        init_carry = (init_points, init_lds, init_mask, init_count, init_selected)
        seed_points, seed_lds, seed_mask, seed_count, chosen_mask = lax.fori_loop(
            0, lhs_num, lambda i, carry: _accept_candidate(carry, i), init_carry
        )

        def _fill_remaining(carry, idx):
            seed_points, seed_lds, seed_mask, seed_count, chosen_mask = carry
            cand = sorted_candidates[idx]
            ld = sorted_lds[idx]
            accept = (seed_count < n_seed) & (~chosen_mask[idx])

            def _store(_):
                seed_points_new = seed_points.at[seed_count].set(cand)
                seed_lds_new = seed_lds.at[seed_count].set(ld)
                seed_mask_new = seed_mask.at[seed_count].set(True)
                chosen_mask_new = chosen_mask.at[idx].set(True)
                return (
                    seed_points_new,
                    seed_lds_new,
                    seed_mask_new,
                    seed_count + jnp.int32(1),
                    chosen_mask_new,
                )

            return lax.cond(accept, _store, lambda _: carry, operand=None)

        seed_points, seed_lds, seed_mask, seed_count, chosen_mask = lax.fori_loop(
            0,
            lhs_num,
            lambda i, carry: _fill_remaining(carry, i),
            (seed_points, seed_lds, seed_mask, seed_count, chosen_mask),
        )
        del seed_mask, seed_count, chosen_mask
        return seed_points, seed_lds

    return lax.cond(seed_selection == "top_density", _take_top_n, _diversity)


# ---------------------------------------------------------------------------
# Merge detection helpers
# ---------------------------------------------------------------------------


def _weight_onepoint(point, mean, inv_cov, norm_term):
    """Weight of a single point under a single Gaussian component."""
    diff = point - mean
    exponent = -0.5 * jnp.einsum("j,jk,k->", diff, inv_cov, diff)
    return norm_term * jnp.exp(exponent)


def _detect_merges(
    state: ParisMCState,
    use_kl: bool = False,
    use_js: bool = False,
    cluster_aware: bool = False,
) -> tuple[Array, int]:
    """Detect merges by Mahalanobis, KL, or JS clustering.

    Vectorized pairwise-distance implementation: computes all O(n²) distances
    in parallel via broadcasting + einsum, then a single lax.scan over the
    sorted processes determines which are absorbed.

    When *use_kl* is ``False`` and *use_js* is ``False`` (default), uses the
    symmetric Mahalanobis distance (original PARIS behaviour).  When
    ``use_kl`` is ``True``, uses the symmetric Kullback-Leibler divergence
    0.5 * [KL(N_i || N_j) + KL(N_j || N_i)] between the Gaussian proposals
    of two processes.  When ``use_js`` is ``True``, uses a deterministic
    unscented approximation of the symmetric Jensen-Shannon divergence.
    In both cases, ``merge_dist`` is treated directly as a divergence
    threshold.

    For two Gaussians N(μ_i, Σ_i) and N(μ_j, Σ_j):
        KL(N_j || N_i) = 0.5 * [log|Σ_i|/|Σ_j| + Tr(Σ_i⁻¹ Σ_j)
                                + (μ_j - μ_i)ᵀ Σ_i⁻¹ (μ_j - μ_i) - d]

    When *cluster_aware* is ``True``, processes with different seed cluster
    IDs are blocked from merging (their pairwise distance is set to infinity).
    This protects initialization coverage during the warmup phase.
    """
    alive = state.alive
    n_proc = alive.shape[0]
    ndim = state.ndim
    sort_idx = jnp.argsort(state.max_logden)[::-1]
    sorted_current_alive = alive[sort_idx]
    sorted_means_raw = state.now_means[sort_idx]
    sorted_covs_raw = state.now_covariances[sort_idx]

    # Dead process slots are intentionally poisoned elsewhere to make accidental
    # reuse obvious.  Merge detection is still vectorized over the static process
    # axis, so sanitize dead rows before linear algebra and mask them out below.
    sorted_means = jnp.where(
        sorted_current_alive[:, None],
        sorted_means_raw,
        jnp.zeros_like(sorted_means_raw),
    )
    sorted_covs = jnp.where(
        sorted_current_alive[:, None, None],
        sorted_covs_raw,
        state.eye_ndim[None, :, :],
    )
    covs_finite = jnp.all(jnp.isfinite(sorted_covs), axis=(1, 2))
    sorted_covs = jnp.where(
        covs_finite[:, None, None],
        sorted_covs,
        state.eye_ndim[None, :, :],
    )
    sorted_covs = 0.5 * (sorted_covs + jnp.swapaxes(sorted_covs, -1, -2))

    # Compute regularized covariances. Exact matrix inverses/logdets are kept
    # inside the Mahalanobis/KL branches so the approximate JS branch can avoid
    # cuSolver entirely.
    merge_cov_jitter = jnp.maximum(
        state.cov_jitter, jnp.asarray(1e-6, dtype=sorted_covs.dtype)
    )
    reg_covs = sorted_covs + state.eye_ndim[None, :, :] * merge_cov_jitter
    diag_covs = jnp.maximum(jnp.diagonal(reg_covs, axis1=-2, axis2=-1), 1e-12)
    inv_diag_covs = 1.0 / diag_covs
    diag_logdets = jnp.sum(jnp.log(diag_covs), axis=-1)

    # diff shape: (n_proc, n_proc, ndim), diff[i,j] = μ_j - μ_i
    diff = sorted_means[None, :, :] - sorted_means[:, None, :]

    idx_i = jnp.arange(n_proc)[:, None]
    idx_j = jnp.arange(n_proc)[None, :]

    def _mahalanobis():
        inv_covs = jax.vmap(jnp.linalg.inv)(reg_covs)
        # Pairwise squared Mahalanobis: dist_sq[i,j] = (μ_j-μ_i)ᵀ Σ_i⁻¹ (μ_j-μ_i)
        dist_sq = jnp.einsum("ijk,ikl,ijl->ij", diff, inv_covs, diff)
        dist_sq_masked = jnp.where(idx_i < idx_j, dist_sq, jnp.inf)
        all_dists = jnp.sqrt(jnp.maximum(dist_sq_masked, 0.0))
        return all_dists, state.merge_dist

    def _kl_divergence():
        inv_covs = jax.vmap(jnp.linalg.inv)(reg_covs)
        sign, logdets = jnp.linalg.slogdet(reg_covs)
        logdets = jnp.where(sign > 0, logdets, diag_logdets)
        # Symmetric KL(p_i, p_j) = 0.5 * (KL(p_i || p_j) + KL(p_j || p_i))
        kl_mat = _symmetrized_gaussian_kl(diff, inv_covs, reg_covs, logdets, ndim)
        kl_mat = jnp.where(idx_i < idx_j, kl_mat, jnp.inf)
        kl_mat = jnp.maximum(kl_mat, 0.0)  # numerical safety
        return kl_mat, state.merge_dist

    def _js_divergence():
        # Approximate JS divergence using a deterministic diagonal sigma-point
        # rule. Compute rows one at a time so JS does not materialize the full
        # (n_proc, n_proc, sigma_points, ndim) tensor.
        ndim_js = sorted_means.shape[-1]
        kappa = jnp.asarray(2.0, dtype=sorted_means.dtype)
        scale = jnp.sqrt(jnp.asarray(ndim_js, dtype=sorted_means.dtype) + kappa)
        weights = jnp.concatenate(
            [
                jnp.asarray([2.0 / (ndim_js + 2.0)], dtype=sorted_means.dtype),
                jnp.full(
                    (2 * ndim_js,),
                    1.0 / (2.0 * (ndim_js + 2.0)),
                    dtype=sorted_means.dtype,
                ),
            ],
            axis=0,
        )

        def _row(i):
            mean_i = sorted_means[i]
            std_i = jnp.sqrt(diag_covs[i])
            offsets_i = scale * state.eye_ndim * std_i[None, :]
            sigma_points_i = jnp.concatenate(
                [
                    mean_i[None, :],
                    mean_i[None, :] + offsets_i,
                    mean_i[None, :] - offsets_i,
                ],
                axis=0,
            )
            self_diff = sigma_points_i - mean_i[None, :]
            self_quad = jnp.sum(
                self_diff * self_diff * inv_diag_covs[i][None, :], axis=-1
            )
            log_self = -0.5 * (
                ndim_js * jnp.log(2.0 * jnp.pi) + diag_logdets[i] + self_quad
            )

            other_diff = sigma_points_i[None, :, :] - sorted_means[:, None, :]
            other_quad = jnp.sum(
                other_diff * other_diff * inv_diag_covs[:, None, :], axis=-1
            )
            log_other = -0.5 * (
                ndim_js * jnp.log(2.0 * jnp.pi) + diag_logdets[:, None] + other_quad
            )
            mix_log = jnp.logaddexp(log_self[None, :], log_other) - jnp.log(2.0)
            return jnp.sum(weights[None, :] * (log_self[None, :] - mix_log), axis=-1)

        one_way = jax.lax.map(_row, jnp.arange(n_proc))
        js_mat = 0.5 * (one_way + one_way.T)
        js_mat = jnp.where(idx_i < idx_j, js_mat, jnp.inf)
        js_mat = jnp.maximum(js_mat, 0.0)
        return js_mat, state.merge_dist

    # ``use_js`` and ``use_kl`` are Python booleans closed over by the kernel
    # factory.  Keep this as a Python branch so XLA only traces the selected
    # merge metric; using lax.cond here forces all metric branches to compile.
    if use_js:
        all_dists, threshold = _js_divergence()
    elif use_kl:
        all_dists, threshold = _kl_divergence()
    else:
        all_dists, threshold = _mahalanobis()

    # Cluster-aware merge protection: during warmup, block cross-cluster
    # merges by setting distances to infinity for different-cluster pairs.
    def _apply_cluster_aware(dists):
        sorted_clusters = state.seed_cluster_ids[sort_idx]
        same_cluster = sorted_clusters[:, None] == sorted_clusters[None, :]
        # Allow merges only within the same cluster
        dists = jnp.where(same_cluster, dists, jnp.inf)
        return dists

    all_dists = lax.cond(
        cluster_aware,
        _apply_cluster_aware,
        lambda d: d,
        all_dists,
    )

    # Single scan over sorted processes: for each currently alive j, check if
    # any alive higher-density process i < j is within the threshold.  The scan
    # must start from the current alive mask; otherwise previously absorbed
    # processes can be resurrected by a later merge pass.

    def _merge_scan(carry, j):
        alive_so_far = carry
        earlier = (idx_i[:, 0] < j) & alive_so_far
        mergeable = earlier & (all_dists[:, j] <= threshold)
        is_alive = sorted_current_alive[j]
        absorbed = is_alive & jnp.any(mergeable)
        alive_so_far = alive_so_far.at[j].set(is_alive & ~absorbed)
        return alive_so_far, absorbed

    init_alive = sorted_current_alive
    sorted_alive, _ = jax.lax.scan(_merge_scan, init_alive, jnp.arange(n_proc))

    # Map back to original ordering
    new_alive = alive.at[sort_idx].set(sorted_alive)
    merged_count = jnp.sum((alive & ~new_alive).astype(jnp.int32))
    return new_alive, merged_count


def _detect_single_weight_merges(
    state: ParisMCState,
    window_size: int,
    cluster_aware: bool = False,
) -> tuple[Array, int]:
    """Implement original ParisMC's greedy ``merge_type='single'`` rule.

    Each process's latest sample is evaluated under every other active
    process's recent proposal mixture. A pair merges when the cross-proposal
    denominator is at least the sample's current denominator. Calculations are
    kept in log space and invalid history slots are masked.
    """
    window_size = min(window_size, state.points.shape[1])
    n_proc = state.alive.shape[0]
    sort_idx = jnp.argsort(state.max_logden)[::-1]
    sorted_alive = state.alive[sort_idx]
    pairwise = jnp.zeros((n_proc, n_proc), dtype=jnp.bool_)

    def _pair_body(flat_index, matrix):
        j = flat_index // n_proc
        p = flat_index % n_proc
        target_proc = sort_idx[j]
        proposal_proc = sort_idx[p]
        allowed = sorted_alive[j] & sorted_alive[p] & (j != p)
        same_cluster = (
            state.seed_cluster_ids[target_proc] == state.seed_cluster_ids[proposal_proc]
        )
        allowed = allowed & (~cluster_aware | same_cluster)

        def _compare(_):
            target_index = jnp.maximum(
                state.element_num[target_proc] - state.batch_point_num, 0
            )
            target = state.points[target_proc, target_index]
            proposal_count = state.element_num[proposal_proc]
            start = jnp.maximum(proposal_count - window_size, 0)
            history_indices = start + jnp.arange(window_size)
            history_mask = history_indices < proposal_count
            means = lax.dynamic_slice_in_dim(
                state.means[proposal_proc], start, window_size
            )
            coefficients = lax.dynamic_slice_in_dim(
                state.proposalcoeff[proposal_proc], start, window_size
            )
            covariance_index = jnp.minimum(
                history_indices // state.cov_update_count, state.max_cov - 1
            )
            inverse_covariances = state.inv_covariances[proposal_proc, covariance_index]
            norm_terms = state.gaussian_normterms[proposal_proc, covariance_index]
            diff = target[None, :] - means
            exponent = -0.5 * jnp.einsum(
                "ij,ijk,ik->i", diff, inverse_covariances, diff
            )
            log_components = jnp.log(norm_terms) + exponent + jnp.log(coefficients)
            log_addon = jax.scipy.special.logsumexp(
                jnp.where(history_mask, log_components, -jnp.inf)
            )
            log_current = state.log_wdeno[target_proc, target_index]
            return jnp.isfinite(log_addon) & (log_addon >= log_current)

        merges = lax.cond(allowed, _compare, lambda _: False, None)
        return matrix.at[j, p].set(merges)

    pairwise = lax.fori_loop(0, n_proc * n_proc, _pair_body, pairwise)

    def _greedy_pair(carry, j):
        alive, classified = carry
        candidates = pairwise[j] & alive & ~classified
        candidates = candidates.at[j].set(False)
        found = alive[j] & ~classified[j] & jnp.any(candidates)
        partner = jnp.argmax(candidates.astype(jnp.int32))
        survivor = jnp.minimum(j, partner)
        absorbed = jnp.maximum(j, partner)
        alive = alive.at[absorbed].set(jnp.where(found, False, alive[absorbed]))
        classified = classified.at[survivor].set(
            jnp.where(found, True, classified[survivor])
        )
        classified = classified.at[absorbed].set(
            jnp.where(found, True, classified[absorbed])
        )
        return (alive, classified), None

    (new_sorted_alive, _), _ = lax.scan(
        _greedy_pair,
        (sorted_alive, jnp.zeros_like(sorted_alive)),
        jnp.arange(n_proc),
    )
    new_alive = state.alive.at[sort_idx].set(new_sorted_alive)
    merged_count = jnp.sum((state.alive & ~new_alive).astype(jnp.int32))
    return new_alive, merged_count


def _oracle_approximating_shrinkage(cov_matrix, n_samples, eye_ndim):
    """Oracle Approximating Shrinkage estimator.

    Shrinks covariance matrix towards scaled identity.
    """
    ndim = eye_ndim.shape[0]
    mu = jnp.trace(cov_matrix) / ndim
    sum_of_squares = jnp.sum(cov_matrix**2)
    squared_trace = (mu * ndim) ** 2

    numerator = (1 - 2.0 / ndim) * sum_of_squares + squared_trace
    denominator = (n_samples + 1 - 2.0 / ndim) * sum_of_squares + (
        1 - n_samples / ndim
    ) * squared_trace
    shrinkage = jnp.where(denominator > 0, numerator / denominator, 1.0)
    shrinkage = jnp.minimum(shrinkage, 1.0)

    shrunk_cov = (1.0 - shrinkage) * cov_matrix
    shrunk_cov = shrunk_cov + eye_ndim * (shrinkage * mu)
    return shrunk_cov, shrinkage


def _apply_beta_correction(
    cov,
    points,
    mean,
    probs,
    eye_ndim,
    rng_key,
    beta_mc_samples=500,
) -> Array:
    """Apply beta boundary correction to covariance matrix using JAX grad.

    Uses jax.grad for gradient computation (avoids finite-difference loop
    that would require static ndim).
    Uses a fixed number of MC samples for JIT shape compatibility.
    """
    cov_inv = jnp.linalg.inv(cov + eye_ndim * 1e-10)
    diff = points - mean
    Adiff = jnp.einsum("jk,ik->ji", cov_inv, diff)
    W = probs
    W_sum = jnp.array(1.0)
    mc_samples = beta_mc_samples

    # Generate zero-mean test samples once
    noise = jax.random.normal(rng_key, (mc_samples,) + eye_ndim.shape[:1])
    L = jnp.linalg.cholesky(cov + eye_ndim * 1e-10)
    original_zeromean_samples = noise @ L.T

    # OOB fraction at current beta=1
    oob = jnp.any(
        (original_zeromean_samples < (0.0 - mean))
        | (original_zeromean_samples > (1.0 - mean)),
        axis=1,
    )
    oob_frac = jnp.mean(oob.astype(cov.dtype))

    def _objective(beta):
        scaling = beta**2
        scaled_diff = diff * scaling[None, :]
        A_inner = jnp.einsum("ij,ji->i", scaled_diff, Adiff)
        A_inner_W = jnp.dot(A_inner, W)

        scaling_factor = jnp.prod(scaling)
        sign2, log_det_for_norm = jnp.linalg.slogdet(cov)
        log_det_safe = jnp.where(sign2 > 0, log_det_for_norm, 0.0)
        gaussian_normterm = (
            jnp.exp(-0.5 * log_det_safe)
            * jnp.sqrt(scaling_factor)
            / jnp.sqrt((2 * jnp.pi) ** eye_ndim.shape[0])
        )

        scaled_oob = jnp.any(
            (original_zeromean_samples < (0.0 - mean) * scaling[None, :])
            | (original_zeromean_samples > (1.0 - mean) * scaling[None, :]),
            axis=1,
        )
        portion = 1.0 - jnp.mean(scaled_oob.astype(cov.dtype))

        return 0.5 * A_inner_W + W_sum * jnp.log(
            jnp.maximum(1.0 / jnp.maximum(gaussian_normterm, 1e-300) * portion, 1e-300)
        )

    grad_fn = jax.grad(_objective)

    def _optimize_beta(_):
        beta = jnp.ones(eye_ndim.shape[0])

        def step(i, b):
            g = grad_fn(b)
            b_new = b - jnp.array(0.01) * g
            return jnp.clip(b_new, 0.5, 1.0)

        beta = lax.fori_loop(0, 20, step, beta)
        return cov / beta[:, None] / beta[None, :]

    def _no_beta(_):
        return cov

    return lax.cond(oob_frac > 0.1, _optimize_beta, _no_beta, None)


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------


def init(
    position: ArrayTree,
    logdensity_fn: Callable,
    rng_key: PRNGKey,
    *,
    n_seed: int = 10,
    max_iterations: int = 10000,
    gamma: int = 100,
    alpha: int = 1000,
    trail_size: int = 1000,
    boundary_limiting: bool = True,
    use_beta: bool = True,
    integral_num: int = 100000,
    cov_jitter: float = 1e-10,
    merge_confidence: float = 0.9,
    init_cov_scale: float = 0.05,
    lhs_num: int = 0,
    seed_selection: str = "diversity",
    merge_dist: float | None = None,
    use_js_merge: bool = False,
    external_seed_points: Array | None = None,
    external_seed_logdensities: Array | None = None,
    external_seed_covariances: Array | None = None,
    external_seed_cluster_ids: Array | None = None,
    merge_warmup_steps: int = 0,
    merge_interval: int = 1,
) -> ParisMCState:
    """Initialize the ParisMC sampler state.

    Seed points are selected via Latin Hypercube Sampling (LHS) by default.
    When *external_seed_points* is provided, LHS is skipped and the supplied
    points are used directly.

    Parameters
    ----------
    external_seed_points:
        Optional pre-selected seed points with shape ``(n_seed, ndim)``.
        When provided, LHS generation is bypassed entirely.
    external_seed_logdensities:
        Log-densities corresponding to *external_seed_points*, shape ``(n_seed,)``.
        When ``None`` and *external_seed_points* is provided, they are computed
        automatically via ``vmap(logdensity_fn)``.
    external_seed_covariances:
        Optional per-seed initial proposal covariances with shape
        ``(n_seed, ndim, ndim)``.  When provided, these replace the default
        scalar ``init_cov_scale * I`` for the corresponding processes.
        If ``None``, all processes use the scalar default.
    external_seed_cluster_ids:
        Optional cluster IDs from initialization, shape ``(n_seed,)``.
        Used together with *merge_warmup_steps* for cluster-aware merge
        protection.
    merge_warmup_steps:
        Number of initial iterations where cross-cluster merging is blocked.
        During warmup, processes with different cluster IDs are not merged.
        Set to ``0`` (default) to use the original merge rule.
    """
    ndim = jnp.ravel(position).shape[0]
    max_samples = max_iterations
    max_cov = max_iterations // gamma + 1
    init_cov = jnp.eye(ndim) * init_cov_scale
    init_inv_cov = jnp.linalg.inv(init_cov)

    # Seed point selection: external seeds take priority over LHS.
    # When external seeds are provided, their count determines n_seed.
    # This supports quality-filtered warm-start seeds where the number of
    # quality candidates may be fewer than the requested n_seed.
    _using_external = external_seed_points is not None
    if _using_external:
        _ext_pts = jnp.atleast_2d(jnp.asarray(external_seed_points))
        _ext_n = _ext_pts.shape[0]
        if _ext_pts.shape[1] != ndim:
            raise ValueError(
                f"external_seed_points must have ndim={ndim}, "
                f"got shape {_ext_pts.shape}"
            )
        if _ext_n > n_seed:
            raise ValueError(
                f"external_seed_points has {_ext_n} seeds but n_seed={n_seed}. "
                f"Provide at most n_seed external seeds."
            )
        # Adjust n_seed to match the supplied external seeds.
        # Per idea.md: "Do not add low-quality processes merely because
        # n_seed is large."
        if _ext_n != n_seed:
            n_seed = _ext_n
        if boundary_limiting:
            _lo = jnp.min(_ext_pts)
            _hi = jnp.max(_ext_pts)
            if _lo < 0.0 or _hi > 1.0:
                raise ValueError(
                    "external_seed_points must lie in [0, 1]^d when "
                    "boundary_limiting=True"
                )
        if not jnp.all(jnp.isfinite(_ext_pts)):
            raise ValueError("external_seed_points must be finite")
        seed_points = _ext_pts
        if external_seed_logdensities is not None:
            _ext_lds = jnp.asarray(external_seed_logdensities)
            if _ext_lds.shape != (_ext_n,):
                raise ValueError(
                    f"external_seed_logdensities must have shape ({_ext_n},), "
                    f"got {_ext_lds.shape}"
                )
            seed_lds = _ext_lds
            _initialization_evals = 0
        else:
            seed_lds = jax.vmap(logdensity_fn)(seed_points)
            _initialization_evals = n_seed
        # When using external seeds, record 0 to indicate "no LHS was used".
        _effective_lhs = 0
    else:
        if lhs_num <= 0:
            lhs_num = max(1000, 10 * n_seed)
        _effective_lhs = lhs_num
        _, lhs_key = jax.random.split(rng_key)
        seed_points, seed_lds = _select_seed_points(
            logdensity_fn,
            lhs_key,
            ndim,
            n_seed,
            lhs_num,
            seed_selection=seed_selection,
        )
        _initialization_evals = lhs_num

    max_init_ld = jnp.max(seed_lds)
    # Seed quality diagnostics (Python-level, outside JIT)
    _seed_ld_min = float(jnp.min(seed_lds))
    _seed_ld_max = float(max_init_ld)
    _seed_quality_gap = _seed_ld_max - _seed_ld_min
    if _seed_quality_gap >= 30.0:
        import warnings

        message = (
            "Large seed quality gap ({:.1f}). Max logd={:.3f}, min logd={:.3f}. "
            "This may indicate that low-quality seeds are being included. "
            "Consider reducing n_seed or providing external seeds."
        ).format(_seed_quality_gap, _seed_ld_max, _seed_ld_min)
        warnings.warn(
            message,
            stacklevel=2,
        )

    # --- External covariance handling ---
    _using_external_cov = external_seed_covariances is not None
    if _using_external_cov:
        _ext_covs = jnp.asarray(external_seed_covariances)
        if (
            _ext_covs.shape[0] != n_seed
            or _ext_covs.shape[1] != ndim
            or _ext_covs.shape[2] != ndim
        ):
            raise ValueError(
                f"external_seed_covariances must have shape ({n_seed}, {ndim}, {ndim}), "
                f"got {_ext_covs.shape}"
            )
        # Validate SPD
        _ext_cov_used = jnp.ones(n_seed, dtype=jnp.bool_)
    else:
        _ext_covs = jnp.zeros((n_seed, ndim, ndim))
        _ext_cov_used = jnp.zeros(n_seed, dtype=jnp.bool_)

    # --- Cluster ID handling ---
    if external_seed_cluster_ids is not None:
        _ext_clusters = jnp.asarray(external_seed_cluster_ids)
        if _ext_clusters.shape != (n_seed,):
            raise ValueError(
                f"external_seed_cluster_ids must have shape ({n_seed},), "
                f"got {_ext_clusters.shape}"
            )
        seed_cluster_ids = _ext_clusters
    else:
        # Default: sequential IDs (each seed is its own cluster)
        seed_cluster_ids = jnp.arange(n_seed, dtype=jnp.int32)

    points = jnp.zeros((n_seed, max_samples, ndim))
    log_densities = jnp.full((n_seed, max_samples), -jnp.inf)
    means = jnp.zeros((n_seed, max_samples, ndim))
    wdeno = jnp.zeros((n_seed, max_samples))
    log_wdeno = jnp.full((n_seed, max_samples), -jnp.inf)
    if _using_external_cov:
        _ext_inv_covs = jax.vmap(jnp.linalg.inv)(_ext_covs)
        inv_covariances = jnp.tile(_ext_inv_covs[:, None, :, :], (1, max_cov, 1, 1))
        sign, logdet = jax.vmap(jnp.linalg.slogdet)(_ext_covs)
        logdet = jnp.where(sign > 0, logdet, jnp.linalg.slogdet(init_cov)[1])
        _ext_norms = jnp.exp(-0.5 * logdet) / jnp.sqrt((2 * jnp.pi) ** ndim)
        gaussian_normterms = jnp.tile(_ext_norms[:, None], (1, max_cov))
    else:
        inv_covariances = jnp.tile(
            init_inv_cov[None, None, :, :], (n_seed, max_cov, 1, 1)
        )
        det_init = jnp.linalg.det(init_cov)
        gaussian_normterms = jnp.full(
            (n_seed, max_cov), 1.0 / jnp.sqrt((2 * jnp.pi) ** ndim * det_init)
        )
    call_num = jnp.zeros((n_seed, max_samples))
    proposalcoeff = jnp.ones((n_seed, max_samples))

    # Initialize now_covariances: use external when provided, otherwise scalar init_cov
    if _using_external_cov:
        now_covariances = _ext_covs
    else:
        now_covariances = jnp.tile(init_cov[None, :, :], (n_seed, 1, 1))

    # Compute per-process normterms from their initial covariances
    def _per_cov_norm(cov):
        sign2, log_det2 = jnp.linalg.slogdet(cov)
        safe = jnp.where(sign2 > 0, log_det2, jnp.linalg.slogdet(init_cov)[1])
        return jnp.exp(-0.5 * safe) / jnp.sqrt((2 * jnp.pi) ** ndim)

    now_normterms = jax.vmap(_per_cov_norm)(now_covariances)
    now_means = jnp.zeros((n_seed, ndim))
    max_logden = jnp.full(n_seed, -jnp.inf)
    element_num = jnp.ones(n_seed, dtype=jnp.int32)
    alive = jnp.ones(n_seed, dtype=bool)
    idx = jnp.arange(max_samples, dtype=jnp.int32)
    eye_ndim = jnp.eye(ndim)

    # Initialize each process with its seed point
    points = points.at[:, 0].set(seed_points)
    log_densities = log_densities.at[:, 0].set(seed_lds)
    means = means.at[:, 0].set(seed_points)
    max_logden = max_logden.at[:].set(seed_lds)
    now_means = now_means.at[:].set(seed_points)
    call_num = call_num.at[:, 0].set(1.0)

    # Initialize wdeno with regularized weighting
    first_norm = gaussian_normterms[:, 0]
    wdeno_init = first_norm * jnp.exp(-ndim / 2.0)
    wdeno = wdeno.at[:, 0].set(wdeno_init)
    log_wdeno = log_wdeno.at[:, 0].set(jnp.log(first_norm) - ndim / 2.0)

    # LogZ circular buffer: store last ~5% of iterations (min 10, max 200)
    tail_length = int(max(10, min(200, max_iterations // 20)))
    logZ_history = jnp.full((tail_length,), jnp.nan)
    logZ_history_idx = jnp.int32(0)

    return ParisMCState(
        idx=idx,
        eye_ndim=eye_ndim,
        points=points,
        log_densities=log_densities,
        means=means,
        wdeno=wdeno,
        log_wdeno=log_wdeno,
        inv_covariances=inv_covariances,
        gaussian_normterms=gaussian_normterms,
        call_num=call_num,
        proposalcoeff=proposalcoeff,
        now_covariances=now_covariances,
        now_normterms=now_normterms,
        now_means=now_means,
        max_logden=max_logden,
        element_num=element_num,
        alive=alive,
        n_proc=n_seed,
        max_samples=max_samples,
        ndim=ndim,
        max_cov=max_cov,
        loglike_normalization=max_init_ld,
        current_iter=0,
        total_evals=_initialization_evals,
        initialization_evals=_initialization_evals,
        last_logZ=-jnp.inf,
        last_logZ_iter=-1000,
        last_dlogZ=jnp.inf,
        last_logZ_all=-jnp.inf,
        last_max_ld=-jnp.inf,
        max_ld_stable_count=0,
        # When merge_dist is explicitly provided, use it directly (original-parismc
        # compatibility: upstream hardcodes merge_dist=4).  Otherwise derive from
        # merge_confidence: higher confidence → larger merge radius (more merging,
        # fewer alive processes, fewer evals).  This matches original parismc's
        # aggressive merge_dist=4 hardcode where high-mc configs collapse to ~1 alive.
        merge_dist=(
            _find_sigma_level(ndim, merge_confidence)
            if merge_dist is None
            else merge_dist
        ),
        gamma=gamma,
        cov_update_count=1 * gamma,
        alpha=alpha,
        batch_point_num=1,
        boundary_limiting=boundary_limiting,
        use_beta=use_beta,
        integral_num=integral_num,
        trail_size=trail_size,
        cov_jitter=cov_jitter,
        lhs_num=_effective_lhs,
        tail_length=tail_length,
        logZ_history=logZ_history,
        logZ_history_idx=logZ_history_idx,
        merge_warmup_steps=merge_warmup_steps,
        merge_interval=merge_interval,
        seed_cluster_ids=seed_cluster_ids,
        external_cov_used=_ext_cov_used,
    )


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


def build_kernel(
    trail_size: int = 1000,
    num_inner_steps: int = 1,
    alpha: int = 200,
    use_kl_merge: bool = False,
    use_js_merge: bool = False,
    merge_interval: int = 1,
    evidence_fraction: float = 0.25,
    merge_strategy: str = "distance",
    hmc_step_size: float = 0.0,
    hmc_num_steps: int = 10,
):
    """Build the ParisMC kernel.

    When ``num_inner_steps > 1`` the kernel batches multiple iterations
    inside a single ``lax.scan``, reducing Python-JAX boundary crossings
    following the pattern used by BlackJAX SMC (which wraps many MCMC
    steps inside each SMC step).

    Parameters
    ----------
    use_kl_merge:
        If ``True``, use the symmetric KL divergence between Gaussian
        proposals as the merge criterion instead of Mahalanobis distance.
        ``merge_dist`` is treated as the direct KL threshold in this mode.
    use_js_merge:
        If ``True``, use an unscented approximation of the symmetric
        Jensen-Shannon divergence as the merge criterion instead of
        Mahalanobis distance.  ``merge_dist`` is treated as the explicit JS
        threshold in this mode.

    Returns
    -------
    kernel
        ``kernel(rng_key, state, logdensity_fn) -> (ParisMCState, ParisMCInfo)``
        When ``num_inner_steps > 1`` each info leaf has a leading batch
        dimension of size ``num_inner_steps``.
    """
    _trail_size = int(trail_size)
    _num_inner_steps = int(num_inner_steps)
    _alpha_window = int(alpha)
    _use_kl_merge = bool(use_kl_merge)
    _use_js_merge = bool(use_js_merge)
    _evidence_fraction = float(evidence_fraction)
    _merge_strategy = str(merge_strategy)
    _hmc_step_size = float(hmc_step_size)
    _hmc_num_steps = int(hmc_num_steps)
    _hmc_mode = (_hmc_step_size > 0.0) & (_hmc_num_steps > 0)
    if _use_kl_merge and _use_js_merge:
        raise ValueError("use_kl_merge and use_js_merge are mutually exclusive")
    if _merge_strategy not in {"distance", "single"}:
        raise ValueError("merge_strategy must be 'distance' or 'single'")
    if _merge_strategy == "single" and (_use_kl_merge or _use_js_merge):
        raise ValueError("single merge_strategy cannot be combined with KL or JS")
    if not 0.0 < _evidence_fraction <= 1.0:
        raise ValueError("evidence_fraction must be in (0, 1]")

    def _step_fn(rng_key, state, logdensity_fn):
        n_proc = state.alive.shape[0]
        ndim = state.ndim
        alive = state.alive
        prev_alive = alive
        elnum = state.element_num
        gamma = state.gamma
        current_iter = state.current_iter
        max_samples = state.max_samples
        cov_up = state.cov_update_count
        idx = state.idx

        new_norm = jnp.maximum(state.loglike_normalization, jnp.max(state.max_logden))

        # ---- Step 1: Update proposal denominators in log space ---------------------
        def _wdeno_slice(
            points_j,
            means_j,
            inv_covariances_j,
            gaussian_normterms_j,
            proposalcoeff_j,
            log_wdeno_j,
            alive_j,
            nj,
        ):
            def _fn(log_wdeno):
                ind1 = jnp.maximum(nj - state.alpha, 0)
                ind2 = nj
                _max_samples = points_j.shape[0]
                repair_window = min(_alpha_window, _max_samples)

                # 1. Add the latest proposal to the current rolling window.
                #    Evaluates nj points against the single latest mean (O(nj·d²))
                #    instead of the full O(M²·d²) pairwise einsum.
                ind1_new = jnp.maximum(ind2 - state.batch_point_num, 0)
                point_mask_current = (idx >= ind1) & (idx < ind2)
                latest_cov_idx = (ind2 - 1) // cov_up
                inv_cov = inv_covariances_j[latest_cov_idx]
                norm_term = gaussian_normterms_j[latest_cov_idx]
                latest_mean = means_j[ind1_new]
                diff = points_j - latest_mean[None, :]
                exponent = -0.5 * jnp.einsum("ij,jk,ik->i", diff, inv_cov, diff)
                exponent = jnp.where(
                    jnp.abs(exponent) < _ZERO_EXP_THRESHOLD,
                    -ndim / 2.0,
                    exponent,
                )
                log_addon_new = (
                    jnp.log(norm_term) + exponent + jnp.log(proposalcoeff_j[ind1_new])
                )
                log_wdeno = jnp.where(
                    point_mask_current,
                    jnp.logaddexp(log_wdeno, log_addon_new),
                    log_wdeno,
                )

                # 2. Add older proposals to the latest batch point(s).
                #    Evaluates 1 new point against ~alpha means (O(α·d²))
                #    instead of O(M²·d²).
                ind2_old = ind2 - state.batch_point_num
                mean_mask_old = (idx >= ind1) & (idx < ind2_old)
                mean_cov_idx = idx // cov_up
                new_pt = points_j[ind2_old]
                diff2 = new_pt[None, None, :] - means_j[None, :, :]
                exponent2 = -0.5 * jnp.einsum(
                    "...j,...jk,...k->...",
                    diff2,
                    inv_covariances_j[mean_cov_idx],
                    diff2,
                )
                log_w2 = (
                    jnp.log(gaussian_normterms_j[mean_cov_idx])
                    + exponent2[0]
                    + jnp.log(proposalcoeff_j)
                )
                log_w2 = jnp.where(mean_mask_old, log_w2, -jnp.inf)
                log_addon_old = jax.scipy.special.logsumexp(log_w2)
                log_wdeno = log_wdeno.at[ind2_old].set(
                    jnp.logaddexp(log_wdeno[ind2_old], log_addon_old)
                )

                # 3. Remove proposals that just fell out of the rolling window.
                #    Evaluates ~alpha points against 1 expired mean (O(α·d²)).
                def _subtract_expired(log_wdeno):
                    ind1_old = jnp.maximum(ind1 - state.batch_point_num, 0)
                    point_mask_old = (idx >= ind1) & (idx < ind2_old)
                    expired_cov_idx = (ind1 - 1) // cov_up
                    inv_cov3 = inv_covariances_j[expired_cov_idx]
                    norm_term3 = gaussian_normterms_j[expired_cov_idx]
                    expired_mean = means_j[ind1_old]
                    diff3 = points_j - expired_mean[None, :]
                    exponent3 = -0.5 * jnp.einsum("ij,jk,ik->i", diff3, inv_cov3, diff3)
                    exponent3 = jnp.where(
                        jnp.abs(exponent3) < _ZERO_EXP_THRESHOLD,
                        -ndim / 2.0,
                        exponent3,
                    )
                    log_expired = (
                        jnp.log(norm_term3)
                        + exponent3
                        + jnp.log(proposalcoeff_j[ind1_old])
                    )
                    delta = log_expired - log_wdeno
                    safe = point_mask_old & (delta < -1e-6)
                    subtracted = log_wdeno + jnp.log1p(-jnp.exp(delta))
                    return (
                        jnp.where(safe, subtracted, log_wdeno),
                        point_mask_old & ~safe,
                    )

                log_wdeno, unsafe_subtraction = lax.cond(
                    ind1 > 0,
                    _subtract_expired,
                    lambda x: (x, jnp.zeros_like(point_mask_current)),
                    log_wdeno,
                )

                # Correctness repair: the rolling add/subtract update above can
                # accumulate enough cancellation error to make a positive proposal
                # denominator negative. Repair only invalid active-window entries
                # from first principles; leave valid rolling denominators unchanged
                # to preserve the sampler's established adaptation behavior.
                slice_start = jnp.minimum(
                    ind1, jnp.maximum(_max_samples - repair_window, 0)
                )
                win_idx = slice_start + jnp.arange(repair_window)
                valid_point = (win_idx >= ind1) & (win_idx < ind2)
                current_log_wdeno = log_wdeno[win_idx]
                invalid_wdeno = valid_point & (
                    ~jnp.isfinite(current_log_wdeno) | unsafe_subtraction[win_idx]
                )

                def _repair_invalid(log_wdeno_val):
                    valid_mean = valid_point
                    ndim_static = points_j.shape[-1]
                    zero_start = jnp.asarray(0, dtype=slice_start.dtype)
                    pts_win = lax.dynamic_slice(
                        points_j,
                        (slice_start, zero_start),
                        (repair_window, ndim_static),
                    )
                    means_win = lax.dynamic_slice(
                        means_j, (slice_start, zero_start), (repair_window, ndim_static)
                    )
                    cov_idx_win = win_idx // cov_up
                    inv_cov_win = inv_covariances_j[cov_idx_win]
                    norm_win = gaussian_normterms_j[cov_idx_win]
                    coeff_win = proposalcoeff_j[win_idx]
                    diff_win = pts_win[:, None, :] - means_win[None, :, :]
                    exponent_win = -0.5 * jnp.einsum(
                        "pmd,mdf,pmf->pm", diff_win, inv_cov_win, diff_win
                    )
                    log_terms = (
                        jnp.log(norm_win)[None, :]
                        + exponent_win
                        + jnp.log(coeff_win)[None, :]
                    )
                    log_terms = jnp.where(valid_mean[None, :], log_terms, -jnp.inf)
                    exact_log_wdeno = jax.scipy.special.logsumexp(log_terms, axis=1)
                    return log_wdeno_val.at[win_idx].set(
                        jnp.where(invalid_wdeno, exact_log_wdeno, current_log_wdeno)
                    )

                return lax.cond(
                    jnp.any(invalid_wdeno),
                    _repair_invalid,
                    lambda x: x,
                    log_wdeno,
                )

            return lax.cond(alive_j & (nj > 0), _fn, lambda x: log_wdeno_j, log_wdeno_j)

        state = lax.cond(
            current_iter > 0,
            lambda s: s._replace(
                log_wdeno=lax.map(
                    lambda j: _wdeno_slice(
                        s.points[j],
                        s.means[j],
                        s.inv_covariances[j],
                        s.gaussian_normterms[j],
                        s.proposalcoeff[j],
                        s.log_wdeno[j],
                        alive[j],
                        elnum[j],
                    ),
                    jnp.arange(n_proc),
                )
            ),
            lambda s: s,
            state,
        )
        state = state._replace(wdeno=jnp.exp(state.log_wdeno))

        # ---- Step 2: Merge detection (skip on first iteration, matching original) ---
        # During merge_warmup_steps, use cluster-aware merging to protect
        # initialization coverage: only allow merges within the same seed cluster.
        _in_warmup = (state.merge_warmup_steps > 0) & (
            current_iter < state.merge_warmup_steps
        )
        _has_clusters = jnp.any(state.seed_cluster_ids >= 0)

        def _do_merge(_):
            _cluster_aware = _in_warmup & _has_clusters
            if _merge_strategy == "single":
                new_alive, merged_count = _detect_single_weight_merges(
                    state,
                    _alpha_window,
                    cluster_aware=_cluster_aware,
                )
            else:
                new_alive, merged_count = _detect_merges(
                    state,
                    _use_kl_merge,
                    _use_js_merge,
                    cluster_aware=_cluster_aware,
                )

            def _apply_merge(_):
                newly_dead = state.alive & ~new_alive
                max_logden = jnp.where(newly_dead, -jnp.inf, state.max_logden)
                return state._replace(
                    max_logden=max_logden,
                    alive=new_alive,
                    n_proc=jnp.sum(new_alive.astype(jnp.int32)),
                )

            return lax.cond(
                merged_count > 0,
                _apply_merge,
                lambda _: state,
                None,
            )

        state = lax.cond(
            (current_iter > 0) & (current_iter % state.merge_interval == 0),
            _do_merge,
            lambda s: s,
            state,
        )
        alive = state.alive

        # ---- Step 3: Update moments ------------------------------------------------
        def _moments_slice(
            points_j,
            log_densities_j,
            log_wdeno_j,
            alive_j,
            nj,
            now_means_j,
            now_covariances_j,
            now_normterms_j,
        ):
            vm = idx < nj
            init_cov_mat = now_covariances_j

            def _fn(_):
                mean, cov, nt = _compute_weighted_mean_and_cov_log(
                    points_j,
                    log_densities_j,
                    log_wdeno_j,
                    vm,
                    new_norm,
                    state.eye_ndim,
                    state.cov_jitter,
                    init_cov_mat,
                )
                return mean, cov, nt

            def _skip(_):
                return now_means_j, now_covariances_j, now_normterms_j

            return lax.cond(alive_j & (nj > 0), _fn, _skip, None)

        old_covs = state.now_covariances
        new_means, new_covs, new_nts = jax.vmap(_moments_slice)(
            state.points,
            state.log_densities,
            state.log_wdeno,
            alive,
            elnum,
            state.now_means,
            state.now_covariances,
            state.now_normterms,
        )

        state = state._replace(
            now_means=new_means,
            now_covariances=new_covs,
            now_normterms=new_nts,
        )

        ci = elnum // cov_up
        do_up = (current_iter + 1) % gamma == 0

        def _do_updates(s):
            proc_keys = jax.vmap(lambda j: jax.random.fold_in(rng_key, j))(
                jnp.arange(n_proc)
            )

            def _beta_oas_slice(
                points_j,
                ld_j,
                log_wdeno_j,
                nj,
                mean_val,
                cov_val,
                nt_val,
                init_cov_val,
                inv_covariances_j,
                alive_j,
                rng_key_j,
            ):
                def _fn(_):
                    vm = idx < nj
                    valid = vm & jnp.isfinite(ld_j) & jnp.isfinite(log_wdeno_j)
                    logits = jnp.where(valid, ld_j - new_norm - log_wdeno_j, -jnp.inf)
                    log_norm = jax.scipy.special.logsumexp(logits)
                    n_valid = jnp.sum(vm.astype(jnp.int32))
                    fallback = vm.astype(ld_j.dtype) / jnp.maximum(n_valid, 1)
                    probs = jnp.where(
                        jnp.isfinite(log_norm), jnp.exp(logits - log_norm), fallback
                    )

                    def _apply_beta_fn(cv):
                        return _apply_beta_correction(
                            cv,
                            points_j,
                            mean_val,
                            probs,
                            state.eye_ndim,
                            rng_key_j,
                        )

                    cov_out = lax.cond(
                        state.boundary_limiting & state.use_beta,
                        _apply_beta_fn,
                        lambda cv: cv,
                        cov_val,
                    )

                    n_samples = jnp.sum(vm.astype(jnp.int32))
                    cov_out, _ = _oracle_approximating_shrinkage(
                        cov_out, n_samples, state.eye_ndim
                    )

                    sign2, log_det2 = jnp.linalg.slogdet(cov_out)
                    cov_has_nan2 = jnp.any(jnp.isnan(cov_out))
                    cov_bad2 = (
                        (sign2 <= 0)
                        | (log_det2 < MIN_LOG_DET_COV)
                        | cov_has_nan2
                        | ~jnp.isfinite(log_det2)
                    )
                    cov_out = jnp.where(cov_bad2, init_cov_val, cov_out)
                    log_det2 = jnp.where(
                        cov_bad2, jnp.linalg.slogdet(init_cov_val)[1], log_det2
                    )
                    nt2 = jnp.exp(-0.5 * log_det2) / jnp.sqrt((2 * jnp.pi) ** ndim)
                    return cov_out, nt2, jnp.linalg.inv(cov_out)

                def _skip(_):
                    cov_idx = nj // cov_up
                    return cov_val, nt_val, inv_covariances_j[cov_idx]

                return lax.cond(alive_j, _fn, _skip, None)

            covs_final, nts_final, inv_covs_new = jax.vmap(_beta_oas_slice)(
                s.points,
                s.log_densities,
                s.log_wdeno,
                elnum,
                s.now_means,
                s.now_covariances,
                s.now_normterms,
                old_covs,
                s.inv_covariances,
                s.alive,
                proc_keys,
            )

            return s._replace(
                now_covariances=covs_final,
                now_normterms=nts_final,
                inv_covariances=s.inv_covariances.at[jnp.arange(n_proc), ci].set(
                    inv_covs_new
                ),
                gaussian_normterms=s.gaussian_normterms.at[jnp.arange(n_proc), ci].set(
                    nts_final
                ),
            )

        state = lax.cond(do_up, _do_updates, lambda s: s, state)

        # ---- Step 4: Generate new points -------------------------------------------
        def _gen_slice(
            points_j,
            log_densities_j,
            means_j,
            log_wdeno_j,
            call_num_j,
            proposalcoeff_j,
            max_logden_j,
            now_means_j,
            now_covariances_j,
            alive_j,
            nj,
            rng_key_j,
        ):
            i1 = nj
            vm = idx < nj
            is_active = alive_j & (nj < max_samples - 1)
            i1_safe = jnp.where(is_active, i1, 0)

            def _fn(_):
                mean = now_means_j
                cov = now_covariances_j
                pts = points_j
                lds = log_densities_j
                log_wds = log_wdeno_j

                cov_jittered = cov + state.eye_ndim * state.cov_jitter
                logits = jnp.where(
                    vm & jnp.isfinite(log_wds) & jnp.isfinite(lds),
                    lds - new_norm - log_wds,
                    -jnp.inf,
                )
                has_valid_logits = jnp.any(jnp.isfinite(logits))
                sample_key, mean_key = jax.random.split(rng_key_j)

                if _hmc_mode:
                    # HMC proposal — replaces Gaussian random-walk with leapfrog integration.
                    # Gradient-guided exploration can escape the narrow-covariance trap
                    # that limits RMH proposals in high dimensions.
                    def _draw_hmc(_):
                        # Select starting point from weighted samples (or process mean)
                        start_point = lax.cond(
                            (nj > 0) & has_valid_logits,
                            lambda _: pts[jax.random.categorical(mean_key, logits)],
                            lambda _: mean,
                            None,
                        )
                        ndim_h = start_point.shape[0]
                        p0 = jax.random.normal(sample_key, (ndim_h,))

                        # Use value_and_grad for all gradient evaluations — each call
                        # counts as one function evaluation (forward pass of logdensity).
                        valgrad_fn = jax.value_and_grad(logdensity_fn)
                        ld0, g0 = valgrad_fn(start_point)  # 1 eval
                        H0 = -ld0 + 0.5 * jnp.dot(p0, p0)

                        # Initial half-step momentum
                        p = p0 + 0.5 * _hmc_step_size * g0
                        q = start_point

                        def leapfrog_step(carry, _):
                            q, p = carry
                            q_new = q + _hmc_step_size * p
                            q = jnp.where(
                                state.boundary_limiting,
                                jnp.clip(q_new, 0.0, 1.0),
                                q_new,
                            )
                            ld, g = valgrad_fn(q)  # 1 eval per step
                            p = p + _hmc_step_size * g  # full-step momentum
                            return (q, p), (ld, g)

                        (q_L, p_L), (ld_trace, g_trace) = lax.scan(
                            leapfrog_step,
                            (q, p),
                            None,
                            length=_hmc_num_steps,
                        )
                        # Correct final momentum: undo the last half of the full-step gradient
                        p_L = p_L - 0.5 * _hmc_step_size * g_trace[-1]

                        # Metropolis-Hastings accept/reject via Hamiltonian
                        ld_L = ld_trace[-1]
                        H_L = -ld_L + 0.5 * jnp.dot(p_L, p_L)
                        dH = H_L - H0
                        accept = jnp.isfinite(dH) & (
                            jnp.log(jax.random.uniform(mean_key)) < -dH
                        )
                        new_point = jnp.where(accept, q_L, start_point)
                        new_ld = jnp.where(accept, ld_L, ld0)
                        calls_made = jnp.asarray(
                            1 + _hmc_num_steps, dtype=start_point.dtype
                        )
                        return (
                            new_point,
                            start_point,
                            new_ld,
                            calls_made,
                            jnp.maximum(max_logden_j, new_ld),
                            i1 + 1,
                            jnp.array(1.0),
                        )

                    return _draw_hmc(None)

                # Original Gaussian random-walk proposal (HMC disabled)
                def _draw_one(_):
                    gaussian_mean = lax.cond(
                        (nj > 0) & has_valid_logits,
                        lambda _: pts[jax.random.categorical(mean_key, logits)],
                        lambda _: mean,
                        None,
                    )
                    new_point = jax.random.multivariate_normal(
                        sample_key, gaussian_mean, cov_jittered
                    )
                    new_ld = logdensity_fn(new_point)
                    return (
                        new_point,
                        gaussian_mean,
                        new_ld,
                        jnp.array(1.0),
                        jnp.maximum(max_logden_j, new_ld),
                        i1 + 1,
                        jnp.array(1.0),
                    )

                def _draw_with_rejection(_):
                    _BATCH = 8

                    def _try_batch(attempt):
                        batch_key = jax.random.fold_in(sample_key, attempt)
                        batch_keys = jax.random.split(batch_key, _BATCH)
                        mean_ids = jax.vmap(
                            lambda k: jax.random.categorical(k, logits)
                        )(batch_keys)
                        gaussian_means = pts[mean_ids]
                        trial_points = gaussian_means + jax.random.multivariate_normal(
                            jax.random.fold_in(batch_key, 1),
                            jnp.zeros_like(gaussian_means[0]),
                            cov_jittered,
                            shape=(_BATCH,),
                        )
                        in_bounds = jnp.all(
                            (trial_points >= 0.0) & (trial_points <= 1.0), axis=1
                        )
                        found = jnp.any(in_bounds)
                        valid_idx = jnp.where(
                            found, jnp.argmax(in_bounds.astype(jnp.int32)), 0
                        )
                        return (
                            found,
                            trial_points[valid_idx],
                            gaussian_means[valid_idx],
                            (jnp.where(found, valid_idx, 0) + 1).astype(
                                trial_points.dtype
                            ),
                        )

                    def _cond(carry):
                        attempt, found = carry[0], carry[1]
                        return ~found & (attempt < _trail_size)

                    def _body(carry):
                        attempt = carry[0]
                        found, pt, gm, calls = _try_batch(attempt)
                        return (attempt + _BATCH, found, pt, gm, calls)

                    init_found, init_pt, init_gm, init_calls = _try_batch(jnp.int32(0))
                    init = (jnp.int32(_BATCH), init_found, init_pt, init_gm, init_calls)
                    _, found, new_point, gaussian_mean, calls_made = lax.while_loop(
                        lambda c: _cond((c[0], c[1])),
                        _body,
                        init,
                    )

                    new_ld = lax.cond(
                        found,
                        lambda _: logdensity_fn(new_point),
                        lambda _: -jnp.inf,
                        None,
                    )
                    return (
                        new_point,
                        gaussian_mean,
                        new_ld,
                        calls_made,
                        jnp.maximum(max_logden_j, new_ld),
                        i1 + 1,
                        jnp.array(1.0),
                    )

                return lax.cond(
                    state.boundary_limiting,
                    _draw_with_rejection,
                    _draw_one,
                    None,
                )

            def _skip(_):
                return (
                    points_j[i1_safe],
                    means_j[i1_safe],
                    log_densities_j[i1_safe],
                    call_num_j[i1_safe],
                    max_logden_j,
                    i1,
                    proposalcoeff_j[i1_safe],
                )

            return lax.cond(is_active, _fn, _skip, None)

        def _gen_idx(j):
            return _gen_slice(
                state.points[j],
                state.log_densities[j],
                state.means[j],
                state.log_wdeno[j],
                state.call_num[j],
                state.proposalcoeff[j],
                state.max_logden[j],
                state.now_means[j],
                state.now_covariances[j],
                alive[j],
                elnum[j],
                jax.random.fold_in(rng_key, j),
            )

        active = alive & (elnum < max_samples - 1)
        active_idx = jnp.nonzero(active, size=n_proc, fill_value=0)[0]
        active_count = jnp.sum(active.astype(jnp.int32))
        skip_idx = jnp.where(active, elnum, jnp.zeros_like(elnum))

        gather_idx = skip_idx[:, None]
        new_pts = jnp.take_along_axis(state.points, gather_idx[..., None], axis=1)[
            :, 0, :
        ]
        new_means = jnp.take_along_axis(state.means, gather_idx[..., None], axis=1)[
            :, 0, :
        ]
        new_lds = jnp.take_along_axis(state.log_densities, gather_idx, axis=1)[:, 0]
        new_calls = jnp.take_along_axis(state.call_num, gather_idx, axis=1)[:, 0]
        new_max_lds = state.max_logden
        new_elnums = elnum
        new_coeffs = jnp.take_along_axis(state.proposalcoeff, gather_idx, axis=1)[:, 0]

        def _gen_body(i, carry):
            pts, means_out, lds, calls, max_lds, elnums_out, coeffs = carry
            j = active_idx[i]
            pt, mean_out, ld, call, max_ld, elnum_out, coeff = _gen_idx(j)
            return (
                pts.at[j].set(pt),
                means_out.at[j].set(mean_out),
                lds.at[j].set(ld),
                calls.at[j].set(call),
                max_lds.at[j].set(max_ld),
                elnums_out.at[j].set(elnum_out),
                coeffs.at[j].set(coeff),
            )

        (
            new_pts,
            new_means,
            new_lds,
            new_calls,
            new_max_lds,
            new_elnums,
            new_coeffs,
        ) = lax.fori_loop(
            0,
            active_count,
            _gen_body,
            (
                new_pts,
                new_means,
                new_lds,
                new_calls,
                new_max_lds,
                new_elnums,
                new_coeffs,
            ),
        )

        write_idx = jnp.where(active, elnum, jnp.zeros_like(elnum))
        active_write_idx = write_idx[active_idx]
        active_pts = new_pts[active_idx]
        active_means = new_means[active_idx]
        active_lds = new_lds[active_idx]
        active_calls = new_calls[active_idx]
        active_coeffs = new_coeffs[active_idx]
        state = state._replace(
            points=state.points.at[active_idx, active_write_idx].set(active_pts),
            log_densities=state.log_densities.at[active_idx, active_write_idx].set(
                active_lds
            ),
            means=state.means.at[active_idx, active_write_idx].set(active_means),
            call_num=state.call_num.at[active_idx, active_write_idx].set(active_calls),
            proposalcoeff=state.proposalcoeff.at[active_idx, active_write_idx].set(
                active_coeffs
            ),
            element_num=new_elnums,
            max_logden=new_max_lds,
        )

        # ---- Step 5: Estimate evidence (periodic, matching original parismc) -----
        # Original computes evidence only every STABILITY_CHECK_INTERVAL (1000) or
        # print_iter (default 100) iterations.  Computing it every iteration adds
        # unnecessary O(n_seed × alpha) work that dominates per-step runtime.
        _EVIDENCE_INTERVAL = 10

        def _do_evidence(s):
            (
                logZ,
                dlogZ,
                _,
                logZ_sum,
                Nsum,
                proposal_window,
                alive_count,
            ) = _estimate_log_evidence(s, _evidence_fraction)
            logZ_all_val = _estimate_log_evidence_all_samples(s)
            return (
                logZ,
                dlogZ,
                logZ_all_val,
                logZ_sum,
                Nsum,
                proposal_window,
                alive_count,
            )

        def _skip_evidence(s):
            zero = jnp.asarray(0.0)
            last_reported_logZ = s.logZ_history[
                (s.logZ_history_idx - 1) % s.tail_length
            ]
            return (
                last_reported_logZ,
                zero,
                s.last_logZ_all,
                zero,
                zero,
                jnp.asarray(0),
                jnp.asarray(0),
            )

        do_evidence = (current_iter % _EVIDENCE_INTERVAL) == 0
        logZ, dlogZ, logZ_all, logZ_sum, Nsum, proposal_window, alive_count = lax.cond(
            do_evidence,
            _do_evidence,
            _skip_evidence,
            state,
        )

        # ---- Step 6: Bookkeeping --------------------------------------------------
        cur_max = jnp.max(state.max_logden)
        merged = jnp.any(~state.alive & prev_alive)
        total_evals = state.total_evals + jnp.sum(
            jnp.where(active, new_calls, 0.0)
        ).astype(state.total_evals.dtype)
        state = state._replace(
            current_iter=current_iter + 1,
            total_evals=total_evals,
            loglike_normalization=new_norm,
            # Only update the dlogZ reference point every 100 iterations.
            # With _EVIDENCE_INTERVAL=1, updating every iteration would make the
            # 100-iteration gap check in _estimate_log_evidence never pass,
            # keeping dlogZ permanently suppressed to zero.
            last_logZ=jnp.where(
                do_evidence
                & (current_iter - state.last_logZ_iter >= 100)
                & jnp.isfinite(logZ),
                logZ,
                state.last_logZ,
            ),
            last_logZ_all=jnp.where(
                do_evidence & jnp.isfinite(logZ_all), logZ_all, state.last_logZ_all
            ),
            last_logZ_iter=jnp.where(
                do_evidence & (current_iter - state.last_logZ_iter >= 100),
                current_iter,
                state.last_logZ_iter,
            ),
            last_dlogZ=jnp.where(
                do_evidence & (current_iter - state.last_logZ_iter >= 100),
                dlogZ,
                jnp.asarray(0.0),
            ),
            last_max_ld=jnp.maximum(cur_max, state.last_max_ld),
            max_ld_stable_count=(cur_max <= state.last_max_ld).astype(jnp.int32)
            * (state.max_ld_stable_count + 1),
            # Retain the latest computed estimate between periodic evidence
            # updates so ``info.logZ`` is always usable by a standard loop.
            logZ_history=state.logZ_history.at[state.logZ_history_idx].set(
                logZ,
            ),
            logZ_history_idx=(state.logZ_history_idx + 1) % state.tail_length,
        )

        return state, ParisMCInfo(
            logZ,
            dlogZ,
            state.n_proc,
            state.total_evals,
            cur_max,
            merged,
            logZ_all,
            logZ_sum,
            Nsum,
            proposal_window,
            alive_count,
            state.loglike_normalization,
        )

    def kernel(rng_key, state, logdensity_fn):
        if _num_inner_steps > 1:
            keys = jax.random.split(rng_key, _num_inner_steps)
            state, infos = jax.lax.scan(
                lambda s, k: _step_fn(k, s, logdensity_fn),
                state,
                keys,
            )
            return state, infos
        return _step_fn(rng_key, state, logdensity_fn)

    return kernel


# ---------------------------------------------------------------------------
# Top-level API
# ---------------------------------------------------------------------------


def as_top_level_api(
    logdensity_fn: Callable,
    *,
    n_seed: int = 10,
    max_iterations: int = 10000,
    gamma: int = 100,
    alpha: int = 200,
    trail_size: int = 512,
    boundary_limiting: bool = True,
    use_beta: bool = True,
    integral_num: int = 5000,
    cov_jitter: float = 1e-10,
    merge_confidence: float = 0.999,
    init_cov_scale: float = 0.01,
    lhs_num: int = 4000,
    seed_selection: str = "diversity",
    merge_dist: float | None = None,
    num_inner_steps: int = 1,
    use_kl_merge: bool = False,
    use_js_merge: bool = False,
    hmc_step_size: float = 0.0,
    hmc_num_steps: int = 10,
    external_seed_points: Array | None = None,
    external_seed_logdensities: Array | None = None,
    external_seed_covariances: Array | None = None,
    external_seed_cluster_ids: Array | None = None,
    merge_warmup_steps: int = 0,
    merge_interval: int = 1,
    evidence_fraction: float = 0.25,
    merge_strategy: str = "distance",
) -> SamplingAlgorithm:
    """Create a ParisMC sampling algorithm.

    Parameters
    ----------
    logdensity_fn: log-density of the target.
    n_seed: number of parallel processes.
    max_iterations: maximum iterations.
    gamma: covariance update frequency.
    alpha: sliding window size for importance weighting.
    trail_size: max proposal attempts per iteration.
    boundary_limiting: clip to [0, 1]^d.
    use_beta: apply beta boundary correction.
    integral_num: MC samples for beta estimation.
    cov_jitter: diagonal jitter for covariance stability.
    merge_confidence:
        Confidence level used to derive the merge-distance threshold.
        **Higher values produce a larger merge radius and therefore MORE
        aggressive merging** (fewer surviving processes).  The threshold is
        ``sqrt(chi2_ppf(merge_confidence, ndim))``.  When *merge_confidence*
        is near 1.0 the radius spans several posterior standard deviations,
        so more processes are absorbed.  For conservative merging use lower
        values such as 0.9 or 0.95.
    init_cov_scale: initial covariance scale.
    lhs_num: number of LHS candidates for seed point selection.
    seed_selection:
        ``"diversity"`` (JAX-native) or ``"top_density"`` (original-parismc
        compatible).
    merge_dist:
        Raw Mahalanobis merge threshold.  ``None`` (default) derives from
        *merge_confidence*; set to ``4.0`` for original-parismc compatibility.
    use_kl_merge:
        If ``True``, use the symmetric KL divergence between Gaussian
        proposals as the merge criterion instead of Mahalanobis distance.
    use_js_merge:
        If ``True``, use an unscented approximation of the symmetric
        Jensen-Shannon divergence as the merge criterion instead of
        Mahalanobis distance.
    external_seed_covariances:
        Optional per-seed initial proposal covariances, shape
        ``(n_seed, ndim, ndim)``.  When provided, replaces scalar init_cov.
    external_seed_cluster_ids:
        Optional cluster IDs from stable initialization, shape ``(n_seed,)``.
    merge_warmup_steps:
        Number of initial iterations where merging between different seed
        clusters is blocked. Default seeds each form a separate cluster, so
        this delays all merging unless explicit cluster IDs group seeds.
        Set to ``0`` (default) to permit the original merge rule immediately.
    merge_interval:
        Run merge detection every this many iterations after warmup. Set to
        ``1`` (default) to check every iteration.
    evidence_fraction:
        Fraction of each active history used by the evidence estimator. The
        BlackJAX default is ``0.25``; use ``0.5`` for original compatibility.
    merge_strategy:
        ``"distance"`` keeps the BlackJAX default merge family (including the
        optional KL/JS criteria). ``"single"`` enables the original
        cross-proposal weight rule without copying its invalid-sample bug.

    Returns
    -------
    A ``SamplingAlgorithm``.
    """
    kernel = build_kernel(
        trail_size,
        num_inner_steps,
        alpha,
        use_kl_merge,
        use_js_merge,
        merge_interval,
        evidence_fraction,
        merge_strategy,
        hmc_step_size,
        hmc_num_steps,
    )

    def init_fn(position, rng_key):
        return init(
            position,
            logdensity_fn,
            rng_key,
            n_seed=n_seed,
            # The initial seed occupies history slot zero and the kernel keeps
            # one sentinel slot when deciding whether a process can continue.
            # Reserve both so ``max_iterations`` remains the number of
            # permitted calls to ``step`` at the public API boundary.
            max_iterations=max_iterations + 2,
            gamma=gamma,
            alpha=alpha,
            trail_size=trail_size,
            boundary_limiting=boundary_limiting,
            use_beta=use_beta,
            integral_num=integral_num,
            cov_jitter=cov_jitter,
            merge_confidence=merge_confidence,
            init_cov_scale=init_cov_scale,
            lhs_num=lhs_num,
            seed_selection=seed_selection,
            merge_dist=merge_dist,
            use_js_merge=use_js_merge,
            external_seed_points=external_seed_points,
            external_seed_logdensities=external_seed_logdensities,
            external_seed_covariances=external_seed_covariances,
            external_seed_cluster_ids=external_seed_cluster_ids,
            merge_warmup_steps=merge_warmup_steps,
            merge_interval=merge_interval,
        )

    return SamplingAlgorithm(
        init_fn, lambda rng_key, state: kernel(rng_key, state, logdensity_fn)
    )
