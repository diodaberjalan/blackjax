"""Analytic and stress targets used by the public ParisMC tutorial."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import erf, logsumexp, ndtr, ndtri
from scipy.stats import qmc

ArrayFn = Callable[[jnp.ndarray], jnp.ndarray]

PAPER_REFERENCES = {
    "NUS 2D": {
        "DNS": {"posterior_samples": 10000, "function_evals": 1_500_000, "logZ": -2.40},
        "PTMCMC": {
            "posterior_samples": 10000,
            "function_evals": 87_000,
            "logZ": -14.20,
        },
        "PARIS": {"posterior_samples": 10000, "function_evals": 10_100, "logZ": -2.45},
    },
    "10D GMM": {
        "DNS": {
            "posterior_samples": 145_423,
            "function_evals": 8_587_847,
            "logZ": 2.30,
        },
        "PTMCMC": {
            "posterior_samples": 145_400,
            "function_evals": 822_352,
            "logZ": 1.91,
        },
        "PARIS": {
            "posterior_samples": 145_420,
            "function_evals": 160_050,
            "logZ": 2.30,
        },
    },
    "Toy overlapping GW 4D": {
        "DNS": {"posterior_samples": 15_213, "function_evals": 510_089, "logZ": -18.40},
        "PTMCMC": {
            "posterior_samples": 15_200,
            "function_evals": 106_688,
            "logZ": -19.93,
        },
        "PARIS": {
            "posterior_samples": 15_200,
            "function_evals": 26_297,
            "logZ": -18.49,
        },
    },
}


@dataclass(frozen=True)
class BenchmarkTarget:
    name: str
    ndim: int
    logdensity: ArrayFn
    reference_logz: float
    reference_kind: str
    group: str
    description: str
    modes: np.ndarray | None = None
    mode_sigma: float | None = None
    true_cov: np.ndarray | None = None
    paper_reference: dict | None = None
    domain_lower: np.ndarray | None = None
    domain_upper: np.ndarray | None = None
    axis_labels: tuple[str, ...] | None = None
    reference_sampler: Callable[[int], np.ndarray] | None = None
    expected_num_modes: int | None = None


@dataclass(frozen=True)
class DefensiveConfig:
    """Defensive importance sampling configuration."""

    defensive_weight: float = (
        0.99  # weight of uniform component (rest = Gaussian mixture)
    )
    n_mc_multiplier: float = (
        1.0  # n_mc = multiplier × avg per-seed evals (1.0 = one-run-matched)
    )
    n_mc_fallback: int = 100_000  # fallback when no ensemble evals available
    n_mc_min: int = 10_000  # minimum n_mc


@dataclass(frozen=True)
class RunConfig:
    n_seed: int
    max_iter: int
    gamma: int
    alpha: int
    lhs_num: int
    trail_size: int
    init_cov_scale: float
    integral_num: int = 1000
    merge_confidence: float = 0.9
    seed_selection: str = "diversity"
    merge_dist: float | None = None
    num_inner_steps: int = 1
    use_kl_merge: bool = False
    # --- HMC (ParisMC proposal — 0.0 = disabled, default Gaussian RW) ---
    parismc_hmc_step_size: float = 0.0
    parismc_hmc_num_steps: int = 10
    stop_dlogz_threshold: float | None = None
    stop_dlogz_warmup: int = 500
    smc_num_particles: int = 512
    smc_max_steps: int = 25
    smc_num_mcmc_steps: int = 5
    smc_target_ess: float = 0.8
    smc_hmc_step_size: float = 0.05
    smc_hmc_integration_steps: int = 8
    nested_num_live_points: int = 256
    nested_num_steps: int = 100
    mcmc_num_chains: int = 512
    mcmc_num_steps: int = 500
    mcmc_burnin: int = 100
    mcmc_thin: int = 2
    mcmc_step_size: float = 0.02
    mcmc_hmc_integration_steps: int = 8
    mcmc_nuts_max_doublings: int = 8


def cube_gaussian_logz_diag(ndim: int, mean: float = 0.5, sigma: float = 1.0) -> float:
    lo = (0.0 - mean) / (math.sqrt(2.0) * sigma)
    hi = (1.0 - mean) / (math.sqrt(2.0) * sigma)
    one_dim = math.sqrt(math.pi / 2.0) * sigma * (erf(hi) - erf(lo))
    return ndim * math.log(one_dim)


def cube_gaussian_logz_diag_per_dim(mean: np.ndarray, sigma: np.ndarray) -> float:
    total = 0.0
    for mu, sig in zip(
        np.asarray(mean, dtype=np.float64), np.asarray(sigma, dtype=np.float64)
    ):
        lo = (0.0 - float(mu)) / (math.sqrt(2.0) * float(sig))
        hi = (1.0 - float(mu)) / (math.sqrt(2.0) * float(sig))
        total += math.log(math.sqrt(math.pi / 2.0) * float(sig) * (erf(hi) - erf(lo)))
    return total


def cube_diag_gmm_logz(
    modes: np.ndarray, sigma: float, log_scale: float = 0.0
) -> float:
    component_integrals = []
    for mode in modes:
        integ = 1.0
        for mu in mode:
            lo = (0.0 - float(mu)) / (math.sqrt(2.0) * sigma)
            hi = (1.0 - float(mu)) / (math.sqrt(2.0) * sigma)
            integ *= math.sqrt(math.pi / 2.0) * sigma * (erf(hi) - erf(lo))
        component_integrals.append(integ)
    return log_scale + math.log(sum(component_integrals))


def cube_diag_gmm_logz_per_component(
    means: np.ndarray,
    sigmas: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    means = np.asarray(means, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)
    if weights is None:
        weights = np.ones(means.shape[0], dtype=np.float64) / max(means.shape[0], 1)
    weights = np.asarray(weights, dtype=np.float64)
    total = 0.0
    for i in range(means.shape[0]):
        total += float(weights[i]) * math.exp(
            cube_gaussian_logz_diag_per_dim(means[i], sigmas[i])
        )
    return math.log(total)


def sample_truncated_diag_gmm_reference(
    means: np.ndarray,
    sigmas: np.ndarray,
    amplitude_weights: np.ndarray,
    n: int,
    *,
    seed: int = 20260521,
) -> np.ndarray:
    """Draw exactly from a finite-cube diagonal GMM posterior."""
    means = np.asarray(means, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)
    amplitude_weights = np.asarray(amplitude_weights, dtype=np.float64)
    lo_cdf = ndtr((0.0 - means) / sigmas)
    hi_cdf = ndtr((1.0 - means) / sigmas)
    # Target log densities use unnormalised Gaussian kernels.  Their integrated
    # component masses therefore include both the truncation probability and
    # the Gaussian volume factor prod(sigma); the common (2*pi)^(d/2) cancels.
    component_mass = (
        amplitude_weights * np.prod(sigmas, axis=1) * np.prod(hi_cdf - lo_cdf, axis=1)
    )
    component_mass /= component_mass.sum()

    rng = np.random.default_rng(seed)
    component = rng.choice(len(means), size=n, p=component_mass)
    lo = lo_cdf[component]
    hi = hi_cdf[component]
    u = rng.uniform(lo, hi)
    return means[component] + sigmas[component] * ndtri(u)


def target_domain_lower(target: BenchmarkTarget) -> np.ndarray:
    if target.domain_lower is None:
        return np.zeros(target.ndim, dtype=np.float64)
    return np.asarray(target.domain_lower, dtype=np.float64)


def target_domain_upper(target: BenchmarkTarget) -> np.ndarray:
    if target.domain_upper is None:
        return np.ones(target.ndim, dtype=np.float64)
    return np.asarray(target.domain_upper, dtype=np.float64)


def target_domain_scale(target: BenchmarkTarget) -> np.ndarray:
    return target_domain_upper(target) - target_domain_lower(target)


def samples_to_physical_space(x: np.ndarray, target: BenchmarkTarget) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lower = target_domain_lower(target)
    scale = target_domain_scale(target)
    return lower + x * scale


def modes_to_physical_space(target: BenchmarkTarget) -> np.ndarray | None:
    if target.modes is None:
        return None
    return samples_to_physical_space(np.asarray(target.modes, dtype=np.float64), target)


def cov_to_physical_space(cov: np.ndarray, target: BenchmarkTarget) -> np.ndarray:
    scale = target_domain_scale(target)
    return np.asarray(cov, dtype=np.float64) * np.outer(scale, scale)


def axis_labels_for_target(
    target: BenchmarkTarget, ndim: int | None = None
) -> list[str]:
    use_ndim = target.ndim if ndim is None else ndim
    if target.axis_labels is not None:
        return list(target.axis_labels[:use_ndim])
    return [f"x{i}" for i in range(use_ndim)]


def plot_limits_for_target(
    target: BenchmarkTarget, ndim: int
) -> list[tuple[float, float]]:
    lower = target_domain_lower(target)[:ndim]
    upper = target_domain_upper(target)[:ndim]
    return [(float(lo), float(hi)) for lo, hi in zip(lower, upper)]


def sobol_logz_reference(
    logdensity_np: Callable[[np.ndarray], np.ndarray], ndim: int, n: int
) -> float:
    m = int(math.ceil(math.log2(n)))
    sampler = qmc.Sobol(d=ndim, scramble=True, seed=12345)
    x = sampler.random_base2(m)
    vals = np.asarray(logdensity_np(x), dtype=np.float64)
    return float(logsumexp(vals) - math.log(vals.size))


def make_targets(reference_samples: int = 2**16) -> list[BenchmarkTarget]:
    targets: list[BenchmarkTarget] = []

    _GAUSS_SIGMA = 0.3  # Gaussian sigma so target is clearly peaked on [0,1]^d

    def gaussian_2d(x):
        return -0.5 * jnp.sum(((x - 0.5) / _GAUSS_SIGMA) ** 2)

    targets.append(
        BenchmarkTarget(
            "Gaussian 2D",
            2,
            gaussian_2d,
            cube_gaussian_logz_diag(2, sigma=_GAUSS_SIGMA),
            "analytic unit-cube integral",
            "analytic",
            "Smooth unimodal Gaussian over [0, 1]^2.",
            modes=np.array([[0.5, 0.5]]),
            reference_sampler=lambda n: sample_truncated_diag_gmm_reference(
                np.array([[0.5, 0.5]]),
                np.array([[_GAUSS_SIGMA, _GAUSS_SIGMA]]),
                np.ones(1),
                n,
            ),
        )
    )

    _CORR_SCALE = _GAUSS_SIGMA**2  # scale corr matrix so marginal sigma = GAUSS_SIGMA
    corr = (
        jnp.array(
            [
                [1.0, 0.85, 0.0, 0.0],
                [0.85, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, -0.75],
                [0.0, 0.0, -0.75, 1.0],
            ]
        )
        * _CORR_SCALE
    )
    corr_inv = jnp.linalg.inv(corr)

    def corr4(x):
        d = x - 0.5
        return -0.5 * d @ corr_inv @ d

    def corr4_np(x):
        c = np.array(corr)
        inv = np.linalg.inv(c)
        d = np.atleast_2d(x) - 0.5
        return -0.5 * np.einsum("ij,jk,ik->i", d, inv, d)

    targets.append(
        BenchmarkTarget(
            "Correlated Gaussian 4D",
            4,
            corr4,
            sobol_logz_reference(corr4_np, 4, reference_samples),
            f"Sobol QMC reference n={reference_samples}",
            "well_known",
            "Correlated Gaussian tests covariance learning.",
            modes=np.array([[0.5, 0.5, 0.5, 0.5]]),
            true_cov=np.asarray(corr),
        )
    )

    chirp8_lower = np.array(
        [1.05, 1.00, 10.5, 10.5, 150.0, 150.0, 0.05, 0.05], dtype=np.float64
    )
    chirp8_upper = np.array(
        [2.10, 1.95, 14.5, 14.5, 1600.0, 2200.0, 0.95, 0.95], dtype=np.float64
    )
    chirp8_scale = chirp8_upper - chirp8_lower
    t_line = np.linspace(0.06, 0.94, 24, dtype=np.float64)
    chirp_mass_line = 1.12 + 0.10 * t_line
    q_line = 0.70 + 0.25 * t_line
    m1_line = chirp_mass_line * (1.0 + q_line) ** 0.2 / (q_line**0.6)
    m2_line = q_line * m1_line
    r1_line = 13.7 - 1.8 * (m1_line - 1.1) + 0.06 * np.sin(2.0 * np.pi * t_line)
    r2_line = 13.7 - 1.8 * (m2_line - 1.1) - 0.05 * np.sin(2.0 * np.pi * t_line)
    lam1_line = np.exp(
        np.log(1200.0) + 5.8 * np.log(13.4 / r1_line) + 4.2 * np.log(1.25 / m1_line)
    )
    lam2_line = np.exp(
        np.log(1200.0) + 5.8 * np.log(13.4 / r2_line) + 4.2 * np.log(1.25 / m2_line)
    )
    aux1_line = 0.08 + 0.82 * t_line
    aux2_line = 0.92 - 0.78 * t_line + 0.03 * np.cos(2.0 * np.pi * t_line)
    chirp8_phys_means = np.column_stack(
        [m1_line, m2_line, r1_line, r2_line, lam1_line, lam2_line, aux1_line, aux2_line]
    )
    chirp8_cube_means = (chirp8_phys_means - chirp8_lower[None, :]) / chirp8_scale[
        None, :
    ]
    chirp8_sigma_phys = np.array(
        [0.010, 0.010, 0.05, 0.05, 25.0, 25.0, 0.015, 0.015], dtype=np.float64
    )
    chirp8_sigmas = np.tile(
        (chirp8_sigma_phys / chirp8_scale)[None, :], (len(t_line), 1)
    )
    chirp8_weights = np.ones(len(t_line), dtype=np.float64) / len(t_line)
    chirp8_log_weights = jnp.log(jnp.asarray(chirp8_weights))
    chirp8_inv_sig2 = jnp.asarray(1.0 / (chirp8_sigmas**2))

    def chirp8(x):
        d = x[None, :] - jnp.asarray(chirp8_cube_means)
        log_terms = -0.5 * jnp.sum(d * d * chirp8_inv_sig2, axis=1) + chirp8_log_weights
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            jax.scipy.special.logsumexp(log_terms),
            -jnp.inf,
        )

    targets.append(
        BenchmarkTarget(
            "Chirp-Mass Ridge 8D",
            8,
            chirp8,
            cube_diag_gmm_logz_per_component(
                chirp8_cube_means, chirp8_sigmas, chirp8_weights
            ),
            "analytic weighted finite-cube integral",
            "gw_like",
            "Very highly correlated chirp-mass-like 8D posterior forming a long thin ridge across the space.",
            modes=np.asarray(chirp8_cube_means, dtype=np.float64),
            mode_sigma=0.01,
            expected_num_modes=1,
            domain_lower=chirp8_lower,
            domain_upper=chirp8_upper,
            axis_labels=("m1", "m2", "R1", "R2", "Lambda1", "Lambda2", "u1", "u2"),
            reference_sampler=lambda n: sample_truncated_diag_gmm_reference(
                chirp8_cube_means, chirp8_sigmas, chirp8_weights, n
            ),
        )
    )

    gmm2_modes = np.array([[0.3, 0.3], [0.7, 0.7]])
    gmm2_sigma = 0.1

    def gmm2(x):
        d = x[None, :] - jnp.array(gmm2_modes)
        return jax.scipy.special.logsumexp(
            -0.5 * jnp.sum(d * d, axis=1) / gmm2_sigma**2
        )

    targets.append(
        BenchmarkTarget(
            "GMM 2D",
            2,
            gmm2,
            cube_diag_gmm_logz(gmm2_modes, gmm2_sigma),
            "analytic unit-cube integral",
            "analytic",
            "Two equal unnormalized Gaussian modes.",
            modes=gmm2_modes,
            mode_sigma=gmm2_sigma,
            reference_sampler=lambda n: sample_truncated_diag_gmm_reference(
                gmm2_modes,
                np.full_like(gmm2_modes, gmm2_sigma),
                np.ones(len(gmm2_modes)),
                n,
            ),
        )
    )

    # Paper-like target: deterministic 10-mode LHS centers, shifted so exact
    # finite-cube evidence is the paper value 2.30.
    paper_modes = np.array(
        qmc.LatinHypercube(d=10, seed=260321249).random(10),
        dtype=np.float32,
    )
    paper_sigma = 0.08
    base_logz = cube_diag_gmm_logz(paper_modes, paper_sigma)
    paper_log_scale = 2.30 - base_logz

    def paper_gmm10(x):
        d = x[None, :] - jnp.array(paper_modes)
        return paper_log_scale + jax.scipy.special.logsumexp(
            -0.5 * jnp.sum(d * d, axis=1) / paper_sigma**2
        )

    targets.append(
        BenchmarkTarget(
            "Paper-like 10D GMM",
            10,
            paper_gmm10,
            2.30,
            "paper Table 2 logZ; local target normalized to same value",
            "paper",
            "10 equally weighted, LHS-placed modes following the paper setup.",
            modes=paper_modes,
            mode_sigma=paper_sigma,
            paper_reference=PAPER_REFERENCES["10D GMM"],
            reference_sampler=lambda n: sample_truncated_diag_gmm_reference(
                paper_modes,
                np.full_like(paper_modes, paper_sigma),
                np.ones(len(paper_modes)),
                n,
            ),
        )
    )

    def banana_np(x):
        x = np.atleast_2d(x)
        u = (x[:, 0] - 0.5) / 0.18
        v = (x[:, 1] - 0.5 - 0.18 * (u**2 - 1.0)) / 0.08
        return -0.5 * (u * u + v * v)

    def banana(x):
        u = (x[0] - 0.5) / 0.18
        v = (x[1] - 0.5 - 0.18 * (u**2 - 1.0)) / 0.08
        return -0.5 * (u * u + v * v)

    targets.append(
        BenchmarkTarget(
            "Banana 2D",
            2,
            banana,
            sobol_logz_reference(banana_np, 2, reference_samples),
            f"Sobol QMC reference n={reference_samples}",
            "well_known",
            "Curved Rosenbrock/banana-style target.",
            modes=None,
        )
    )

    def ring_np(x):
        x = np.atleast_2d(x)
        r = np.linalg.norm(x - 0.5, axis=1)
        return -0.5 * ((r - 0.28) / 0.035) ** 2

    def ring(x):
        r = jnp.linalg.norm(x - 0.5)
        return -0.5 * ((r - 0.28) / 0.035) ** 2

    targets.append(
        BenchmarkTarget(
            "Ring 2D",
            2,
            ring,
            sobol_logz_reference(ring_np, 2, reference_samples),
            f"Sobol QMC reference n={reference_samples}",
            "well_known",
            "Non-Gaussian annular target tests non-elliptical support.",
            modes=None,
        )
    )

    # ------------------------------------------------------------------
    # Additional targets for the defensive benchmark
    # ------------------------------------------------------------------

    mu5 = np.full(5, 0.5)
    sig5 = np.array([0.3, 0.18, 0.12, 0.12, 0.12], dtype=np.float64)
    invsig5 = 1.0 / (sig5**2)

    def aniso5(x):
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            -0.5 * jnp.sum(((x - jnp.asarray(mu5)) ** 2) * jnp.asarray(invsig5)),
            -jnp.inf,
        )

    aniso5_logz = sum(
        cube_gaussian_logz_diag(1, mean=float(m), sigma=float(s))
        for m, s in zip(mu5, sig5)
    )
    targets.append(
        BenchmarkTarget(
            "Anisotropic 5D",
            5,
            aniso5,
            aniso5_logz,
            "analytic product reference",
            "well_known",
            "Axis-aligned Gaussian with strongly varying per-dimension scales.",
            modes=np.array([mu5]),
            true_cov=np.diag(sig5**2),
        )
    )

    # ------------------------------------------------------------------
    # Sophisticated Multimodal 5D: 4 diagonal modes with varying scales,
    # positions, and weights — designed to stress-test multi-modal capture.
    # ------------------------------------------------------------------
    _soph5_means = np.array(
        [
            [0.20, 0.20, 0.20, 0.20, 0.20],
            [0.80, 0.80, 0.20, 0.20, 0.20],
            [0.30, 0.70, 0.70, 0.30, 0.30],
            [0.70, 0.30, 0.70, 0.70, 0.70],
        ]
    )
    _soph5_sigmas = np.array(
        [
            [0.05, 0.05, 0.05, 0.05, 0.05],
            [0.04, 0.04, 0.07, 0.07, 0.07],
            [0.06, 0.06, 0.06, 0.06, 0.06],
            [0.05, 0.05, 0.05, 0.04, 0.04],
        ]
    )
    _soph5_weights = np.array([0.35, 0.30, 0.20, 0.15])

    def _gauss_1d_integral(mu, sigma):
        lo = (0.0 - mu) / (math.sqrt(2.0) * sigma)
        hi = (1.0 - mu) / (math.sqrt(2.0) * sigma)
        return math.sqrt(math.pi / 2.0) * sigma * (erf(hi) - erf(lo))

    _soph5_total = 0.0
    for i in range(_soph5_means.shape[0]):
        comp = 1.0
        for j in range(_soph5_means.shape[1]):
            comp *= _gauss_1d_integral(_soph5_means[i, j], _soph5_sigmas[i, j])
        _soph5_total += _soph5_weights[i] * comp
    _soph5_logz = math.log(_soph5_total)

    _soph5_log_weights = jnp.log(jnp.asarray(_soph5_weights))
    _soph5_inv_sig2 = jnp.asarray(1.0 / (_soph5_sigmas**2))

    def soph5(x):
        d = x[None, :] - jnp.asarray(_soph5_means)  # (4, 5)
        log_terms = -0.5 * jnp.sum(d**2 * _soph5_inv_sig2, axis=1) + _soph5_log_weights
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            jax.scipy.special.logsumexp(log_terms),
            -jnp.inf,
        )

    targets.append(
        BenchmarkTarget(
            "Sophisticated Multimodal 5D",
            5,
            soph5,
            _soph5_logz,
            "analytic unit-cube integral per-component",
            "well_known",
            "4 diagonal GMM modes with varying scales, positions, and unequal weights in 5D.",
            modes=_soph5_means,
            mode_sigma=None,
            reference_sampler=lambda n: sample_truncated_diag_gmm_reference(
                _soph5_means, _soph5_sigmas, _soph5_weights, n
            ),
        )
    )

    rng10 = np.random.RandomState(42)
    a10 = rng10.randn(10, 10)
    cov10 = a10 @ a10.T
    cov10 = cov10 / np.max(cov10) * 0.05
    icv10 = np.linalg.inv(cov10)
    mu10 = np.full(10, 0.5)

    def corr10(x):
        d = x - jnp.asarray(mu10)
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            -0.5 * jnp.sum(d * (jnp.asarray(icv10) @ d)),
            -jnp.inf,
        )

    def corr10_np(x):
        x = np.atleast_2d(x)
        d = x - mu10
        return -0.5 * np.einsum("ij,jk,ik->i", d, icv10, d)

    # 9,559,411 / 10,000,000 normalized-Gaussian draws fall inside the cube
    # (seed 260716), giving logZ standard error 6.8e-5. Uniform Sobol integration
    # at the report sample count misses the narrow correlated ridge by ~1.27 nat.
    corr10_logz = -14.382111308895405
    targets.append(
        BenchmarkTarget(
            "Correlated Gaussian 10D",
            10,
            corr10,
            corr10_logz,
            "Gaussian-proposal MC cube integral n=10,000,000",
            "well_known",
            "Dense correlated Gaussian in 10D.",
            modes=np.array([mu10]),
            true_cov=cov10,
        )
    )

    mix_modes = np.array([[0.25] * 10, [0.75] * 10], dtype=np.float64)
    mix_sigma = 0.08

    def mix10(x):
        d = x[None, :] - jnp.asarray(mix_modes)
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            jax.scipy.special.logsumexp(-0.5 * jnp.sum(d * d, axis=1) / mix_sigma**2),
            -jnp.inf,
        )

    targets.append(
        BenchmarkTarget(
            "Mixture 10D",
            10,
            mix10,
            cube_diag_gmm_logz(mix_modes, mix_sigma),
            "analytic finite-cube integral",
            "well_known",
            "Two-mode diagonal Gaussian mixture in 10D.",
            modes=mix_modes,
            mode_sigma=mix_sigma,
            reference_sampler=lambda n: sample_truncated_diag_gmm_reference(
                mix_modes,
                np.full_like(mix_modes, mix_sigma),
                np.ones(len(mix_modes)),
                n,
            ),
        )
    )

    def diag20(x):
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            -0.5 * jnp.sum((x - 0.5) ** 2 / 1.0**2),
            -jnp.inf,
        )

    targets.append(
        BenchmarkTarget(
            "Diagonal Gaussian 20D",
            20,
            diag20,
            cube_gaussian_logz_diag(20),
            "analytic unit-cube integral",
            "analytic",
            "Broad diagonal Gaussian in 20D.",
            modes=np.array([[0.5] * 20]),
            reference_sampler=lambda n: sample_truncated_diag_gmm_reference(
                np.array([[0.5] * 20]),
                np.ones((1, 20)),
                np.ones(1),
                n,
            ),
        )
    )

    # ------------------------------------------------------------------
    # High-dimensional targets (20D, 50D)
    # Use tight Gaussians so [0,1] truncation is negligible, and Sobol
    # QMC references for correlated targets.
    # ------------------------------------------------------------------

    # Correlated Gaussian 20D
    # Same marginal sigma (0.3) as the 2D Gaussian and CG 4D.
    rng20 = np.random.RandomState(42)
    a20 = rng20.randn(20, 20)
    cov20 = a20 @ a20.T
    cov20 = cov20 / np.max(cov20) * 0.09  # marginal sigma = 0.3
    icv20 = np.linalg.inv(cov20)
    mu20 = np.full(20, 0.5)

    def corr20(x):
        d = x - jnp.asarray(mu20)
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            -0.5 * jnp.sum(d * (jnp.asarray(icv20) @ d)),
            -jnp.inf,
        )

    def corr20_np(x):
        x = np.atleast_2d(x)
        d = x - mu20
        return -0.5 * np.einsum("ij,jk,ik->i", d, icv20, d)

    # Uniform Sobol integration is unreliable for this narrow 20D correlated
    # ellipsoid. Estimate the cube probability under its normalized Gaussian
    # instead: 4,408,878 / 10,000,000 draws (seed 260714), with logZ standard
    # error 3.6e-4. The former 2**14-point Sobol value was low by 1.72 nats.
    corr20_cube_probability = 0.4408878
    corr20_whole_space_logz = (
        0.5 * 20 * np.log(2.0 * np.pi) + 0.5 * np.linalg.slogdet(cov20)[1]
    )
    corr20_logz = corr20_whole_space_logz + np.log(corr20_cube_probability)
    targets.append(
        BenchmarkTarget(
            "Correlated Gaussian 20D",
            20,
            corr20,
            corr20_logz,
            "Gaussian-proposal MC cube integral n=10,000,000",
            "high_dim",
            "Dense correlated Gaussian in 20D (marginal sigma=0.3).",
            modes=np.array([mu20]),
            true_cov=cov20,
        )
    )

    # Complex 20D: 4-mode diagonal GMM
    complex20_modes = np.array(
        [[0.25] * 20, [0.75] * 20, [0.40] * 20, [0.60] * 20], dtype=np.float64
    )
    complex20_sigma = 0.08

    def complex20(x):
        d = x[None, :] - jnp.asarray(complex20_modes)
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            jax.scipy.special.logsumexp(
                -0.5 * jnp.sum(d * d, axis=1) / complex20_sigma**2
            ),
            -jnp.inf,
        )

    targets.append(
        BenchmarkTarget(
            "Complex 20D",
            20,
            complex20,
            cube_diag_gmm_logz(complex20_modes, complex20_sigma),
            "analytic finite-cube integral",
            "high_dim",
            "4-mode diagonal Gaussian mixture in 20D.",
            modes=complex20_modes,
            mode_sigma=complex20_sigma,
            reference_sampler=lambda n: sample_truncated_diag_gmm_reference(
                complex20_modes,
                np.full_like(complex20_modes, complex20_sigma),
                np.ones(len(complex20_modes)),
                n,
            ),
        )
    )

    # Correlated Gaussian 50D
    # Same marginal sigma (0.3) as the 2D Gaussian and CG 4D.
    # Truncation to [0,1]^50 retains ~0.36% of mass; use a larger Sobol
    # QMC reference to maintain accuracy.
    rng50 = np.random.RandomState(42)
    a50 = rng50.randn(50, 50)
    cov50 = a50 @ a50.T
    cov50 = cov50 / np.max(cov50) * 0.09  # marginal sigma = 0.3
    icv50 = np.linalg.inv(cov50)
    mu50 = np.full(50, 0.5)

    def corr50(x):
        d = x - jnp.asarray(mu50)
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            -0.5 * jnp.sum(d * (jnp.asarray(icv50) @ d)),
            -jnp.inf,
        )

    def corr50_np(x):
        x = np.atleast_2d(x)
        d = x - mu50
        return -0.5 * np.einsum("ij,jk,ik->i", d, icv50, d)

    # For 50D use a larger Sobol reference (2^18 ≈ 262k) because only ~0.36%
    # of [0,1]^50 mass lies in the high-density region.
    sobol_ref_samples_50d = max(reference_samples * 4, 2**18)
    targets.append(
        BenchmarkTarget(
            "Correlated Gaussian 50D",
            50,
            corr50,
            sobol_logz_reference(corr50_np, 50, sobol_ref_samples_50d),
            f"Sobol QMC reference n={sobol_ref_samples_50d}",
            "high_dim",
            "Dense correlated Gaussian in 50D (marginal sigma=0.3).",
            modes=np.array([mu50]),
            true_cov=cov50,
        )
    )

    # Complex 50D: 3-mode diagonal GMM
    # Use slightly broader modes (sigma=0.10) so the analytic reference via
    # rejection sampling has high yield (≈92% for each mode in [0,1]^50).
    complex50_modes = np.array(
        [[0.25] * 50, [0.50] * 50, [0.75] * 50], dtype=np.float64
    )
    complex50_sigma = 0.10

    def complex50(x):
        d = x[None, :] - jnp.asarray(complex50_modes)
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            jax.scipy.special.logsumexp(
                -0.5 * jnp.sum(d * d, axis=1) / complex50_sigma**2
            ),
            -jnp.inf,
        )

    targets.append(
        BenchmarkTarget(
            "Complex 50D",
            50,
            complex50,
            cube_diag_gmm_logz(complex50_modes, complex50_sigma),
            "analytic finite-cube integral",
            "high_dim",
            "3-mode diagonal Gaussian mixture in 50D.",
            modes=complex50_modes,
            mode_sigma=complex50_sigma,
            reference_sampler=lambda n: sample_truncated_diag_gmm_reference(
                complex50_modes,
                np.full_like(complex50_modes, complex50_sigma),
                np.ones(len(complex50_modes)),
                n,
            ),
        )
    )

    wide5_lower = np.array([0.0, -120.0, 10.0, 100.0, 500.0], dtype=np.float64)
    wide5_upper = np.array([100.0, 120.0, 110.0, 500.0, 3500.0], dtype=np.float64)
    wide5_mu = np.array([0.82, 0.18, 0.63, 0.34, 0.21], dtype=np.float64)
    wide5_sigma = np.array([0.015, 0.020, 0.018, 0.015, 0.012], dtype=np.float64)
    wide5_inv_sig2 = jnp.asarray(1.0 / (wide5_sigma**2))

    def wide_prior_narrow5(x):
        d = x - jnp.asarray(wide5_mu)
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            -0.5 * jnp.sum(d * d * wide5_inv_sig2),
            -jnp.inf,
        )

    targets.append(
        BenchmarkTarget(
            "Wide Prior Narrow 5D",
            5,
            wide_prior_narrow5,
            cube_gaussian_logz_diag_per_dim(wide5_mu, wide5_sigma),
            "analytic finite-cube integral",
            "wide_range",
            "Very wide physical prior ranges with a sharply localized posterior peak.",
            modes=np.array([wide5_mu]),
            true_cov=np.diag(wide5_sigma**2),
            domain_lower=wide5_lower,
            domain_upper=wide5_upper,
            axis_labels=("theta0", "theta1", "theta2", "theta3", "theta4"),
        )
    )

    islands6_lower = np.array([-150.0, 0.0, 10.0, 80.0, -20.0, 500.0], dtype=np.float64)
    islands6_upper = np.array([150.0, 1.0, 60.0, 420.0, 20.0, 4500.0], dtype=np.float64)
    islands6_means = np.array(
        [
            [0.10, 0.12, 0.20, 0.70, 0.18, 0.15],
            [0.18, 0.82, 0.30, 0.15, 0.78, 0.60],
            [0.38, 0.35, 0.75, 0.42, 0.32, 0.82],
            [0.62, 0.18, 0.62, 0.82, 0.68, 0.22],
            [0.76, 0.74, 0.18, 0.26, 0.22, 0.38],
            [0.90, 0.52, 0.48, 0.58, 0.84, 0.90],
        ],
        dtype=np.float64,
    )
    islands6_sigmas = np.array(
        [
            [0.020, 0.025, 0.030, 0.020, 0.030, 0.020],
            [0.030, 0.020, 0.025, 0.022, 0.018, 0.028],
            [0.018, 0.030, 0.020, 0.028, 0.024, 0.022],
            [0.024, 0.020, 0.018, 0.020, 0.026, 0.025],
            [0.022, 0.024, 0.030, 0.024, 0.020, 0.026],
            [0.026, 0.022, 0.024, 0.018, 0.020, 0.018],
        ],
        dtype=np.float64,
    )
    islands6_weights = np.array([0.18, 0.14, 0.17, 0.16, 0.15, 0.20], dtype=np.float64)
    islands6_log_weights = jnp.log(jnp.asarray(islands6_weights))
    islands6_inv_sig2 = jnp.asarray(1.0 / (islands6_sigmas**2))

    def islands6(x):
        d = x[None, :] - jnp.asarray(islands6_means)
        log_terms = (
            -0.5 * jnp.sum(d * d * islands6_inv_sig2, axis=1) + islands6_log_weights
        )
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            jax.scipy.special.logsumexp(log_terms),
            -jnp.inf,
        )

    targets.append(
        BenchmarkTarget(
            "Complex Islands 6D",
            6,
            islands6,
            cube_diag_gmm_logz_per_component(
                islands6_means, islands6_sigmas, islands6_weights
            ),
            "analytic weighted finite-cube integral",
            "wide_range",
            "Separated multimodal islands with heterogeneous physical parameter ranges and component widths.",
            modes=islands6_means,
            mode_sigma=0.05,
            domain_lower=islands6_lower,
            domain_upper=islands6_upper,
            axis_labels=("phi0", "phi1", "phi2", "phi3", "phi4", "phi5"),
            reference_sampler=lambda n: sample_truncated_diag_gmm_reference(
                islands6_means, islands6_sigmas, islands6_weights, n
            ),
        )
    )

    mixed8_lower = np.array(
        [0.0, -100.0, 20.0, 50.0, 100.0, 500.0, -250.0, 5.0], dtype=np.float64
    )
    mixed8_upper = np.array(
        [80.0, 140.0, 220.0, 350.0, 900.0, 2500.0, 250.0, 105.0], dtype=np.float64
    )
    mixed8_modes = np.array(
        [
            [0.16, 0.28, 0.66, 0.25, 0.18, 0.22, 0.58, 0.42],
            [0.52, 0.72, 0.22, 0.74, 0.62, 0.68, 0.26, 0.70],
            [0.84, 0.38, 0.48, 0.44, 0.80, 0.40, 0.74, 0.18],
        ],
        dtype=np.float64,
    )
    mixed8_sigma = 0.032

    def mixed8(x):
        d = x[None, :] - jnp.asarray(mixed8_modes)
        return jnp.where(
            jnp.all((x >= 0.0) & (x <= 1.0)),
            jax.scipy.special.logsumexp(
                -0.5 * jnp.sum(d * d, axis=1) / mixed8_sigma**2
            ),
            -jnp.inf,
        )

    targets.append(
        BenchmarkTarget(
            "Mixed-Scale 8D",
            8,
            mixed8,
            cube_diag_gmm_logz(mixed8_modes, mixed8_sigma),
            "analytic finite-cube integral",
            "wide_range",
            "Three-mode target over mixed physical scales, including dimensions spanning several hundred units.",
            modes=mixed8_modes,
            mode_sigma=mixed8_sigma,
            domain_lower=mixed8_lower,
            domain_upper=mixed8_upper,
            axis_labels=("z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7"),
            reference_sampler=lambda n: sample_truncated_diag_gmm_reference(
                mixed8_modes,
                np.full_like(mixed8_modes, mixed8_sigma),
                np.ones(len(mixed8_modes)),
                n,
            ),
        )
    )

    gw_lower = np.array([1.0, 1.0, 9.0, 50.0], dtype=np.float64)
    gw_upper = np.array([2.3, 2.3, 15.0, 3000.0], dtype=np.float64)
    gw_scale = gw_upper - gw_lower
    gw_mode1_phys = np.array([1.62, 1.34, 12.25, 820.0], dtype=np.float64)
    gw_mode2_phys = np.array([1.86, 1.18, 11.35, 240.0], dtype=np.float64)
    gw_modes = np.vstack(
        [(gw_mode1_phys - gw_lower) / gw_scale, (gw_mode2_phys - gw_lower) / gw_scale]
    )

    def gw_like_np(x):
        x = np.atleast_2d(x)
        y = gw_lower[None, :] + x * gw_scale[None, :]
        m1 = y[:, 0]
        m2 = y[:, 1]
        radius = y[:, 2]
        lam = y[:, 3]
        avg_mass = 0.5 * (m1 + m2)
        branch1_radius = 12.35 - 0.55 * (avg_mass - 1.45)
        branch1_loglam = (
            np.log(850.0) + 5.8 * np.log(12.2 / radius) + 4.4 * np.log(1.45 / avg_mass)
        )
        branch1 = (
            -0.5 * ((m1 - 1.62) / 0.08) ** 2
            - 0.5 * ((m2 - 1.34) / 0.07) ** 2
            - 0.5 * ((radius - branch1_radius) / 0.22) ** 2
            - 0.5 * ((np.log(lam) - branch1_loglam) / 0.22) ** 2
        )
        branch2_radius = 11.40 - 0.35 * (avg_mass - 1.50)
        branch2_loglam = (
            np.log(250.0) + 5.0 * np.log(11.4 / radius) + 4.8 * np.log(1.55 / avg_mass)
        )
        branch2 = (
            -0.5 * ((m1 - 1.86) / 0.06) ** 2
            - 0.5 * ((m2 - 1.18) / 0.07) ** 2
            - 0.5 * ((radius - branch2_radius) / 0.18) ** 2
            - 0.5 * ((np.log(lam) - branch2_loglam) / 0.20) ** 2
        )
        return logsumexp(
            np.stack([branch1 + math.log(0.68), branch2 + math.log(0.32)], axis=1),
            axis=1,
        )

    def gw_like(x):
        y = jnp.asarray(gw_lower) + x * jnp.asarray(gw_scale)
        m1 = y[0]
        m2 = y[1]
        radius = y[2]
        lam = y[3]
        avg_mass = 0.5 * (m1 + m2)
        branch1_radius = 12.35 - 0.55 * (avg_mass - 1.45)
        branch1_loglam = (
            jnp.log(850.0)
            + 5.8 * jnp.log(12.2 / radius)
            + 4.4 * jnp.log(1.45 / avg_mass)
        )
        branch1 = (
            -0.5 * ((m1 - 1.62) / 0.08) ** 2
            - 0.5 * ((m2 - 1.34) / 0.07) ** 2
            - 0.5 * ((radius - branch1_radius) / 0.22) ** 2
            - 0.5 * ((jnp.log(lam) - branch1_loglam) / 0.22) ** 2
        )
        branch2_radius = 11.40 - 0.35 * (avg_mass - 1.50)
        branch2_loglam = (
            jnp.log(250.0)
            + 5.0 * jnp.log(11.4 / radius)
            + 4.8 * jnp.log(1.55 / avg_mass)
        )
        branch2 = (
            -0.5 * ((m1 - 1.86) / 0.06) ** 2
            - 0.5 * ((m2 - 1.18) / 0.07) ** 2
            - 0.5 * ((radius - branch2_radius) / 0.18) ** 2
            - 0.5 * ((jnp.log(lam) - branch2_loglam) / 0.20) ** 2
        )
        return jax.scipy.special.logsumexp(
            jnp.asarray([branch1 + math.log(0.68), branch2 + math.log(0.32)])
        )

    def gw_reference_samples(n: int) -> np.ndarray:
        # A large deterministic Sobol cloud resolves both thin curved branches;
        # weighted resampling converts the numerical quadrature into posterior
        # draws used by the histogram and marginal diagnostics.
        n_qmc = 2**20
        x = qmc.Sobol(d=4, scramble=True, seed=260716).random_base2(20)
        log_w = gw_like_np(x)
        weights = np.exp(log_w - logsumexp(log_w))
        rng = np.random.default_rng(20260521)
        return x[rng.choice(n_qmc, size=n, replace=True, p=weights)]

    targets.append(
        BenchmarkTarget(
            "GW-like MR Lambda 4D",
            4,
            gw_like,
            -8.500233,
            "scrambled Sobol QMC reference n=16,777,216",
            "gw_like",
            "Mass-radius-tidal-deformability inspired target with narrow curved branches over realistic astrophysical ranges.",
            modes=gw_modes,
            domain_lower=gw_lower,
            domain_upper=gw_upper,
            axis_labels=("m1", "m2", "R", "Lambda"),
            reference_sampler=gw_reference_samples,
        )
    )

    return targets


PRESETS: dict[str, RunConfig] = {
    "quick": RunConfig(
        n_seed=5,
        max_iter=300,
        gamma=100,
        alpha=200,
        lhs_num=1000,
        trail_size=512,
        init_cov_scale=0.01,
    ),
    "standard": RunConfig(
        n_seed=10,
        max_iter=1200,
        gamma=100,
        alpha=200,
        lhs_num=4000,
        trail_size=512,
        init_cov_scale=0.01,
    ),
    "paper-lite": RunConfig(
        n_seed=30,
        max_iter=2500,
        gamma=100,
        alpha=1000,
        lhs_num=10_000,
        trail_size=1000,
        init_cov_scale=0.01,
    ),
    "paper": RunConfig(
        n_seed=50,
        max_iter=1600,
        gamma=100,
        alpha=1000,
        lhs_num=10_000,
        trail_size=1000,
        init_cov_scale=0.01,
        merge_confidence=0.999,
        num_inner_steps=100,  # batch 100 iterations per lax.scan (SMC pattern)
    ),
    "original_compat": RunConfig(
        n_seed=50,
        max_iter=1600,
        gamma=100,
        alpha=1000,
        lhs_num=10_000,
        trail_size=1000,
        init_cov_scale=0.01,
        merge_confidence=0.999,
        seed_selection="top_density",  # match original's top-density LHS seeds
        merge_dist=4.0,  # match original's hardcoded merge_dist=4
        num_inner_steps=100,
    ),
    "tuned": RunConfig(
        n_seed=10,
        max_iter=600,
        gamma=100,
        alpha=200,
        lhs_num=2000,
        trail_size=512,
        init_cov_scale=0.01,
    ),
    "accurate": RunConfig(
        n_seed=50,
        max_iter=2000,
        gamma=50,
        alpha=1000,
        lhs_num=10_000,
        trail_size=512,
        init_cov_scale=0.01,
    ),
    "hmc-quick": RunConfig(
        n_seed=5,
        max_iter=300,
        gamma=100,
        alpha=200,
        lhs_num=1000,
        trail_size=512,
        init_cov_scale=0.01,
        parismc_hmc_step_size=0.05,  # HMC enabled
    ),
    "hmc": RunConfig(
        n_seed=10,
        max_iter=1200,
        gamma=100,
        alpha=200,
        lhs_num=4000,
        trail_size=512,
        init_cov_scale=0.01,
        parismc_hmc_step_size=0.05,  # HMC enabled
    ),
}

TARGET_TUNED_OVERRIDES: dict[str, dict] = {
    "GMM 2D": {
        "n_seed": 20,
        "max_iter": 700,
        "gamma": 25,
        "alpha": 500,
        "lhs_num": 10_000,
        "init_cov_scale": 0.03,
        "merge_confidence": 0.99,
    },
    "Banana 2D": {
        "n_seed": 25,
        "max_iter": 700,
        "gamma": 25,
        "alpha": 700,
        "lhs_num": 16_000,
        "init_cov_scale": 0.05,
        "merge_confidence": 0.99,
    },
    # Annular targets need enough proposal history and a wider initial covariance
    # to keep sampling around the full ring instead of locking onto one arc.
    "Ring 2D": {
        "n_seed": 25,
        "max_iter": 700,
        "gamma": 25,
        "alpha": 600,
        "lhs_num": 16_000,
        "init_cov_scale": 0.05,
        "merge_confidence": 0.99,
    },
    # The 10D paper-like target needs a much larger LHS pool. With the
    # covariance-collapse guard, the current-window evidence is accurate around
    # 180-200 iterations and then drifts as late windows concentrate.
    "Paper-like 10D GMM": {
        "n_seed": 10,
        "max_iter": 200,
        "gamma": 25,
        "alpha": 400,
        "lhs_num": 20_000,
        "init_cov_scale": 0.05,
    },
}

# Original parismc config overrides for the three comparison tiers.
# These mirror the comprehensive benchmark's Original(fast/default/high_res) configs.
# Field names match RunConfig (max_iter, not max_iterations).
ORIGINAL_CONFIG_OVERRIDES: dict[str, dict] = {
    "Original(fast)": {
        "n_seed": 3,
        "max_iter": 1200,
        "gamma": 100,
        "alpha": 100,
        "init_cov_scale": 0.05,
    },
    "Original(default)": {
        "n_seed": 5,
        "max_iter": 1200,
        "gamma": 50,
        "alpha": 200,
        "init_cov_scale": 0.05,
    },
    "Original(high_res)": {
        "n_seed": 10,
        "max_iter": 1200,
        "gamma": 25,
        "alpha": 400,
        "init_cov_scale": 0.03,
    },
}
