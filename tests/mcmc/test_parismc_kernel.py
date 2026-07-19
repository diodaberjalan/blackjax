import jax
import jax.numpy as jnp
import numpy as np
import pytest

import blackjax


def gaussian_logdensity(position):
    return -0.5 * jnp.sum(((position - 0.5) / 0.12) ** 2)


def test_parismc_initializes_and_steps():
    algorithm = blackjax.parismc(
        gaussian_logdensity,
        n_seed=4,
        max_iterations=8,
        alpha=4,
        gamma=2,
        trail_size=8,
        lhs_num=16,
        integral_num=32,
    )
    key = jax.random.PRNGKey(7)
    key_init, key_step = jax.random.split(key)
    state = algorithm.init(jnp.full((2,), 0.5), key_init)
    assert int(state.initialization_evals) == 16
    assert int(state.total_evals) == 16
    next_state, info = algorithm.step(key_step, state)

    assert int(next_state.current_iter) == 1
    assert int(next_state.total_evals) > int(state.total_evals)
    assert next_state.points.shape[0] == 4
    assert np.isfinite(float(info.max_logden))


def test_parismc_reports_latest_evidence_between_periodic_updates():
    algorithm = blackjax.parismc(
        gaussian_logdensity,
        n_seed=4,
        max_iterations=12,
        alpha=4,
        gamma=2,
        trail_size=8,
        lhs_num=16,
        integral_num=32,
    )
    key = jax.random.key(17)
    key, init_key = jax.random.split(key)
    state = algorithm.init(jnp.full((2,), 0.5), init_key)

    for _ in range(11):
        key, step_key = jax.random.split(key)
        state, first_info = algorithm.step(step_key, state)
    key, step_key = jax.random.split(key)
    _, second_info = algorithm.step(step_key, state)

    assert np.isfinite(float(first_info.logZ))
    np.testing.assert_allclose(second_info.logZ, first_info.logZ)


def test_parismc_weighted_samples_are_normalized_and_shape_static():
    algorithm = blackjax.parismc(
        gaussian_logdensity,
        n_seed=4,
        max_iterations=8,
        alpha=4,
        gamma=2,
        trail_size=8,
        lhs_num=16,
        integral_num=32,
    )
    key = jax.random.key(8)
    key, key_init = jax.random.split(key)
    state = algorithm.init(jnp.full((2,), 0.5), key_init)
    for _ in range(4):
        key, key_step = jax.random.split(key)
        state, _ = algorithm.step(key_step, state)

    samples, weights = blackjax.parismc.weighted_samples(state)

    history_size = state.points.shape[0] * state.max_samples
    assert samples.shape == (history_size, state.ndim)
    assert weights.shape == (history_size,)
    np.testing.assert_allclose(np.asarray(weights).sum(), 1.0, rtol=1e-6)
    assert np.count_nonzero(np.asarray(weights)) > 0
    dead_weights = np.asarray(weights).reshape(state.alive.shape[0], -1)[
        ~np.asarray(state.alive)
    ]
    assert np.all(dead_weights == 0.0)

    _, weights_with_dead = blackjax.parismc.weighted_samples(state, include_dead=True)
    assert np.count_nonzero(np.asarray(weights_with_dead)) >= np.count_nonzero(
        np.asarray(weights)
    )


def test_parismc_validates_evidence_fraction():
    with pytest.raises(ValueError, match="evidence_fraction"):
        blackjax.parismc(gaussian_logdensity, evidence_fraction=0.0)


def test_original_corrected_config_uses_weight_merge_and_runs():
    config = blackjax.parismc.original_corrected_config(2, n_seed=3)
    assert config["seed_selection"] == "top_density"
    assert config["merge_strategy"] == "single"
    assert config["evidence_fraction"] == 0.5

    config.update(max_iterations=4, lhs_num=16, trail_size=8, integral_num=32)
    algorithm = blackjax.parismc(gaussian_logdensity, **config)
    key = jax.random.key(19)
    key, init_key = jax.random.split(key)
    state = algorithm.init(jnp.full((2,), 0.5), init_key)
    state, info = jax.jit(algorithm.step)(key, state)

    assert int(state.current_iter) == 1
    assert np.isfinite(float(info.max_logden))


def test_parismc_accepts_external_seed_cloud():
    points = jnp.array([[0.25, 0.25], [0.75, 0.75]])
    logdensities = jax.vmap(gaussian_logdensity)(points)
    covariances = jnp.stack([jnp.eye(2) * 0.02, jnp.eye(2) * 0.03])
    algorithm = blackjax.parismc(
        gaussian_logdensity,
        n_seed=2,
        max_iterations=4,
        alpha=2,
        gamma=2,
        trail_size=4,
        lhs_num=4,
        integral_num=16,
        external_seed_points=points,
        external_seed_logdensities=logdensities,
        external_seed_covariances=covariances,
    )
    state = algorithm.init(jnp.full((2,), 0.5), jax.random.PRNGKey(11))

    np.testing.assert_allclose(np.asarray(state.now_means), np.asarray(points))
    np.testing.assert_allclose(
        np.asarray(state.now_covariances), np.asarray(covariances)
    )
    assert np.asarray(state.external_cov_used).all()
    assert int(state.initialization_evals) == 0
    assert int(state.total_evals) == 0


def test_parismc_counts_external_seed_density_evaluations():
    points = jnp.array([[0.25, 0.25], [0.75, 0.75]])
    algorithm = blackjax.parismc(
        gaussian_logdensity,
        n_seed=2,
        max_iterations=4,
        alpha=2,
        gamma=2,
        trail_size=4,
        external_seed_points=points,
    )
    state = algorithm.init(jnp.full((2,), 0.5), jax.random.key(12))

    assert int(state.initialization_evals) == 2
    assert int(state.total_evals) == 2
