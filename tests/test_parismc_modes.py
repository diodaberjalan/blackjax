import jax
import jax.numpy as jnp
import pytest

import blackjax


def test_existing_blackjax_sampler_is_independent_of_parismc():
    def logdensity(position):
        return -0.5 * jnp.sum(position**2)

    algorithm = blackjax.hmc(logdensity, 0.1, jnp.ones(2), 2)
    state = algorithm.init(jnp.zeros(2))

    new_state, _ = jax.jit(algorithm.step)(jax.random.key(0), state)

    assert new_state.position.shape == (2,)


def test_parismc_modes_are_public_and_stable():
    assert blackjax.parismc.available_modes() == (
        "raw",
        "relaxed-defis",
        "tempered-relaxed-defis",
    )
    assert blackjax.parismc.trd_config(2).tempered.num_particles == 256


@pytest.mark.parametrize(
    ("name", "relaxed", "tempered", "full_cov", "handoff", "reseed"),
    [
        ("raw", False, False, False, False, False),
        ("relaxed-defis", True, False, False, False, False),
        ("tempered-relaxed-defis", True, True, True, True, True),
    ],
)
def test_parismc_mode_config(name, relaxed, tempered, full_cov, handoff, reseed):
    config = blackjax.parismc.mode_config(name)
    assert config.name == name
    assert config.relaxed_defis is relaxed
    assert config.tempered_init is tempered
    assert config.adaptive_full_covariance_is is full_cov
    assert config.persistent_low_ess_handoff is handoff
    assert config.bounded_reseed is reseed


def test_parismc_mode_config_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unknown ParisMC mode"):
        blackjax.parismc.mode_config("unknown")


def test_relaxed_mcmc_steps_scale_with_dimension():
    assert blackjax.parismc.trd_mcmc_steps(10, 10) == 120
    assert blackjax.parismc.trd_mcmc_steps(10, 20) == 240
    assert blackjax.parismc.trd_mcmc_steps(300, 20) == 300
