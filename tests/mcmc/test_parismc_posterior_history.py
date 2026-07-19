from types import SimpleNamespace

import numpy as np

import blackjax


def test_extract_weighted_samples_keeps_inactive_process_history():
    state = SimpleNamespace(
        points=np.array(
            [
                [[0.1, 0.2], [0.2, 0.3], [np.nan, np.nan]],
                [[0.7, 0.8], [0.8, 0.9], [np.nan, np.nan]],
            ],
            dtype=np.float64,
        ),
        log_densities=np.array(
            [
                [-2.0, -1.0, np.nan],
                [-0.5, -0.25, np.nan],
            ],
            dtype=np.float64,
        ),
        log_wdeno=np.log(
            [
                [1.0, 2.0, 1.0],
                [1.5, 1.25, 1.0],
            ],
        ),
        alive=np.array([True, False]),
        element_num=np.array([2, 2]),
        batch_point_num=1,
        loglike_normalization=0.0,
        ndim=2,
    )

    samples, weights = blackjax.parismc.weighted_samples(state, include_dead=True)
    samples, weights = np.asarray(samples), np.asarray(weights)
    keep = weights > 0
    samples, weights = samples[keep], weights[keep]

    assert samples is not None
    assert weights is not None
    np.testing.assert_allclose(samples, np.array([[0.1, 0.2], [0.7, 0.8]]))
    expected = np.array([np.exp(-2.0), np.exp(-0.5) / 1.5])
    np.testing.assert_allclose(weights, expected / expected.sum())
