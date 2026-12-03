from __future__ import annotations

import numpy as np

from calibration import apply_temperature, fit_temperature, scaled_nll


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def test__fit_temperature__given_twice_overconfident_probabilities__recovers_temperature_two() -> None:
    # ARRANGE: labels drawn from softmax(z); the model reports softmax(2 z), i.e. log p = 2 z + c,
    # so softmax(log p / T) equals the true softmax(z) exactly when T = 2.
    rng = np.random.default_rng(0)
    z = 2.0 * rng.standard_normal((20000, 4))
    y = np.array([rng.choice(4, p=p) for p in softmax(z)])
    probs = softmax(2.0 * z)

    # ACT
    fit = fit_temperature(probs, y)

    # ASSERT
    assert abs(fit["temperature"] - 2.0) < 0.1
    assert fit["nll_after"] < fit["nll_before"]
    assert not fit["at_bound"]


def test__apply_temperature__given_padded_rows__keeps_padding_zero_and_rows_normalised() -> None:
    # ARRANGE
    probs = np.array([[0.7, 0.2, 0.1, 0.0], [0.4, 0.3, 0.2, 0.1]])
    n_choices = np.array([3, 4])

    # ACT
    q = apply_temperature(probs, 1.7, n_choices)

    # ASSERT
    assert q[0, 3] == 0.0
    np.testing.assert_allclose(q.sum(axis=1), 1.0)
    assert np.array_equal(q.argmax(axis=1), probs.argmax(axis=1))
    assert q[0, 0] < probs[0, 0]          # T > 1 softens the top probability


def test__apply_temperature__given_unit_temperature__returns_input() -> None:
    # ARRANGE
    probs = np.array([[0.5, 0.25, 0.25], [0.1, 0.6, 0.3]])

    # ACT / ASSERT
    np.testing.assert_allclose(apply_temperature(probs, 1.0), probs)


def test__scaled_nll__given_underflowed_valid_choice__stays_finite() -> None:
    # ARRANGE: the correct choice has probability 0 after rounding.
    probs = np.array([[1.0, 0.0, 0.0]])

    # ACT
    value = scaled_nll(probs, np.array([1]), 2.0, n_choices=np.array([3]))

    # ASSERT
    assert np.isfinite(value)
