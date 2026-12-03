from __future__ import annotations

import numpy as np

from diagnostics import autocorrelation, ess, split_rhat


def ar1(n, rho, rng, chains=1):
    x = np.empty((chains, n))
    x[:, 0] = rng.standard_normal(chains) / np.sqrt(1 - rho ** 2)
    for t in range(1, n):
        x[:, t] = rho * x[:, t - 1] + rng.standard_normal(chains)
    return x


def test__ess__given_independent_draws__is_close_to_number_of_draws() -> None:
    # ARRANGE
    x = np.random.default_rng(0).standard_normal((4, 2000))

    # ACT
    e = ess(x)[0]

    # ASSERT
    assert 0.8 * 8000 < e < 1.2 * 8000


def test__ess__given_ar1_chain__matches_n_times_one_minus_rho_over_one_plus_rho() -> None:
    # ARRANGE: for AR(1) with coefficient rho, ESS = n (1 - rho) / (1 + rho).
    rho, n = 0.8, 20000
    x = ar1(n, rho, np.random.default_rng(1))

    # ACT
    e = ess(x)[0]

    # ASSERT
    expected = n * (1 - rho) / (1 + rho)
    assert 0.8 * expected < e < 1.2 * expected


def test__autocorrelation__given_ar1_chain__lag_one_is_rho() -> None:
    # ARRANGE
    x = ar1(20000, 0.6, np.random.default_rng(2))

    # ACT
    ac = autocorrelation(x)

    # ASSERT
    assert ac[0, 0] == 1.0
    assert abs(ac[1, 0] - 0.6) < 0.03


def test__split_rhat__given_chains_from_same_distribution__is_close_to_one() -> None:
    # ARRANGE
    x = np.random.default_rng(3).standard_normal((4, 1000, 5))

    # ACT
    r = split_rhat(x)

    # ASSERT
    assert r.shape == (5,)
    assert np.all(r < 1.01)


def test__split_rhat__given_one_shifted_chain__flags_disagreement() -> None:
    # ARRANGE
    x = np.random.default_rng(4).standard_normal((4, 500))
    x[0] += 1.0

    # ACT
    r = split_rhat(x)[0]

    # ASSERT
    assert r > 1.1


def test__split_rhat__given_trending_single_chain__flags_nonstationarity() -> None:
    # ARRANGE: a drifting chain disagrees with itself between halves.
    rng = np.random.default_rng(5)
    x = (np.linspace(0, 3, 1000) + rng.standard_normal(1000))[None]

    # ACT / ASSERT
    assert split_rhat(x)[0] > 1.1
