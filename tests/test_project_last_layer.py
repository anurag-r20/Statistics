from __future__ import annotations

import numpy as np

from last_layer import (Whitening, choice_probs, find_map, grad_log_lik, grad_log_post, hessian, log_post,
                        make_data, predictive_probs, reference_chains, sgmcmc_gradients, whitening_from_hessian)


def small_problem(seed: int = 0, n: int = 30, d: int = 3, K: int = 4):
    rng = np.random.default_rng(seed)
    H = rng.standard_normal((n, d))
    n_choices = rng.choice([3, 4], size=n)
    y = np.array([rng.integers(0, k) for k in n_choices])
    data = make_data(H, y, n_choices, K)
    theta0 = 0.3 * rng.standard_normal(K * d)
    return data, theta0, rng


def test__grad_log_post__given_random_point__matches_central_finite_differences() -> None:
    # ARRANGE
    data, theta0, rng = small_problem()
    theta = theta0 + 0.5 * rng.standard_normal(theta0.size)
    sigma0, h = 0.7, 1e-6

    # ACT
    g = grad_log_post(theta, data, theta0, sigma0)
    fd = np.array([(log_post(theta + h * e, data, theta0, sigma0) - log_post(theta - h * e, data, theta0, sigma0)) / (2 * h)
                   for e in np.eye(theta.size)])

    # ASSERT
    np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-6)


def test__hessian__given_random_point__matches_finite_differences_of_gradient() -> None:
    # ARRANGE
    data, theta0, rng = small_problem(1)
    theta = theta0 + 0.5 * rng.standard_normal(theta0.size)
    sigma0, h = 0.7, 1e-6

    # ACT
    Hm = hessian(theta, data, sigma0)
    fd = np.array([-(grad_log_post(theta + h * e, data, theta0, sigma0)
                     - grad_log_post(theta - h * e, data, theta0, sigma0)) / (2 * h) for e in np.eye(theta.size)])

    # ASSERT
    np.testing.assert_allclose(Hm, fd, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(Hm, Hm.T)


def test__choice_probs__given_fewer_choices__puts_zero_on_invalid_letters() -> None:
    # ARRANGE
    data, theta0, _ = small_problem(2)

    # ACT
    p = choice_probs(theta0, data)

    # ASSERT
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert np.all(p[data.n_choices == 3, 3] == 0.0)


def test__sgmcmc_gradients__given_all_indices__sum_to_full_log_posterior_gradient() -> None:
    # ARRANGE: Stochastic_Gradient_MCMC expects grad_log_prior(theta) and a summed grad_loglik(theta, idx).
    data, theta0, rng = small_problem(3)
    theta = theta0 + rng.standard_normal(theta0.size)
    glp, gll = sgmcmc_gradients(data, theta0, 0.5)

    # ACT
    g = glp(theta) + gll(theta, np.arange(len(data.y)))

    # ASSERT
    np.testing.assert_allclose(g, grad_log_post(theta, data, theta0, 0.5))
    np.testing.assert_allclose(gll(theta, np.array([2, 2])), 2 * grad_log_lik(theta, data, np.array([2])))


def test__find_map__given_convex_posterior__returns_zero_gradient_point() -> None:
    # ARRANGE
    data, theta0, _ = small_problem(4)

    # ACT
    mp = find_map(data, theta0, 0.5)

    # ASSERT
    assert mp["success"]
    assert mp["grad_norm"] < 1e-5


def test__reference_chains__given_gaussian_target_and_misscaled_whitening__recovers_mean_and_covariance() -> None:
    # ARRANGE: N(mu, P^-1) target; the whitening uses 0.5 P, so only the MH correction makes it exact.
    rng = np.random.default_rng(5)
    A = rng.standard_normal((3, 3))
    P = A @ A.T + 3 * np.eye(3)
    mu = np.array([1.0, -2.0, 0.5])
    log_target = lambda th: -0.5 * (th - mu) @ P @ (th - mu)
    grad = lambda th: -P @ (th - mu)
    wh = whitening_from_hessian(mu + 0.3, 0.5 * P)

    # ACT
    out = reference_chains(log_target, grad, wh, n_chains=2, n_samples=4000, thin=2, burn_in=600, seed=1)
    theta = wh.to_theta(out["u"].reshape(-1, 3))

    # ASSERT
    cov = np.linalg.inv(P)
    assert np.all(np.abs(theta.mean(axis=0) - mu) < 4 * np.sqrt(np.diag(cov) / 1000))
    np.testing.assert_allclose(np.cov(theta.T), cov, rtol=0.15, atol=0.02)
    assert all(0.3 < a < 0.9 for a in out["acceptance"])


def test__whitening__given_theta__round_trips_through_u() -> None:
    # ARRANGE
    rng = np.random.default_rng(6)
    A = rng.standard_normal((4, 4))
    wh = whitening_from_hessian(rng.standard_normal(4), A @ A.T + np.eye(4))
    theta = rng.standard_normal((5, 4))

    # ACT / ASSERT
    np.testing.assert_allclose(wh.to_theta(wh.to_u(theta)), theta, atol=1e-10)
    assert isinstance(wh, Whitening)


def test__predictive_probs__given_two_draws__averages_probabilities_not_logits() -> None:
    # ARRANGE
    data, theta0, rng = small_problem(7)
    t1, t2 = theta0, theta0 + rng.standard_normal(theta0.size)

    # ACT
    p = predictive_probs(np.stack([t1, t2]), data)

    # ASSERT
    np.testing.assert_allclose(p, 0.5 * (choice_probs(t1, data) + choice_probs(t2, data)))
