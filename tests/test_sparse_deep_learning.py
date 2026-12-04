from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from Sparse_Deep_Learning import (
    MixturePrior,
    Network,
    bic,
    error_rate,
    first_layer_inputs,
    inclusion_probability,
    init_network,
    log_mixture_prior,
    mixture_prior_grad,
    mixture_threshold,
    n_nonzero,
    nll,
    nll_and_grad,
    predict,
    prune,
    ramp,
    selected_inputs,
    train,
)


def linear_data(n: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 2))
    y = X @ np.array([1.5, -0.5]) + 0.3 + 0.5 * rng.standard_normal(n)
    return X, y


def hand_network() -> Network:
    """3 inputs -> 2 hidden units -> 1 output, written by hand.

    Input 0 feeds hidden unit 0, which has no outgoing weight (a dead end).
    Input 1 feeds hidden unit 1, which feeds the output.
    Input 2 has no nonzero weight.
    """
    W1 = np.array([[0.7, 0.0], [0.0, -1.2], [0.0, 0.0]])
    W2 = np.array([[0.0], [2.0]])
    return Network([W1, W2], [np.zeros(2), np.zeros(1)])


# ---------------------------------------------------------------- mixture prior


def test__mixture_threshold__given_lecture_example__returns_0_3015() -> None:
    # ARRANGE: lambda = .1, sigma0 = .1, sigma1 = 1, so t = sqrt(2 log 90 / 99) (study notes, Sec. 4.3).
    lam, var0, var1 = 0.1, 0.01, 1.0

    # ACT
    t = mixture_threshold(lam, var0, var1)

    # ASSERT
    assert t == pytest.approx(np.sqrt(2 * np.log(90) / 99), rel=1e-12)
    assert t == pytest.approx(0.3015, abs=5e-5)


@pytest.mark.parametrize(
    "b, expected",
    [(0.2, 0.0745), (0.5, 0.9996)],
    ids=["spike-side value 0.2", "slab-side value 0.5"],
)
def test__inclusion_probability__given_lecture_example__matches_worked_values(b, expected) -> None:
    # ARRANGE / ACT
    q = inclusion_probability(b, 0.1, 0.01, 1.0)

    # ASSERT
    assert q == pytest.approx(expected, abs=5e-5)


@pytest.mark.parametrize(
    "lam, var0, var1",
    [(0.1, 0.01, 1.0), (1e-5, 1e-4, 0.01), (1e-7, 1e-6, 0.01), (0.3, 0.5, 2.0)],
    ids=["lecture", "JASA regression", "annealed end", "wide spike"],
)
def test__inclusion_probability__at_the_threshold__equals_one_half(lam, var0, var1) -> None:
    # ARRANGE
    t = mixture_threshold(lam, var0, var1)

    # ACT
    q = inclusion_probability(np.array([-t, t]), lam, var0, var1)

    # ASSERT
    np.testing.assert_allclose(q, 0.5, rtol=1e-9)


def test__inclusion_probability__direct_bayes_rule__agrees() -> None:
    # ARRANGE: an independent computation with the two normal densities.
    b = np.linspace(-1, 1, 41)
    lam, var0, var1 = 0.2, 0.05, 2.0
    slab = lam * norm.pdf(b, scale=np.sqrt(var1))
    spike = (1 - lam) * norm.pdf(b, scale=np.sqrt(var0))

    # ACT
    q = inclusion_probability(b, lam, var0, var1)

    # ASSERT
    np.testing.assert_allclose(q, slab / (slab + spike), rtol=1e-10)


def test__mixture_threshold__given_no_positive_threshold__raises_value_error() -> None:
    # ARRANGE: (1 - lam) / lam * sqrt(var1 / var0) = (0.1 / 0.9) * 2 < 1, so q(b) > 1/2 for all b.
    lam, var0, var1 = 0.9, 1.0, 4.0

    # ACT / ASSERT
    with pytest.raises(ValueError):
        mixture_threshold(lam, var0, var1)


def test__log_mixture_prior__given_values__matches_sum_of_mixture_log_densities() -> None:
    # ARRANGE
    b = np.array([-0.3, 0.0, 0.01, 0.8])
    lam, var0, var1 = 0.1, 1e-3, 1.0
    expected = np.sum(np.log((1 - lam) * norm.pdf(b, scale=np.sqrt(var0)) + lam * norm.pdf(b, scale=np.sqrt(var1))))

    # ACT
    value = log_mixture_prior(b, lam, var0, var1)

    # ASSERT
    assert value == pytest.approx(expected, rel=1e-12)


def test__mixture_prior_grad__given_values__matches_finite_differences() -> None:
    # ARRANGE
    b = np.array([-0.4, -0.05, 0.002, 0.07, 0.9])
    lam, var0, var1, h = 1e-3, 1e-3, 0.5, 1e-7

    # ACT
    g = mixture_prior_grad(b, lam, var0, var1)

    # ASSERT
    numeric = [(log_mixture_prior(x + h, lam, var0, var1) - log_mixture_prior(x - h, lam, var0, var1)) / (2 * h)
               for x in b]
    np.testing.assert_allclose(g, numeric, rtol=1e-6)


@pytest.mark.parametrize("lam, var0, var1", [(0.0, 0.1, 1.0), (0.1, 1.0, 1.0), (0.1, -1.0, 1.0)],
                         ids=["lam zero", "equal variances", "negative variance"])
def test__mixture_prior__given_invalid_hyperparameters__raises_value_error(lam, var0, var1) -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError):
        MixturePrior(lam, var0, var1)


# ---------------------------------------------------------------- network


@pytest.mark.parametrize("family, n_out", [("gaussian", 1), ("bernoulli", 1), ("softmax", 3)])
@pytest.mark.parametrize("activation", ["tanh", "relu"])
def test__nll_and_grad__given_random_network__matches_finite_differences(family, n_out, activation) -> None:
    # ARRANGE
    rng = np.random.default_rng(3)
    net = init_network([4, 5, 3, n_out], activation=activation, family=family, noise_var=0.7, seed=1)
    for b in net.biases:
        b += 0.1 * rng.standard_normal(b.shape)
    X = rng.standard_normal((7, 4))
    y = {"gaussian": rng.standard_normal(7), "bernoulli": rng.integers(0, 2, 7), "softmax": rng.integers(0, 3, 7)}[family]
    h = 1e-6

    # ACT
    loss, grads = nll_and_grad(net, X, y)

    # ASSERT
    assert loss == pytest.approx(nll(net, X, y), rel=1e-12)
    for p, g in zip(net.params(), grads):
        numeric = np.zeros_like(p)
        for i in np.ndindex(p.shape):
            old = p[i]
            p[i] = old + h
            up = nll(net, X, y)
            p[i] = old - h
            down = nll(net, X, y)
            p[i] = old
            numeric[i] = (up - down) / (2 * h)
        np.testing.assert_allclose(g, numeric, rtol=1e-5, atol=1e-7)


def test__nll_and_grad__given_linear_gaussian_network__returns_half_scaled_rss() -> None:
    # ARRANGE: no hidden layer, so the output is x'w + b; residuals are (1 + 1) - 0 = 2 and 0 - 1 = -1.
    net = Network([np.array([[1.0], [1.0]])], [np.array([0.0])], noise_var=2.0)
    X = np.array([[1.0, 1.0], [0.0, 0.0]])
    y = np.array([0.0, 1.0])

    # ACT
    loss, (gW, gb) = nll_and_grad(net, X, y)

    # ASSERT: 0.5 (4 + 1) / 2, and gradients sum_i x_i r_i / 2 and sum_i r_i / 2.
    assert loss == pytest.approx(1.25)
    np.testing.assert_allclose(gW[:, 0], [1.0, 1.0])
    np.testing.assert_allclose(gb, [0.5])


def test__predict__given_softmax_network__returns_rows_that_sum_to_one() -> None:
    # ARRANGE
    net = init_network([3, 4, 5], activation="relu", family="softmax", seed=0)
    X = np.random.default_rng(1).standard_normal((20, 3))

    # ACT
    p = predict(net, X, chunk=7)

    # ASSERT
    assert p.shape == (20, 5)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-12)


def test__error_rate__given_hand_labels__counts_wrong_classes() -> None:
    # ARRANGE: identity output layer, so the predicted class is the argmax of x.
    net = Network([np.eye(3)], [np.zeros(3)], family="softmax")
    X = np.array([[1.0, 0, 0], [0, 2.0, 0], [0, 0, 3.0], [5.0, 0, 0]])
    y = np.array([0, 1, 0, 2])

    # ACT
    err = error_rate(net, X, y)

    # ASSERT
    assert err == pytest.approx(0.5)


@pytest.mark.parametrize(
    "kwargs",
    [dict(activation="sigmoid"), dict(family="poisson"), dict(family="gaussian", sizes=[3, 2])],
    ids=["unknown activation", "unknown family", "gaussian with two outputs"],
)
def test__init_network__given_invalid_arguments__raises_value_error(kwargs) -> None:
    # ARRANGE
    sizes = kwargs.pop("sizes", [3, 1])

    # ACT / ASSERT
    with pytest.raises(ValueError):
        init_network(sizes, **kwargs)


# ---------------------------------------------------------------- sparsification and selection


def test__selected_inputs__given_hand_network__keeps_only_inputs_with_a_path_to_the_output() -> None:
    # ARRANGE
    net = hand_network()

    # ACT
    selected = selected_inputs(net)

    # ASSERT: input 0 reaches a dead-end unit, input 2 has no weights.
    np.testing.assert_array_equal(selected, [False, True, False])


def test__first_layer_inputs__given_hand_network__ignores_dead_ends() -> None:
    # ARRANGE
    net = hand_network()

    # ACT
    selected = first_layer_inputs(net)

    # ASSERT
    np.testing.assert_array_equal(selected, [True, True, False])


def test__prune__given_threshold__zeroes_small_entries_and_returns_kept_masks() -> None:
    # ARRANGE
    net = Network([np.array([[0.5, -0.05], [0.1, -0.2]])], [np.array([0.01, -0.3])])

    # ACT
    masks = prune(net, 0.1)

    # ASSERT: entries with |b| <= 0.1 are removed.
    np.testing.assert_array_equal(net.weights[0], [[0.5, 0.0], [0.0, -0.2]])
    np.testing.assert_array_equal(net.biases[0], [0.0, -0.3])
    np.testing.assert_array_equal(masks[0], [[True, False], [False, True]])
    assert n_nonzero(net) == 3


def test__bic__given_gaussian_network__matches_profiled_likelihood_formula() -> None:
    # ARRANGE: output 2 x + 0; residuals 1, -1, 0, 2 at the hand data below; k = 1 weight (+ sigma^2).
    net = Network([np.array([[2.0]])], [np.array([0.0])])
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1.0, 1.0, 4.0, 8.0])
    n, rss = 4, 1 + 1 + 0 + 4

    # ACT
    value = bic(net, X, y)

    # ASSERT
    assert value == pytest.approx(n * np.log(2 * np.pi * rss / n) + n + 2 * np.log(n), rel=1e-12)


# ---------------------------------------------------------------- training


def test__train__without_prior_on_linear_network__reaches_least_squares_solution() -> None:
    # ARRANGE: a network with no hidden layer is linear regression; full batch, no noise.
    X, y = linear_data()
    net = init_network([2, 1], seed=0)
    ols = np.linalg.lstsq(np.column_stack([X, np.ones(len(y))]), y, rcond=None)[0]

    # ACT
    train(net, X, y, n_epochs=500, batch_size=len(y), lr=0.1, momentum=0.5, seed=1)

    # ASSERT
    np.testing.assert_allclose(np.r_[net.weights[0][:, 0], net.biases[0]], ols, atol=1e-6)


def test__train__with_weight_decay__reaches_ridge_solution() -> None:
    # ARRANGE: minimising mean 0.5 r^2 + (wd / 2)|beta|^2 (intercept included) gives
    # (Z'Z / n + wd I) beta = Z'y / n.
    X, y = linear_data()
    Z = np.column_stack([X, np.ones(len(y))])
    wd = 0.3
    ridge = np.linalg.solve(Z.T @ Z / len(y) + wd * np.eye(3), Z.T @ y / len(y))
    net = init_network([2, 1], seed=0)

    # ACT
    train(net, X, y, n_epochs=500, batch_size=len(y), lr=0.1, momentum=0.5, weight_decay=wd, seed=1)

    # ASSERT
    np.testing.assert_allclose(np.r_[net.weights[0][:, 0], net.biases[0]], ridge, atol=1e-6)


def test__train__with_mixture_prior__stops_where_the_posterior_gradient_vanishes() -> None:
    # ARRANGE
    X, y = linear_data()
    prior = MixturePrior(0.1, 0.01, 1.0)
    net = init_network([2, 1], seed=0)

    # ACT
    train(net, X, y, n_epochs=2000, batch_size=len(y), lr=0.05, momentum=0.5, prior=prior, seed=1)

    # ASSERT: mean NLL gradient - (1/n) grad log p0 is zero at the MAP.
    _, grads = nll_and_grad(net, X, y)
    for p, g in zip(net.params(), grads):
        total = g / len(y) - mixture_prior_grad(p, prior.lam, prior.var0, prior.var1) / len(y)
        np.testing.assert_allclose(total, 0.0, atol=1e-8)


def test__train__with_masks__keeps_masked_entries_at_zero() -> None:
    # ARRANGE
    X, y = linear_data()
    net = init_network([2, 3, 1], seed=0)
    masks = [np.ones_like(p, dtype=bool) for p in net.params()]
    masks[0][1, :] = False          # remove input 1 entirely

    # ACT
    train(net, X, y, n_epochs=20, batch_size=50, lr=0.05, masks=masks, temperature=1.0, seed=1)

    # ASSERT
    np.testing.assert_array_equal(net.weights[0][1, :], 0.0)
    assert not selected_inputs(net)[1]


def test__train__with_unit_temperature__samples_the_gaussian_posterior() -> None:
    # ARRANGE: linear model, noise variance 1 and no prior, so the target exp(-n L) is the
    # posterior N(beta_hat, (Z'Z)^{-1}). Full batch, so the only noise is the injected noise.
    X, y = linear_data(n=100, seed=4)
    X = X[:, :1]
    Z = np.column_stack([X, np.ones(len(y))])
    cov = np.linalg.inv(Z.T @ Z)
    net = init_network([1, 1], seed=0)
    draws = []

    def record(epoch, n):
        draws.append([n.weights[0][0, 0], n.biases[0][0]])

    # ACT
    train(net, X, y, n_epochs=40_000, batch_size=len(y), lr=0.01, momentum=0.9, temperature=1.0, seed=5,
          callback=record)

    # ASSERT: variances within 10% (discretisation bias and Monte Carlo error are a few percent).
    sample = np.array(draws[2000:])
    np.testing.assert_allclose(sample.var(axis=0), np.diag(cov), rtol=0.10)


def test__train__given_too_stiff_spike__raises_value_error() -> None:
    # ARRANGE: lr eta / (n var0) = 0.1 / (200 * 1e-6) = 500 >= 2 (1 + momentum).
    X, y = linear_data()
    net = init_network([2, 1], seed=0)

    # ACT / ASSERT
    with pytest.raises(ValueError):
        train(net, X, y, n_epochs=1, batch_size=20, lr=0.1, prior=MixturePrior(1e-3, 1e-6, 1.0))


def test__ramp__given_epochs__holds_then_interpolates_then_holds() -> None:
    # ARRANGE
    schedule = ramp(1.0, 3.0, start=10, end=20)

    # ACT
    values = [schedule(e) for e in (0, 10, 15, 20, 99)]

    # ASSERT
    np.testing.assert_allclose(values, [1.0, 1.0, 2.0, 3.0, 3.0])


def test__sparse_training_with_bic__given_one_relevant_input__selects_only_that_input() -> None:
    # ARRANGE: y depends on x_0 only. A single start can stop in a local trap that keeps an
    # irrelevant input (restart 1 here does), so, as in Algorithm I of the lecture, each of four
    # restarts is trained, pruned and refined, and the network with the smallest BIC is kept.
    rng = np.random.default_rng(7)
    X = rng.standard_normal((500, 4))
    y = 2 * np.tanh(X[:, 0]) + 0.3 * rng.standard_normal(500)
    prior = MixturePrior(1e-4, 1e-4, 1.0)
    t = mixture_threshold(prior.lam, prior.var0, prior.var1)

    # ACT
    fits = []
    for s in range(4):
        net = init_network([4, 3, 1], seed=s, noise_var=0.09)
        train(net, X, y, n_epochs=300, batch_size=50, lr=0.01, prior=prior, seed=s + 10)
        masks = prune(net, t)
        train(net, X, y, n_epochs=100, batch_size=50, lr=0.01, masks=masks, seed=s + 20)
        fits.append((bic(net, X, y), net))
    best = min(fits, key=lambda f: f[0])[1]

    # ASSERT
    np.testing.assert_array_equal(selected_inputs(best), [True, False, False, False])
