from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from samplers import SGLD  # noqa: E402
from Stochastic_Gradient_MCMC import gaussian_prior_grad, logistic_loglik_grad, sgld  # noqa: E402


def run_gaussian_sgld(temperature: float, eps: float = 0.01, n_chains: int = 4000, burn: int = 300,
                      keep: int = 200, seed: int = 0):
    """Full-batch SGLD on theta | x ~ N(m, 1/lambda) with x_i ~ N(theta, 1), prior N(0, sigma0^2),
    run as n_chains independent coordinates. Returns the stored draws and (m, lambda)."""
    x = torch.linspace(-1.0, 2.0, 50, dtype=torch.float64)
    n, sigma0 = len(x), 2.0
    lam = n + 1.0 / sigma0 ** 2
    m = float(x.sum()) / lam
    theta = torch.zeros(n_chains, dtype=torch.float64, requires_grad=True)
    sampler = SGLD([theta], n_data=n, sigma0=sigma0, temperature=temperature,
                   generator=torch.Generator().manual_seed(seed))
    draws = []
    for t in range(burn + keep):
        loss = (0.5 * (theta[:, None] - x[None, :]) ** 2).mean(dim=1).sum()
        loss.backward()
        sampler.step(eps)
        theta.grad = None
        if t >= burn:
            draws.append(theta.detach().clone())
    return torch.stack(draws).numpy(), m, lam


@pytest.mark.parametrize("temperature", [1.0, 0.1])
def test__sgld_step__given_gaussian_target__matches_exact_constant_step_stationary_law(temperature) -> None:
    # ARRANGE: the Euler chain theta' - m = (1 - eps lam / 2)(theta - m) + sqrt(eps T) xi has stationary
    # mean m and variance T / (lam (1 - eps lam / 4)) (the HW7 inflation formula with no gradient noise).
    eps = 0.01

    # ACT
    draws, m, lam = run_gaussian_sgld(temperature, eps)

    # ASSERT
    expected_var = temperature / (lam * (1 - eps * lam / 4))
    assert abs(draws.mean() - m) < 0.01 * np.sqrt(expected_var) + 1e-4
    assert abs(draws.var() / expected_var - 1) < 0.03


def test__sgld_step__given_temperature__scales_stationary_variance_by_temperature() -> None:
    # ACT
    hot, _, _ = run_gaussian_sgld(1.0, seed=1)
    cold, _, _ = run_gaussian_sgld(0.25, seed=2)

    # ASSERT
    assert abs(cold.var() / hot.var() - 0.25) < 0.02


def test__sgld_step__given_same_noise_and_minibatches__reproduces_numpy_sgld_exactly() -> None:
    # ARRANGE: Bayesian logistic regression. The numpy sampler draws minibatch indices and then the
    # noise from one Generator; replaying that stream into the torch sampler must give the same path.
    rng = np.random.default_rng(0)
    n, d, b, eps, prior_var, seed, n_iter = 40, 3, 8, 1e-2, 4.0, 7, 100
    X = rng.standard_normal((n, d))
    y = (rng.uniform(size=n) < 0.5).astype(float)
    ref = sgld(gaussian_prior_grad(prior_var), logistic_loglik_grad(X, y), n, np.zeros(d), n_iter, b, eps, seed=seed)

    Xt, yt = torch.tensor(X), torch.tensor(y)
    theta = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    sampler = SGLD([theta], n_data=n, sigma0=np.sqrt(prior_var))
    stream = np.random.default_rng(seed)
    path = []

    # ACT
    for _ in range(n_iter):
        idx = torch.as_tensor(stream.integers(0, n, b))
        xi = torch.as_tensor(stream.standard_normal(d))
        logits = Xt[idx] @ theta
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt[idx])   # mean NLL
        loss.backward()
        sampler.step(eps, noise=[xi])
        theta.grad = None
        path.append(theta.detach().numpy().copy())

    # ASSERT
    np.testing.assert_allclose(np.array(path), ref.samples, rtol=1e-10, atol=1e-12)


def test__sgld_step__given_no_noise__is_gradient_descent_on_potential() -> None:
    # ARRANGE: U(theta) = N * mean NLL + ||theta||^2 / (2 sigma0^2); without noise one step is theta - eps/2 grad U.
    theta = torch.tensor([0.5, -1.0], dtype=torch.float64, requires_grad=True)
    sampler = SGLD([theta], n_data=10, sigma0=2.0)
    loss = (theta ** 2).sum() * 0.5          # mean NLL with gradient theta
    loss.backward()
    expected = theta.detach() - 0.5 * 0.1 * (10 * theta.detach() + theta.detach() / 4.0)

    # ACT
    sampler.step(0.1, add_noise=False)

    # ASSERT
    torch.testing.assert_close(theta.detach(), expected)


def test__sgld_energy__given_state__is_n_times_mean_nll_plus_prior_term() -> None:
    # ARRANGE
    theta = torch.tensor([3.0, 4.0], requires_grad=True)
    sampler = SGLD([theta], n_data=100, sigma0=5.0)

    # ACT / ASSERT
    assert sampler.energy(0.2) == pytest.approx(100 * 0.2 + 25.0 / 50.0)
