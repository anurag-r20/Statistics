from __future__ import annotations

import numpy as np
import pytest

from mcqaoa.training import Budget, BudgetExhausted, cobyla, spsa, tqa_scan

TARGET = np.array([0.6, -0.4, 1.1, 0.2])


def noisy_quadratic(sigma: float, seed: int = 0):
    """L(theta) = |theta - TARGET|^2 plus N(0, sigma^2) noise; reports the noise variance."""
    rng = np.random.default_rng(seed)

    def loss(theta):
        return float(np.sum((theta - TARGET) ** 2) + sigma * rng.standard_normal()), sigma ** 2

    return loss


# ---------------------------------------------------------------- the budget


def test__budget__given_its_limit__counts_and_then_raises() -> None:
    # ARRANGE
    budget = Budget(lambda th: (float(th.sum()), 0.0), 3)

    # ACT
    values = [budget(np.ones(2))[0] for _ in range(3)]

    # ASSERT
    assert values == [2.0, 2.0, 2.0] and budget.used == 3 and budget.left == 0
    with pytest.raises(BudgetExhausted):
        budget(np.ones(2))


def test__budget__given_a_zero_limit__raises_value_error() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="budget"):
        Budget(lambda th: (0.0, 0.0), 0)


def test__tqa_scan__given_a_deterministic_loss__picks_the_lowest_step() -> None:
    """Oracle: the loss (dt - 2)^2 on the grid (0.5, 1, 2, 4) is lowest at dt = 2; one evaluation per step."""
    # ARRANGE
    budget = Budget(lambda th: (float((th[0] - 2.0) ** 2), 0.0), 10)

    # ACT
    theta, dt = tqa_scan(budget, lambda d: np.array([d, 0.0]), [0.5, 1.0, 2.0, 4.0])

    # ASSERT
    assert dt == 2.0 and theta.tolist() == [2.0, 0.0] and budget.used == 4


# ---------------------------------------------------------------- SPSA and SGLD


def test__spsa__given_a_noisy_quadratic__gets_close_to_the_minimum() -> None:
    """Robbins-Monro convergence: 2000 evaluations bring the iterate within 0.1 of the minimizer."""
    # ARRANGE
    budget = Budget(noisy_quadratic(0.01), 2000)

    # ACT
    res = spsa(budget, np.zeros(4), np.random.default_rng(1), c=0.1, step0=0.1)

    # ASSERT
    assert np.linalg.norm(res.theta - TARGET) < 0.1


def test__spsa__given_a_budget__spends_all_of_it_in_pairs() -> None:
    """Calibration and every iteration use two evaluations; an odd remainder is left unspent."""
    # ARRANGE
    budget = Budget(noisy_quadratic(0.0), 101)

    # ACT
    res = spsa(budget, np.zeros(4), np.random.default_rng(2), calibration=5)

    # ASSERT
    assert res.evals == 100 and res.iterations == 45 and len(res.losses) == 100


def test__spsa__given_no_temperature__records_no_temperatures() -> None:
    # ACT
    res = spsa(Budget(noisy_quadratic(0.0), 50), np.zeros(4), np.random.default_rng(3))

    # ASSERT
    assert res.temperature.size == 0 and res.effective_temperature.size == 0


def test__sgld__given_t0__uses_the_logarithmic_schedule() -> None:
    """T_t = T0 / ln(t + e) for t = 1, 2, ...; the effective temperature adds eps_t Var(g_t) / 2 >= 0."""
    # ARRANGE
    budget = Budget(noisy_quadratic(0.05), 60)

    # ACT
    res = spsa(budget, np.zeros(4), np.random.default_rng(4), T0=0.02, calibration=5)

    # ASSERT
    t = np.arange(1, res.iterations + 1)
    assert np.allclose(res.temperature, 0.02 / np.log(t + np.e))
    assert np.all(res.effective_temperature > res.temperature)


def test__sgld__given_the_same_seed__differs_from_spsa_only_by_the_injected_noise() -> None:
    """With a noiseless loss and T0 -> 0 the Langevin recursion reduces to SPSA (metamorphic relation)."""
    # ARRANGE
    loss = noisy_quadratic(0.0)

    # ACT
    plain = spsa(Budget(loss, 200), np.zeros(4), np.random.default_rng(5))
    cold = spsa(Budget(loss, 200), np.zeros(4), np.random.default_rng(5), T0=1e-30)

    # ASSERT: the noise draws shift later perturbation signs, so compare where both end, not the paths
    assert np.linalg.norm(plain.theta - cold.theta) < 0.05


# ---------------------------------------------------------------- COBYLA


def test__cobyla__given_a_noiseless_quadratic__finds_the_minimum() -> None:
    # ARRANGE
    budget = Budget(noisy_quadratic(0.0), 400)

    # ACT
    res = cobyla(budget, np.zeros(4), rhobeg=0.3)

    # ASSERT
    assert np.linalg.norm(res.theta - TARGET) < 1e-3


def test__cobyla__given_a_noisy_loss__restarts_until_the_budget_is_spent() -> None:
    """On a noisy loss COBYLA stops early; the restarts spend the rest of the budget (to within one restart)."""
    # ARRANGE
    budget = Budget(noisy_quadratic(0.05), 300)

    # ACT
    res = cobyla(budget, np.zeros(4), rhobeg=0.1, min_restart=20)

    # ASSERT
    assert res.evals > 280 and res.iterations >= 1
    assert min(res.losses) == pytest.approx(min(budget.values))
