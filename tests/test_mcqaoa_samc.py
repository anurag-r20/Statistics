from __future__ import annotations

from math import comb, log

import numpy as np
import pytest
from qkp_oracles import random_instance
from scipy.special import logsumexp

from mcqaoa.feasible import FeasibleSpace, feasible_costs
from mcqaoa.instances import cost
from mcqaoa.samc import exact_log_g, samc_feasible, uniform_levels

N_ITERS = 400_000


def small_problem(seed: int = 0, n: int = 10, k: int = 4, n_regions: int = 8):
    """A random instance, its enumerated feasible costs and SAMC levels spanning them."""
    inst = random_instance(np.random.default_rng(seed), n=n, k=k)
    E = feasible_costs(inst, FeasibleSpace(n, k))
    return inst, E, uniform_levels(E.min(), E.max(), n_regions)


# ---------------------------------------------------------------- helpers


def test__uniform_levels__given_unit_range__splits_it_evenly() -> None:
    # ACT / ASSERT
    assert uniform_levels(0.0, 1.0, 4) == pytest.approx([0.25, 0.5, 0.75])


@pytest.mark.parametrize("args", [(0.0, 1.0, 1), (1.0, 1.0, 4)], ids=["one-region", "empty-range"])
def test__uniform_levels__given_invalid_input__raises_value_error(args) -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError):
        uniform_levels(*args)


def test__exact_log_g__given_hand_costs__bins_like_samc() -> None:
    """Known oracle: level 0.5 puts {0.1, 0.5} in E_1 (upper level included) and {0.6, 0.9, 1.0} in E_2."""
    # ACT
    log_g = exact_log_g([0.1, 0.5, 0.6, 0.9, 1.0], [0.5])

    # ASSERT
    assert log_g == pytest.approx(np.log([2.0, 3.0]))


# ---------------------------------------------------------------- the estimate


@pytest.mark.parametrize("seed", range(3))
def test__samc_feasible__given_small_instance__estimates_enumerated_density_of_states(seed: int) -> None:
    """Pseudo-oracle: the binned counts from enumerating all binom(10, 4) = 210 placements.

    Calibration (8 seeds, t0 = 1000): the largest error in log g was 0.17 at 4e5 steps, 0.11 at 4e6 and 0.026 at
    4e7, so the error falls with run length (no bias). 2e6 steps with a 0.25 tolerance keeps the test fast; the
    integration test below runs 4e7 steps with a 0.05 tolerance.
    """
    # ARRANGE
    inst, E, levels = small_problem(seed)
    expected = exact_log_g(E, levels)

    # ACT
    r = samc_feasible(inst, levels, 2_000_000, t0=1000, seed=seed)

    # ASSERT
    nonempty = np.isfinite(expected)
    assert np.array_equal(r.visited, nonempty)
    assert np.max(np.abs(r.log_g[nonempty] - expected[nonempty])) < 0.25


@pytest.mark.integration
def test__samc_feasible__given_long_run__estimates_density_of_states_to_five_hundredths() -> None:
    """Pseudo-oracle as above, with 4e7 steps: an error that does not shrink (a biased move or acceptance rule)
    cannot pass."""
    # ARRANGE
    inst, E, levels = small_problem(0)
    expected = exact_log_g(E, levels)

    # ACT
    r = samc_feasible(inst, levels, 40_000_000, t0=1000, seed=0)

    # ASSERT
    nonempty = np.isfinite(expected)
    assert np.max(np.abs(r.log_g[nonempty] - expected[nonempty])) < 0.05


def test__samc_feasible__given_long_run__finds_the_enumerated_optimum() -> None:
    # ARRANGE
    inst, E, levels = small_problem(1)

    # ACT
    r = samc_feasible(inst, levels, N_ITERS, seed=1)

    # ASSERT
    assert r.best_cost == pytest.approx(E.min())
    assert cost(inst, np.isin(np.arange(inst.n), r.best_state).astype(float)) == pytest.approx(r.best_cost)


def test__samc_feasible__given_uniform_desired__keeps_sum_of_theta_fixed() -> None:
    """T7: each update adds gamma (e_J - pi), whose entries sum to zero, so sum(theta) stays at its start, 0."""
    # ARRANGE
    inst, _, levels = small_problem(2)

    # ACT
    r = samc_feasible(inst, levels, 50_000, seed=2)

    # ASSERT
    assert r.theta.sum() == pytest.approx(0.0, abs=1e-8)


def test__log_g__given_any_run__sums_to_the_number_of_placements() -> None:
    # ARRANGE
    inst, _, levels = small_problem(0)

    # ACT
    r = samc_feasible(inst, levels, 20_000, seed=0)

    # ASSERT
    assert logsumexp(r.log_g[r.visited]) == pytest.approx(log(comb(inst.n, inst.k)))
    assert np.all(np.isneginf(r.log_g[~r.visited]))


def test__samc_feasible__given_thinning__stores_valid_states_with_their_true_costs() -> None:
    """Differential oracle: the running (incremental) cost of every stored state equals cost() recomputed."""
    # ARRANGE
    inst, _, levels = small_problem(3)

    # ACT
    r = samc_feasible(inst, levels, 30_000, burn_in=1000, thin=100, seed=3)

    # ASSERT
    assert r.samples.shape == (290, inst.k)
    assert all(len(set(s)) == inst.k and list(s) == sorted(s) for s in r.samples.tolist())
    X = np.zeros((len(r.samples), inst.n))
    X[np.repeat(np.arange(len(r.samples)), inst.k), r.samples.ravel()] = 1
    assert r.sample_costs == pytest.approx(cost(inst, X), abs=1e-9)
    assert r.sample_regions.tolist() == np.searchsorted(levels, r.sample_costs, side="left").tolist()


def test__samc_feasible__given_same_seed__is_reproducible() -> None:
    # ARRANGE
    inst, _, levels = small_problem(4)

    # ACT
    a, b = samc_feasible(inst, levels, 20_000, seed=9), samc_feasible(inst, levels, 20_000, seed=9)

    # ASSERT
    assert np.array_equal(a.theta, b.theta) and a.best_cost == b.best_cost


def test__flatness__given_converged_run__is_close_to_one() -> None:
    # ARRANGE
    inst, _, levels = small_problem(0)

    # ACT
    r = samc_feasible(inst, levels, N_ITERS, burn_in=N_ITERS // 2, seed=0)

    # ASSERT
    assert r.flatness > 0.8


@pytest.mark.parametrize("kwargs,match", [
    ({"levels": [1.0, 0.5]}, "increasing"),
    ({"eta": 0.4}, "eta"),
    ({"x0": [0, 1]}, "distinct"),
    ({"x0": [0, 0, 1, 2]}, "distinct"),
    ({"desired": [1.0, 2.0]}, "desired"),
], ids=["decreasing-levels", "eta-too-small", "x0-wrong-size", "x0-repeated", "desired-wrong-size"])
def test__samc_feasible__given_invalid_arguments__raises_value_error(kwargs: dict, match: str) -> None:
    # ARRANGE
    inst, _, levels = small_problem(0)
    args = {"levels": levels, "n_iters": 10, **kwargs}

    # ACT / ASSERT
    with pytest.raises(ValueError, match=match):
        samc_feasible(inst, **args)
