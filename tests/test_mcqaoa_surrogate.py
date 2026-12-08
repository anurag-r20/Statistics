from __future__ import annotations

from math import comb

import numpy as np
import pytest
from qkp_oracles import random_instance

from mcqaoa import surrogate as S
from mcqaoa.estimates import BinnedDOS, samc_two_stage
from mcqaoa.feasible import FeasibleSpace, feasible_costs


def fit_set(space: FeasibleSpace, y, w=None) -> S.FitData:
    """Every state of F_k once, with the given targets and weights (default uniform)."""
    w = np.full(space.size, 1.0 / space.size) if w is None else np.asarray(w) / np.sum(w)
    return S.FitData(X=space.bits(), y=np.asarray(y, dtype=float), w=w, costs=np.asarray(y, dtype=float),
                     regions=np.zeros(space.size, dtype=np.int64))


def random_quadratic(rng, n: int, pairs) -> S.Surrogate:
    return S.Surrogate(n=n, b0=float(rng.normal()), b=rng.normal(size=n), pairs=np.asarray(pairs, dtype=np.int64),
                       bij=rng.normal(size=len(pairs)), pattern="test")


# ---------------------------------------------------------------- evaluation


def test__surrogate__given_combos_or_bits__evaluates_the_same_values() -> None:
    # ARRANGE
    rng = np.random.default_rng(0)
    space = FeasibleSpace(7, 3)
    q = random_quadratic(rng, 7, [(0, 1), (2, 5), (3, 6)])

    # ACT / ASSERT
    assert np.allclose(q.on_combos(space.combos), q(space.bits()))


def test__surrogate__given_a_hand_state__returns_its_polynomial_value() -> None:
    """q = 1 + 2 x0 + 3 x2 + 5 x0 x2 at x = (1, 0, 1) is 11."""
    # ARRANGE
    q = S.Surrogate(n=3, b0=1.0, b=np.array([2.0, 0.0, 3.0]), pairs=np.array([[0, 2]]), bij=np.array([5.0]),
                    pattern="test")

    # ACT / ASSERT
    assert q(np.array([1, 0, 1]))[0] == pytest.approx(11.0)


# ---------------------------------------------------------------- the fit


@pytest.mark.parametrize("n,k", [(6, 2), (8, 2), (7, 1)], ids=["n6k2", "n8k2", "n7k1"])
def test__fit_surrogate__given_k_at_most_2_and_all_pairs__fits_any_function_exactly(n: int, k: int) -> None:
    """T4: for k <= 2 every function on F_k is a quadratic with all pairwise terms."""
    # ARRANGE
    space = FeasibleSpace(n, k)
    y = np.random.default_rng(1).random(space.size)

    # ACT
    q = S.fit_surrogate(fit_set(space, y), n, np.empty((0, 2)), "all")

    # ASSERT
    assert np.allclose(q.on_combos(space.combos), y, atol=1e-10)


def test__fit_surrogate__given_k2_and_pipe_pairs_only__cannot_fit_a_generic_function() -> None:
    """The pipe-edge fit is not exact for k = 2: two junctions with no pipe share b_0 + b_i + b_j."""
    # ARRANGE
    n, k = 6, 2
    space = FeasibleSpace(n, k)
    y = np.random.default_rng(2).random(space.size)

    # ACT
    q = S.fit_surrogate(fit_set(space, y), n, np.array([[0, 1], [2, 3]]), "pipe")

    # ASSERT
    assert not np.allclose(q.on_combos(space.combos), y, atol=1e-3)


@pytest.mark.parametrize("pattern", ["pipe", "all"])
def test__fit_surrogate__given_a_target_on_the_pattern__recovers_its_values(pattern: str) -> None:
    """Metamorphic: a target that is itself a quadratic on the pattern is fitted exactly, whatever the weights
    (the coefficients are aliased on F_k, so compare values)."""
    # ARRANGE
    rng = np.random.default_rng(3)
    n, k = 8, 3
    space = FeasibleSpace(n, k)
    pipes = np.array([[0, 1], [1, 2], [2, 5], [4, 7]])
    truth = random_quadratic(rng, n, pipes if pattern == "pipe" else S.all_pairs(n))
    y = truth.on_combos(space.combos)

    # ACT
    q = S.fit_surrogate(fit_set(space, y, rng.random(space.size)), n, pipes, pattern)

    # ASSERT
    assert np.allclose(q.on_combos(space.combos), y, atol=1e-9)


def test__fit_surrogate__given_lasso__keeps_the_pipes_and_respects_the_budget() -> None:
    # ARRANGE
    rng = np.random.default_rng(4)
    n, k = 8, 3
    space = FeasibleSpace(n, k)
    pipes = np.array([[0, 1], [1, 2], [2, 5]])
    y = rng.random(space.size)

    # ACT
    q = S.fit_surrogate(fit_set(space, y), n, pipes, "lasso", budget=2)

    # ASSERT
    pairs = {tuple(p) for p in q.pairs.tolist()}
    assert {tuple(p) for p in pipes.tolist()} <= pairs and len(pairs) <= len(pipes) + 2


def test__fit_surrogate__given_lasso_and_a_target_needing_one_extra_pair__selects_that_pair() -> None:
    """Oracle: y = pipe quadratic + 3 x_3 x_6 with (3, 6) off the pipes; the Lasso path's first pair is (3, 6)."""
    # ARRANGE
    rng = np.random.default_rng(5)
    n, k = 8, 3
    space = FeasibleSpace(n, k)
    pipes = np.array([[0, 1], [1, 2]])
    X = space.bits().astype(float)
    y = random_quadratic(rng, n, pipes).on_combos(space.combos) + 3.0 * X[:, 3] * X[:, 6]

    # ACT
    q = S.fit_surrogate(fit_set(space, y), n, pipes, "lasso", budget=1)

    # ASSERT
    assert [3, 6] in q.pairs.tolist()
    assert np.allclose(q.on_combos(space.combos), y, atol=1e-8)


def test__fit_surrogate__given_an_unknown_pattern__raises_value_error() -> None:
    # ARRANGE
    space = FeasibleSpace(5, 2)

    # ACT / ASSERT
    with pytest.raises(ValueError, match="pattern"):
        S.fit_surrogate(fit_set(space, np.zeros(space.size)), 5, np.empty((0, 2)), "cubic")


# ---------------------------------------------------------------- the fitting set from SAMC


def test__fit_data__given_an_estimate_without_samples__raises_value_error() -> None:
    # ARRANGE
    dos = BinnedDOS(levels=np.array([0.5]), log_g=np.zeros(2), e_low=0.0, e_high=1.0, source="samc")

    # ACT / ASSERT
    with pytest.raises(ValueError, match="samples"):
        S.fit_data(dos, 4, 2)


def test__fit_data__given_samc_samples__weights_every_visited_bin_alike_before_the_rank_factor() -> None:
    """With tau = 0 the weights of the distinct states in each visited bin sum to the same total."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(6), 10, 4)
    dos = samc_two_stage(inst, 200_000, seed=0, n_regions=20, thin=50)

    # ACT
    data = S.fit_data(dos, inst.n, inst.k, tau=0.0)

    # ASSERT
    totals = np.bincount(data.regions, weights=data.w)
    visited = totals[totals > 0]
    assert np.allclose(visited, visited[0]) and data.w.sum() == pytest.approx(1.0)


def test__fit_data__given_samc_samples__targets_lie_in_the_unit_interval_with_the_optimum_at_zero() -> None:
    # ARRANGE
    inst = random_instance(np.random.default_rng(7), 10, 4)
    dos = samc_two_stage(inst, 200_000, seed=1, n_regions=20, thin=50, tail_states=10)

    # ACT
    data = S.fit_data(dos, inst.n, inst.k)

    # ASSERT
    space = FeasibleSpace(inst.n, inst.k)
    best = int(np.argmin(data.costs))
    assert data.y.min() >= 0 and data.y.max() <= 1
    assert data.y[best] == pytest.approx(0.0)
    assert data.costs[best] == pytest.approx(feasible_costs(inst, space).min())
    assert len(data.y) <= comb(inst.n, inst.k)


def test__samc_two_stage__given_thin__leaves_the_estimate_unchanged() -> None:
    """Storing samples draws no random numbers, so the chain and its estimate are the same."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(8), 10, 4)

    # ACT
    plain = samc_two_stage(inst, 100_000, seed=2, n_regions=20, tail_states=10)
    thinned = samc_two_stage(inst, 100_000, seed=2, n_regions=20, tail_states=10, thin=25)

    # ASSERT
    assert np.array_equal(plain.log_g, thinned.log_g) and np.array_equal(plain.tail_costs, thinned.tail_costs)
    assert plain.samples is None and thinned.samples.shape == (4000, inst.k)


# ---------------------------------------------------------------- diagnostics


def test__diagnostics__given_q_equal_to_the_target__reports_a_perfect_fit_and_rank_zero() -> None:
    # ARRANGE
    rng = np.random.default_rng(9)
    n, k = 7, 3
    space = FeasibleSpace(n, k)
    truth = random_quadratic(rng, n, S.all_pairs(n))
    y = truth.on_combos(space.combos)
    optimal = y == y.min()

    # ACT
    d = S.diagnostics(truth, fit_set(space, y), y, optimal)

    # ASSERT
    assert d["r2"] == pytest.approx(1.0) and d["low_rms"] == pytest.approx(0.0, abs=1e-12)
    assert d["opt_rank"] == 0 and d["argmin_optimal"]
