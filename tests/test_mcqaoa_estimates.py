from __future__ import annotations

import numpy as np
import pytest
from qkp_oracles import random_instance

from mcqaoa.estimates import archive_tail, cost_bounds, cutoff, exact_binned, samc_two_stage
from mcqaoa.feasible import FeasibleSpace, feasible_costs
from mcqaoa.transforms import multicanonical


def small_problem(seed: int = 0, n: int = 10, k: int = 4, negative_c: bool = False):
    inst = random_instance(np.random.default_rng(seed), n=n, k=k, negative_c=negative_c)
    return inst, feasible_costs(inst, FeasibleSpace(n, k))


# ---------------------------------------------------------------- bounds and the cutoff


@pytest.mark.parametrize("negative_c", [False, True], ids=["c>=0", "signed-c"])
def test__cost_bounds__given_random_instance__bracket_every_feasible_cost(negative_c: bool) -> None:
    """Pseudo-oracle: all binom(10, 4) placements enumerated."""
    # ARRANGE
    inst, E = small_problem(7, negative_c=negative_c)

    # ACT
    low, high = cost_bounds(inst)

    # ASSERT
    assert low <= E.min() + 1e-12 and E.max() <= high + 1e-12


def test__cutoff__given_hand_costs__returns_the_cost_above_the_hidden_states() -> None:
    """Known oracle: sorted costs (1, 2, 3, 4, 5); hiding the best two leaves 3 as the lowest visible cost."""
    # ACT / ASSERT
    assert cutoff([5.0, 1.0, 3.0, 2.0, 4.0], 2) == pytest.approx(3.0)


def test__cutoff__given_too_many_hidden__raises_value_error() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="hidden"):
        cutoff([1.0, 2.0], 2)


# ---------------------------------------------------------------- exact counts in bins


def test__exact_binned__given_costs__is_exact_at_the_bin_edges() -> None:
    # ARRANGE
    _, E = small_problem(1)

    # ACT
    dos = exact_binned(E, n_regions=10)

    # ASSERT
    assert (dos.e_low, dos.e_high) == (pytest.approx(E.min()), pytest.approx(E.max()))
    expected = np.log([np.sum(E <= u) for u in dos.levels])
    assert dos.log_G()(dos.levels) == pytest.approx(expected)


def test__transform__given_one_bin_per_state__reproduces_the_exact_transform() -> None:
    """Differential oracle: with a level at every cost, the interpolation knots are the exact counts, so the binned
    transform equals the per-state one (transforms.multicanonical)."""
    # ARRANGE
    _, E = small_problem(2)
    levels = np.unique(E)[1:-1]
    dos = exact_binned(E, levels=levels)

    # ACT
    f = dos.transform(E, alpha=1.0)

    # ASSERT
    assert f == pytest.approx(multicanonical(E, 1.0))


def test__transform__given_coarse_bins__removes_the_jump_from_one_to_two_states() -> None:
    """With 4 bins the second-best state gets log G below log 2, so f at the second-best state falls below its
    exact value log 2 / log |F|."""
    # ARRANGE
    _, E = small_problem(2)
    second = np.argsort(E)[1]

    # ACT
    f = exact_binned(E, n_regions=4).transform(E, alpha=1.0)

    # ASSERT
    assert f[np.argmin(E)] == pytest.approx(0.0)
    assert f[second] < np.log(2) / np.log(E.size)


def test__exact_binned__given_floor__counts_only_the_visible_states() -> None:
    # ARRANGE
    _, E = small_problem(3)
    floor = cutoff(E, 10)

    # ACT
    dos = exact_binned(E, n_regions=10, e_floor=floor)

    # ASSERT
    assert dos.e_low == pytest.approx(floor)
    assert np.exp(dos.log_g[np.isfinite(dos.log_g)]).sum() == pytest.approx(np.sum(E >= floor))


@pytest.mark.parametrize("hidden", [5, 20])
def test__transform__given_flat_rule__ties_the_hidden_states_with_the_cutoff_state(hidden: int) -> None:
    # ARRANGE
    _, E = small_problem(4)
    floor = cutoff(E, hidden)

    # ACT
    f = exact_binned(E, n_regions=10, e_floor=floor).transform(E, below="flat")

    # ASSERT
    assert np.sum(f == 0.0) == np.sum(E <= floor)


def test__transform__given_linear_rule__keeps_the_hidden_states_in_cost_order_with_a_unique_minimum() -> None:
    # ARRANGE
    _, E = small_problem(4)
    floor = cutoff(E, 20)
    hidden = np.flatnonzero(E <= floor)

    # ACT
    f = exact_binned(E, n_regions=10, e_floor=floor).transform(E, below="linear")

    # ASSERT
    order = hidden[np.argsort(E[hidden])]
    assert np.all(np.diff(f[order]) > 0)
    assert np.sum(f == 0.0) == 1 and f[np.argmin(E)] == 0.0


# ---------------------------------------------------------------- the exact tail


def per_state_rank(E: np.ndarray) -> np.ndarray:
    """Oracle: v = log #{C <= E} / log |F| for every state (ties share the larger count), by counting."""
    return np.array([np.log(np.sum(E <= e)) for e in E]) / np.log(E.size)


@pytest.mark.parametrize("bins", [1, 3, 5])
def test__transform__given_exact_tail__matches_the_per_state_transform_up_to_the_tail_top(bins: int) -> None:
    # ARRANGE
    _, E = small_problem(3)
    dos = exact_binned(E, n_regions=20, tail_bins=bins)
    inside = E <= dos.tail_level

    # ACT
    f = dos.transform(E)

    # ASSERT
    assert dos.tail_level == pytest.approx(dos.bin_top(bins))
    assert f[inside] == pytest.approx(per_state_rank(E)[inside])


def test__transform__given_exact_tail__matches_the_binned_transform_above_the_next_bin_edge() -> None:
    # ARRANGE
    _, E = small_problem(3)
    binned, tailed = exact_binned(E, n_regions=20), exact_binned(E, n_regions=20, tail_bins=2)
    above = E > binned.bin_top(3)

    # ACT
    f_binned, f_tailed = binned.transform(E), tailed.transform(E)

    # ASSERT
    assert f_tailed[above] == pytest.approx(f_binned[above])


def test__transform__given_exact_tail__restores_the_jump_from_one_to_two_states() -> None:
    """Known oracle: with a unique optimum and a unique second-best state, f_(2) - f_(1) = log 2 / log |F|."""
    # ARRANGE
    _, E = small_problem(3)
    sorted_E = np.sort(E)
    assert sorted_E[0] < sorted_E[1] < sorted_E[2]  # precondition of the oracle
    dos = exact_binned(E, n_regions=20, tail_bins=3)
    assert np.sum(E <= dos.tail_level) >= 2

    # ACT
    f = np.sort(dos.transform(E))

    # ASSERT
    assert f[1] - f[0] == pytest.approx(np.log(2) / np.log(E.size))


@pytest.mark.parametrize("bins", [1, 4])
def test__log_G__given_exact_tail__is_nondecreasing_in_cost(bins: int) -> None:
    # ARRANGE
    _, E = small_problem(8)
    dos = exact_binned(E, n_regions=12, tail_bins=bins)
    grid = np.linspace(E.min(), E.max(), 2001)

    # ACT
    values = dos.log_G()(grid)

    # ASSERT
    assert np.all(np.diff(values) >= -1e-12)


@pytest.mark.parametrize("archived,cut,level,expected,top", [
    ([0.0, 1.0, 2.0], 3.0, np.inf, [0.0, 1.0, 2.0], 3.0),
    ([0.0, 1.0, 2.0], 2.0, np.inf, [0.0, 1.0], 2.0),
    ([0.0, 1.0, 2.0], np.inf, 2.5, [0.0, 1.0, 2.0], 2.5),
    ([0.0, 1.0, 2.0], np.inf, 1.5, [0.0, 1.0], 1.5),
    ([2.0, 0.0, 1.0], np.inf, np.inf, [0.0, 1.0, 2.0], 2.0),
], ids=["dropped-above", "tie-at-the-cutoff", "census-complete", "census-above-the-level", "nothing-dropped"])
def test__archive_tail__given_hand_archives__keeps_the_states_below_the_cutoff(archived, cut, level, expected,
                                                                              top) -> None:
    """Hand oracle: the tail is every archived cost strictly below the cutoff (a tie there may be partial) and at
    or below the level; its top is the lower of the two, or the highest cost if neither is finite."""
    # ACT
    tail, tail_top = archive_tail(archived, cut, level, tol=1e-9)

    # ASSERT
    assert tail == pytest.approx(expected)
    assert tail_top == pytest.approx(top, abs=1e-8)


@pytest.mark.parametrize("states", [1, 5, 30])
def test__transform__given_tail_states__matches_the_per_state_transform_on_the_lowest_states(states: int) -> None:
    # ARRANGE
    _, E = small_problem(3)
    dos = exact_binned(E, n_regions=20, tail_states=states)
    lowest = E <= np.sort(E)[states - 1]

    # ACT
    f = dos.transform(E)

    # ASSERT
    assert len(dos.tail_costs) == states  # distinct costs, so no tie at the cutoff
    assert f[lowest] == pytest.approx(per_state_rank(E)[lowest])


def test__transform__given_two_tail_states__restores_the_jump_from_one_to_two_states() -> None:
    """Known oracle: f_(2) - f_(1) = log 2 / log |F| with a unique optimum and second-best state."""
    # ARRANGE
    _, E = small_problem(3)
    dos = exact_binned(E, n_regions=20, tail_states=2)

    # ACT
    f = np.sort(dos.transform(E))

    # ASSERT
    assert f[1] - f[0] == pytest.approx(np.log(2) / np.log(E.size))


@pytest.mark.parametrize("states", [3, 50])
def test__log_G__given_tail_states__is_nondecreasing_in_cost(states: int) -> None:
    # ARRANGE
    _, E = small_problem(8)
    dos = exact_binned(E, n_regions=12, tail_states=states)
    grid = np.linspace(E.min(), E.max(), 2001)

    # ACT
    values = dos.log_G()(grid)

    # ASSERT
    assert np.all(np.diff(values) >= -1e-12)


def test__exact_binned__given_tail_bins_and_tail_states__raises_value_error() -> None:
    # ARRANGE
    _, E = small_problem(3)

    # ACT / ASSERT
    with pytest.raises(ValueError, match="not both"):
        exact_binned(E, tail_bins=2, tail_states=10)


# ---------------------------------------------------------------- SAMC in two stages


def test__samc_two_stage__given_small_instance__finds_the_optimum_and_matches_exact_counts() -> None:
    """Pseudo-oracle: exact counts in the same bins. SAMC is given no cost range; stage 1 finds it."""
    # ARRANGE
    inst, E = small_problem(5)

    # ACT
    dos = samc_two_stage(inst, budget=2_000_000, seed=0, n_regions=8)

    # ASSERT
    assert dos.e_low == pytest.approx(E.min())
    assert dos.steps == 2_200_000
    expected = exact_binned(E, levels=dos.levels).log_g
    nonempty = np.isfinite(expected)
    assert np.array_equal(np.isfinite(dos.log_g), nonempty)
    assert np.max(np.abs(dos.log_g[nonempty] - expected[nonempty])) < 0.25


def test__samc_two_stage__given_floor__never_sees_the_hidden_states() -> None:
    # ARRANGE
    inst, E = small_problem(6)
    floor = cutoff(E, 10)

    # ACT
    dos = samc_two_stage(inst, budget=200_000, seed=1, n_regions=8, e_floor=floor)

    # ASSERT
    assert dos.e_low == pytest.approx(floor)


def test__samc_two_stage__given_tiny_budget__raises_value_error() -> None:
    # ARRANGE
    inst, _ = small_problem(0)

    # ACT / ASSERT
    with pytest.raises(ValueError, match="budget"):
        samc_two_stage(inst, budget=5, seed=0)


def test__samc_two_stage__given_census__finds_every_tail_state_and_keeps_the_chain() -> None:
    """Pseudo-oracle: the enumerated costs at or below the top of the lowest three bins. The census draws no
    random numbers, so the estimate equals the run without one."""
    # ARRANGE
    inst, E = small_problem(5)

    # ACT
    plain = samc_two_stage(inst, budget=400_000, seed=2, n_regions=12)
    tailed = samc_two_stage(inst, budget=400_000, seed=2, n_regions=12, census_bins=3)

    # ASSERT
    assert np.array_equal(plain.log_g, tailed.log_g)
    expected = np.sort(E[E <= tailed.tail_level + 1e-12])
    assert np.sort(tailed.tail_costs) == pytest.approx(expected)


@pytest.mark.parametrize("states", [10, 40])
def test__samc_two_stage__given_tail_states__archives_the_lowest_states_and_keeps_the_chain(states: int) -> None:
    """Pseudo-oracle: the exact tail of the same size (the archive's limit). The archive draws no random numbers,
    so the estimate equals the run without one."""
    # ARRANGE
    inst, E = small_problem(5)
    expected = exact_binned(E, tail_states=states)

    # ACT
    plain = samc_two_stage(inst, budget=400_000, seed=2, n_regions=12)
    tailed = samc_two_stage(inst, budget=400_000, seed=2, n_regions=12, tail_states=states)

    # ASSERT
    assert np.array_equal(plain.log_g, tailed.log_g)
    assert tailed.tail_costs == pytest.approx(expected.tail_costs)
    assert tailed.tail_level == pytest.approx(expected.tail_level, abs=1e-6)
    assert len(tailed.tail_counts) == len(tailed.tail_costs) and np.all(tailed.tail_counts >= 1)


def test__samc_two_stage__given_census_bins_and_tail_states__raises_value_error() -> None:
    # ARRANGE
    inst, _ = small_problem(0)

    # ACT / ASSERT
    with pytest.raises(ValueError, match="not both"):
        samc_two_stage(inst, budget=1000, seed=0, census_bins=2, tail_states=10)
