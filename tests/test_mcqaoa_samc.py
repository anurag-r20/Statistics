from __future__ import annotations

from itertools import combinations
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


def test__samc_feasible__given_any_run__records_the_highest_cost_visited() -> None:
    """Differential oracle: every stored sample is a visited state, so none can cost more than worst_cost, and the
    worst cost is a feasible cost."""
    # ARRANGE
    inst, E, levels = small_problem(3)

    # ACT
    r = samc_feasible(inst, levels, 30_000, thin=10, seed=3)

    # ASSERT
    assert r.sample_costs.max() <= r.worst_cost + 1e-12
    assert np.min(np.abs(E - r.worst_cost)) < 1e-9


def test__samc_feasible__given_energy_floor__never_visits_a_state_below_it() -> None:
    """The truncation experiment: with the floor at the 11th lowest cost, the 10 best placements are hidden."""
    # ARRANGE
    inst, E, levels = small_problem(1)
    floor = np.sort(E)[10]

    # ACT
    r = samc_feasible(inst, levels, N_ITERS, thin=7, seed=1, e_floor=floor)

    # ASSERT
    assert r.best_cost == pytest.approx(floor)
    assert r.sample_costs.min() >= floor - 1e-12


def test__samc_feasible__given_energy_floor__estimates_the_density_of_the_visible_states() -> None:
    """Pseudo-oracle: binned counts of the enumerated placements at or above the floor, up to the normalization,
    which still uses binom(n, k): log g is compared after removing the mean offset."""
    # ARRANGE
    inst, E, levels = small_problem(0)
    floor = np.sort(E)[10]
    expected = exact_log_g(E[E >= floor], levels)
    nonempty = np.isfinite(expected)

    # ACT
    r = samc_feasible(inst, levels, 2_000_000, seed=0, e_floor=floor)

    # ASSERT
    assert np.array_equal(r.visited, nonempty)
    diff = r.log_g[nonempty] - expected[nonempty]
    assert np.max(np.abs(diff - diff.mean())) < 0.25


def test__samc_feasible__given_infinite_floor__reproduces_the_run_without_a_floor() -> None:
    # ARRANGE
    inst, _, levels = small_problem(4)

    # ACT
    a = samc_feasible(inst, levels, 20_000, seed=9)
    b = samc_feasible(inst, levels, 20_000, seed=9, e_floor=-np.inf)

    # ASSERT
    assert np.array_equal(a.theta, b.theta)


def placements_at_or_below(inst, level: float) -> set[tuple[int, ...]]:
    """Pseudo-oracle: every placement of k sensors with cost <= level, by brute force over combinations."""
    out = set()
    for occupied in combinations(range(inst.n), inst.k):
        x = np.zeros(inst.n, dtype=np.int8)
        x[list(occupied)] = 1
        if cost(inst, x) <= level:
            out.add(occupied)
    return out


def lowest_placements(inst, count: int) -> tuple[set[tuple[int, ...]], float]:
    """Pseudo-oracle: the ``count`` cheapest placements and the next cost, by brute force over combinations."""
    rows = []
    for occupied in combinations(range(inst.n), inst.k):
        x = np.zeros(inst.n, dtype=np.int8)
        x[list(occupied)] = 1
        rows.append((cost(inst, x), occupied))
    rows.sort()
    return {occ for _, occ in rows[:count]}, rows[count][0]


def entries_per_state(x0, samples) -> dict[tuple[int, ...], int]:
    """Oracle for the archive's counts: the times the chain entered each state, from its full path (thin = 1)."""
    path = [tuple(sorted(int(i) for i in x0))] + [tuple(int(i) for i in s) for s in samples]
    out: dict[tuple[int, ...], int] = {}
    for t, state in enumerate(path):
        if t == 0 or state != path[t - 1]:
            out[state] = out.get(state, 0) + 1
    return out


def as_set(states) -> set[tuple[int, ...]]:
    return {tuple(int(i) for i in s) for s in states}


def test__samc_feasible__given_archive_level__archives_every_placement_at_or_below_it() -> None:
    """The census of E2's first exact tail: the six cheapest placements, found by the chain with exact costs."""
    # ARRANGE
    inst, E, levels = small_problem(2)
    level = float(np.sort(E)[5])
    expected = placements_at_or_below(inst, level)

    # ACT
    r = samc_feasible(inst, levels, N_ITERS, seed=2, archive_size=1000, archive_level=level)

    # ASSERT
    assert as_set(r.archive_states) == expected
    for s, c in zip(r.archive_states, r.archive_costs):
        x = np.zeros(inst.n, dtype=np.int8)
        x[s] = 1
        assert c == pytest.approx(cost(inst, x))
    assert r.archive_complete


def test__samc_feasible__given_archive_size__keeps_the_lowest_placements_sorted_by_cost() -> None:
    """The tail archive: with no level, the K cheapest distinct placements, and the (K + 1)-th cost as cutoff."""
    # ARRANGE
    inst, E, levels = small_problem(2)
    expected, next_cost = lowest_placements(inst, 10)

    # ACT
    r = samc_feasible(inst, levels, N_ITERS, seed=2, archive_size=10)

    # ASSERT
    assert len(r.archive_states) == 10
    assert as_set(r.archive_states) == expected
    assert np.all(np.diff(r.archive_costs) >= 0)
    assert r.archive_costs == pytest.approx(np.sort(E)[:10])
    assert r.archive_cutoff == pytest.approx(next_cost)
    assert not r.archive_complete


def test__samc_feasible__given_archive__leaves_the_chain_unchanged() -> None:
    """Archiving draws no random numbers, so the weights match the run without an archive exactly."""
    # ARRANGE
    inst, E, levels = small_problem(4)

    # ACT
    a = samc_feasible(inst, levels, 50_000, seed=3)
    b = samc_feasible(inst, levels, 50_000, seed=3, archive_size=20)
    c = samc_feasible(inst, levels, 50_000, seed=3, archive_size=1000, archive_level=float(np.median(E)))

    # ASSERT
    assert np.array_equal(a.theta, b.theta)
    assert np.array_equal(a.theta, c.theta)
    assert len(b.archive_states) == 20 and len(c.archive_states) > 0


def test__samc_feasible__given_archive__counts_the_entries_into_each_state() -> None:
    # ARRANGE
    inst, E, levels = small_problem(4)
    x0 = [0, 1, 2, 3]

    # ACT
    r = samc_feasible(inst, levels, 20_000, seed=5, x0=x0, thin=1, archive_size=E.size)
    expected = entries_per_state(x0, r.samples)

    # ASSERT
    assert as_set(r.archive_states) == set(expected)
    for s, n in zip(r.archive_states, r.archive_counts):
        assert n == expected[tuple(int(i) for i in s)]
    assert r.archive_complete


def test__samc_feasible__given_archive_too_small_for_its_level__reports_the_lowest_dropped_cost() -> None:
    # ARRANGE
    inst, E, levels = small_problem(4)
    expected, next_cost = lowest_placements(inst, 3)

    # ACT
    r = samc_feasible(inst, levels, N_ITERS, seed=3, archive_size=3, archive_level=float(E.max()))

    # ASSERT
    assert as_set(r.archive_states) == expected
    assert r.archive_cutoff == pytest.approx(next_cost)
    assert not r.archive_complete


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
    ({"archive_size": -1}, "archive_size"),
], ids=["decreasing-levels", "eta-too-small", "x0-wrong-size", "x0-repeated", "desired-wrong-size",
        "negative-archive-size"])
def test__samc_feasible__given_invalid_arguments__raises_value_error(kwargs: dict, match: str) -> None:
    # ARRANGE
    inst, _, levels = small_problem(0)
    args = {"levels": levels, "n_iters": 10, **kwargs}

    # ACT / ASSERT
    with pytest.raises(ValueError, match=match):
        samc_feasible(inst, **args)
