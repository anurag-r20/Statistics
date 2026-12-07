from __future__ import annotations

import numpy as np
import pytest

from mcqaoa.transforms import (
    concave_power,
    cumulative_counts,
    f_alpha,
    linear_rank,
    log_cumulative_interpolator,
    log_rank,
    multicanonical,
    scale_to_unit,
    threshold_oracle,
)


def random_costs(seed: int, N: int = 200) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=N)


# ---------------------------------------------------------------- counts and ranks


def test__cumulative_counts__given_hand_costs__counts_states_at_most_as_costly() -> None:
    """Known oracle: for costs (3, 1, 2, 2), G = (4, 1, 3, 3); the tied pair shares the larger count."""
    # ACT
    G = cumulative_counts([3.0, 1.0, 2.0, 2.0])

    # ASSERT
    assert G.tolist() == [4, 1, 3, 3]


def test__cumulative_counts__given_costs_equal_up_to_rounding__treats_them_as_tied() -> None:
    # ACT
    G = cumulative_counts([1.0, 1.0 + 1e-13, 2.0])

    # ASSERT
    assert G.tolist() == [2, 2, 3]


def test__log_rank__given_four_distinct_costs__is_log_count_over_log_size() -> None:
    """Known oracle: v = log(G) / log(4) with G = (1, 2, 3, 4) for costs (0, 1, 2, 3)."""
    # ACT
    v = log_rank([0.0, 1.0, 2.0, 3.0])

    # ASSERT
    assert v == pytest.approx(np.log([1, 2, 3, 4]) / np.log(4))


def test__log_rank__given_single_state__is_zero() -> None:
    # ACT / ASSERT
    assert log_rank([5.0]).tolist() == [0.0]


# ---------------------------------------------------------------- f_alpha (proposal Lean statements T2, T3)


@pytest.mark.parametrize("alpha", [0.3, 0.5, 1.0, 3.0, np.inf])
def test__multicanonical__given_random_costs__stays_in_unit_interval(alpha: float) -> None:
    # ACT
    f = multicanonical(random_costs(0), alpha)

    # ASSERT
    assert f.min() >= 0.0 and f.max() <= 1.0


@pytest.mark.parametrize("alpha", [0.3, 1.0, 3.0])
@pytest.mark.parametrize("seed", range(3))
def test__multicanonical__given_distinct_costs__preserves_strict_order(alpha: float, seed: int) -> None:
    """T2: C(x) < C(y) implies f(x) < f(y), so the optimum and the ranking are kept."""
    # ARRANGE
    E = random_costs(seed)

    # ACT
    f = multicanonical(E, alpha)

    # ASSERT
    order = np.argsort(E)
    assert np.all(np.diff(f[order]) > 0)


@pytest.mark.parametrize("phi", [np.exp, lambda e: e**3 + 7.0, lambda e: 1e6 * e - 3.0],
                         ids=["exp", "cube-plus-shift", "affine"])
def test__multicanonical__given_increasing_reparametrization__is_unchanged(phi) -> None:
    """T2, metamorphic: f computed from phi(C) equals f computed from C for strictly increasing phi.

    In floating point this needs phi to keep distinct costs farther apart than the tie tolerance (1e-9 of the
    range), so the costs are drawn from [1, 2], where every phi here has slope at least 1.
    """
    # ARRANGE
    E = 1.0 + np.random.default_rng(4).uniform(size=200)

    # ACT
    f_original, f_mapped = multicanonical(E, 1.0), multicanonical(phi(E), 1.0)

    # ASSERT
    assert f_mapped == pytest.approx(f_original)


def test__f_alpha__given_alpha_one__is_the_log_rank() -> None:
    # ARRANGE
    v = np.linspace(0, 1, 11)

    # ACT / ASSERT
    assert f_alpha(v, 1.0) == pytest.approx(v)


def test__f_alpha__given_large_alpha_and_unique_optimum__approaches_threshold_oracle() -> None:
    """T3: f_alpha -> 1{x not optimal} pointwise as alpha -> infinity."""
    # ARRANGE
    E = random_costs(5)

    # ACT
    f = multicanonical(E, 1e6)

    # ASSERT
    assert f == pytest.approx(threshold_oracle(E), abs=1e-6)


@pytest.mark.parametrize("alpha", [0.0, -1.0, np.nan], ids=["zero", "negative", "nan"])
def test__f_alpha__given_non_positive_alpha__raises_value_error(alpha: float) -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="positive"):
        f_alpha([0.5], alpha)


# ---------------------------------------------------------------- controls


def test__scale_to_unit__given_costs__maps_min_to_zero_and_max_to_one() -> None:
    # ACT
    e = scale_to_unit([2.0, 4.0, 3.0])

    # ASSERT
    assert e.tolist() == [0.0, 1.0, 0.5]


def test__scale_to_unit__given_constant_costs__returns_zeros() -> None:
    # ACT / ASSERT
    assert scale_to_unit([1.0, 1.0]).tolist() == [0.0, 0.0]


def test__concave_power__given_half__is_square_root_of_scaled_cost() -> None:
    # ACT / ASSERT
    assert concave_power([0.0, 1.0, 4.0], 0.5) == pytest.approx([0.0, 0.5, 1.0])


@pytest.mark.parametrize("p", [0.0, 1.5])
def test__concave_power__given_p_outside_unit_interval__raises_value_error(p: float) -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError):
        concave_power([0.0, 1.0], p)


def test__linear_rank__given_distinct_costs__is_evenly_spaced_by_rank() -> None:
    # ACT
    f = linear_rank([10.0, 30.0, 20.0, 40.0, 50.0])

    # ASSERT
    assert f == pytest.approx([0.0, 0.5, 0.25, 0.75, 1.0])


def test__threshold_oracle__given_tied_optima__marks_both_optimal() -> None:
    # ACT / ASSERT
    assert threshold_oracle([1.0, 3.0, 1.0, 2.0]).tolist() == [0.0, 1.0, 0.0, 1.0]


# ---------------------------------------------------------------- binned counts


def test__log_cumulative_interpolator__given_exact_bins__is_exact_at_the_levels() -> None:
    """Oracle: with exact bin counts, log G at each level equals log(#states with cost <= level)."""
    # ARRANGE
    E = random_costs(6, N=500)
    levels = np.linspace(E.min(), E.max(), 9)[1:-1]
    counts = np.bincount(np.searchsorted(levels, E, side="left"), minlength=levels.size + 1)
    with np.errstate(divide="ignore"):
        log_g = np.log(counts.astype(float))

    # ACT
    log_G = log_cumulative_interpolator(levels, log_g, E.min(), E.max())

    # ASSERT
    expected = np.log([np.sum(E <= u) for u in levels])
    assert log_G(levels) == pytest.approx(expected)
    assert log_G(E.min()) == pytest.approx(0.0)
    assert log_G(E.max() + 1.0) == pytest.approx(np.log(500))


def test__log_cumulative_interpolator__given_empty_bins__stays_nondecreasing_and_nonnegative() -> None:
    # ARRANGE
    levels = np.array([1.0, 2.0, 3.0])
    log_g = np.array([-np.inf, np.log(2.0), -np.inf, np.log(5.0)])

    # ACT
    values = log_cumulative_interpolator(levels, log_g, 0.5, 4.0)(np.linspace(0, 5, 101))

    # ASSERT
    assert np.all(np.diff(values) >= 0) and values.min() >= 0.0


def test__log_cumulative_interpolator__given_wrong_bin_count__raises_value_error() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="per subregion"):
        log_cumulative_interpolator([1.0, 2.0], [0.0, 0.0], 0.0, 3.0)


HAND_LEVELS = np.array([1.0, 2.0, 3.0])
HAND_LOG_G = np.log([1.0, 3.0, 4.0, 2.0])  # G = 1, 4, 8, 10 at the tops of the four subregions


def test__log_cumulative_interpolator__given_flat_rule__holds_log_G_at_zero_below_the_lowest_cost_seen() -> None:
    # ACT
    log_G = log_cumulative_interpolator(HAND_LEVELS, HAND_LOG_G, 0.5, 4.0, below="flat")

    # ASSERT
    assert log_G(np.array([-3.0, 0.0, 0.5])) == pytest.approx([0.0, 0.0, 0.0])


def test__log_cumulative_interpolator__given_linear_rule__continues_with_the_secant_over_three_visited_bins() -> None:
    """Known oracle: the lowest three visited bins top out at 1, 2 and 3, where G = 1, 4 and 8. The secant from
    (0.5, log 1) to (3, log 8) has slope log 8 / 2.5, so log G(0) = -0.5 log 8 / 2.5 = -log 8 / 5."""
    # ACT
    log_G = log_cumulative_interpolator(HAND_LEVELS, HAND_LOG_G, 0.5, 4.0, below="linear")

    # ASSERT
    assert log_G(0.0) == pytest.approx(-np.log(8.0) / 5)
    assert log_G(-2.0) == pytest.approx(-2.5 * np.log(8.0) / 2.5)


def test__log_cumulative_interpolator__given_either_rule__agrees_at_and_above_the_lowest_cost_seen() -> None:
    # ARRANGE
    E = np.linspace(0.5, 5.0, 46)

    # ACT
    flat = log_cumulative_interpolator(HAND_LEVELS, HAND_LOG_G, 0.5, 4.0, below="flat")(E)
    linear = log_cumulative_interpolator(HAND_LEVELS, HAND_LOG_G, 0.5, 4.0, below="linear")(E)

    # ASSERT
    assert linear == pytest.approx(flat)


def test__log_cumulative_interpolator__given_linear_rule_and_empty_bins__skips_them_in_the_slope() -> None:
    """Known oracle: with the second bin empty, the visited tops are 1, 3 and 4 (e_high), where G = 1, 5 and 7, so
    the secant over three visited bins runs from (0.5, 0) to (4, log 7)."""
    # ARRANGE
    log_g = np.array([0.0, -np.inf, np.log(4.0), np.log(2.0)])

    # ACT
    log_G = log_cumulative_interpolator(HAND_LEVELS, log_g, 0.5, 4.0, below="linear")

    # ASSERT
    assert log_G(-0.5) == pytest.approx(-1.0 * np.log(7.0) / 3.5)


def test__log_cumulative_interpolator__given_unknown_rule__raises_value_error() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="below must be one of"):
        log_cumulative_interpolator(HAND_LEVELS, HAND_LOG_G, 0.5, 4.0, below="quadratic")
