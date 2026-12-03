from __future__ import annotations

import numpy as np
import pytest

from metrics import (
    accuracy,
    aurc,
    brier,
    ece,
    high_confidence_errors,
    nll,
    pad_probs,
    paired_bootstrap,
    risk_coverage,
    selective_at_threshold,
    selective_error_at_coverage,
    summary,
    threshold_for_coverage,
    threshold_for_risk,
)


def hand_example():
    """Four questions; the second has only two choices (padded with a zero).
    Predictions 0, 1, 0, 2 against labels 0, 0, 1, 2: correct, wrong, wrong, correct.
    Confidences 0.7, 0.6, 0.5, 0.8."""
    probs = np.array([[0.7, 0.2, 0.1], [0.4, 0.6, 0.0], [0.5, 0.25, 0.25], [0.1, 0.1, 0.8]])
    labels = np.array([0, 0, 1, 2])
    return probs, labels


# ---------------------------------------------------------------- point metrics


def test__accuracy__given_hand_example__returns_half() -> None:
    # ARRANGE
    probs, labels = hand_example()

    # ACT
    acc = accuracy(probs, labels)

    # ASSERT
    assert acc == 0.5


def test__nll__given_hand_example__returns_mean_negative_log_of_correct_probabilities() -> None:
    # ARRANGE
    probs, labels = hand_example()

    # ACT
    value = nll(probs, labels)

    # ASSERT: probabilities of the correct choices are 0.7, 0.4, 0.25, 0.8.
    assert value == pytest.approx(-np.mean(np.log([0.7, 0.4, 0.25, 0.8])))


def test__brier__given_hand_example__matches_hand_sum_of_squares() -> None:
    # ARRANGE
    probs, labels = hand_example()

    # ACT
    value = brier(probs, labels)

    # ASSERT: rows give 0.14, 0.72, 0.875 and 0.06; the zero padding adds nothing.
    assert value == pytest.approx((0.14 + 0.72 + 0.875 + 0.06) / 4)


def test__ece__given_two_bins__puts_half_in_lower_bin_and_matches_hand_value() -> None:
    # ARRANGE: bins (0, 0.5] and (0.5, 1]. Bin 0 holds confidence 0.5 (wrong); bin 1 holds
    # 0.7 (right), 0.6 (wrong), 0.8 (right) with accuracy 2/3 and mean confidence 0.7.
    probs, labels = hand_example()

    # ACT
    value = ece(probs, labels, n_bins=2)

    # ASSERT
    assert value == pytest.approx(0.25 * 0.5 + 0.75 * abs(2 / 3 - 0.7))


def test__ece__given_one_question_per_bin__returns_mean_absolute_gap() -> None:
    # ARRANGE
    probs, labels = hand_example()

    # ACT
    value = ece(probs, labels, n_bins=15)

    # ASSERT: gaps |1 - 0.7|, |0 - 0.6|, |0 - 0.5|, |1 - 0.8|, each with weight 1/4.
    assert value == pytest.approx((0.3 + 0.6 + 0.5 + 0.2) / 4)


def test__ece__given_perfectly_calibrated_bins__returns_zero() -> None:
    # ARRANGE: ten questions at confidence 0.8 (two-choice), eight of them correct.
    probs = np.tile([0.8, 0.2], (10, 1))
    labels = np.array([0] * 8 + [1] * 2)

    # ACT
    value = ece(probs, labels)

    # ASSERT
    assert value == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- selective answering


def test__risk_coverage__given_hand_example__returns_cumulative_error_rates() -> None:
    # ARRANGE: by confidence 0.8 (right), 0.7 (right), 0.6 (wrong), 0.5 (wrong).
    probs, labels = hand_example()

    # ACT
    coverage, risk = risk_coverage(probs, labels)

    # ASSERT
    np.testing.assert_allclose(coverage, [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(risk, [0.0, 0.0, 1 / 3, 0.5])


def test__aurc__given_hand_example__returns_mean_risk() -> None:
    # ARRANGE
    probs, labels = hand_example()

    # ACT
    value = aurc(probs, labels)

    # ASSERT
    assert value == pytest.approx((0 + 0 + 1 / 3 + 1 / 2) / 4)


@pytest.mark.parametrize("coverage, expected", [(0.5, 0.0), (0.75, 1 / 3), (0.8, 0.5), (1.0, 0.5)])
def test__selective_error_at_coverage__given_coverage__answers_ceil_of_coverage_times_n(coverage, expected) -> None:
    # ARRANGE
    probs, labels = hand_example()

    # ACT
    value = selective_error_at_coverage(probs, labels, coverage)

    # ASSERT
    assert value == pytest.approx(expected)


def test__threshold_for_coverage__given_half__returns_second_highest_confidence() -> None:
    # ARRANGE
    probs, _ = hand_example()

    # ACT
    tau = threshold_for_coverage(probs, 0.5)

    # ASSERT
    assert tau == 0.7


@pytest.mark.parametrize("target, expected", [(0.0, 0.7), (0.4, 0.6), (0.5, 0.5)])
def test__threshold_for_risk__given_target__returns_largest_coverage_meeting_it(target, expected) -> None:
    # ARRANGE: answering down to 0.7 gives risk 0, to 0.6 gives 1/3, to 0.5 gives 1/2.
    probs, labels = hand_example()

    # ACT
    tau = threshold_for_risk(probs, labels, target)

    # ASSERT
    assert tau == expected


def test__threshold_for_risk__given_unreachable_target__abstains_on_everything() -> None:
    # ARRANGE: the most confident prediction is wrong, so no threshold has zero risk.
    probs = np.array([[0.1, 0.9], [0.8, 0.2]])
    labels = np.array([0, 0])

    # ACT
    tau = threshold_for_risk(probs, labels, 0.0)

    # ASSERT
    assert tau == np.inf


def test__selective_at_threshold__given_threshold__reports_answered_fraction_and_error() -> None:
    # ARRANGE
    probs, labels = hand_example()

    # ACT
    res = selective_at_threshold(probs, labels, 0.6)

    # ASSERT: answers 0.8, 0.7, 0.6 with one error.
    assert res["n_answered"] == 3
    assert res["frac_answered"] == 0.75
    assert res["error_answered"] == pytest.approx(1 / 3)


def test__selective_at_threshold__given_threshold_above_all__answers_none() -> None:
    # ARRANGE
    probs, labels = hand_example()

    # ACT
    res = selective_at_threshold(probs, labels, 0.95)

    # ASSERT
    assert res["n_answered"] == 0
    assert np.isnan(res["error_answered"])


def test__high_confidence_errors__given_threshold__counts_confident_and_wrong() -> None:
    # ARRANGE
    probs, labels = hand_example()

    # ACT
    res = high_confidence_errors(probs, labels, 0.6)

    # ASSERT
    assert (res["n_confident"], res["n_confident_wrong"]) == (3, 1)


# ---------------------------------------------------------------- summaries and comparisons


def test__summary__given_hand_example__agrees_with_individual_metrics() -> None:
    # ARRANGE
    probs, labels = hand_example()

    # ACT
    s = summary(probs, labels)

    # ASSERT
    assert s["n"] == 4
    assert s["accuracy"] == accuracy(probs, labels)
    assert s["selective_error@0.8"] == pytest.approx(0.5)
    assert s["selective_error@0.9"] == pytest.approx(0.5)


def test__paired_bootstrap__given_identical_methods__returns_zero_difference_and_interval() -> None:
    # ARRANGE
    probs, labels = hand_example()

    # ACT
    res = paired_bootstrap(nll, probs, probs.copy(), labels, n_boot=200, seed=1)

    # ASSERT
    assert res["diff"] == 0.0
    assert (res["lo"], res["hi"], res["se"]) == (0.0, 0.0, 0.0)


def test__paired_bootstrap__given_uniformly_better_method__interval_excludes_zero() -> None:
    # ARRANGE: A puts 0.9 on the correct choice everywhere; B puts 0.6.
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 300)
    a = np.where(labels[:, None] == np.arange(2), 0.9, 0.1)
    b = np.where(labels[:, None] == np.arange(2), 0.6, 0.4)

    # ACT
    res = paired_bootstrap(nll, a, b, labels, n_boot=300, seed=2)

    # ASSERT: every question's loss is lower under A, so every replicate difference is negative.
    assert res["diff"] == pytest.approx(np.log(0.6) - np.log(0.9))
    assert res["hi"] < 0


def test__paired_bootstrap__given_same_seed__is_reproducible() -> None:
    # ARRANGE
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 3, 100)
    a = rng.dirichlet(np.ones(3), 100)
    b = rng.dirichlet(np.ones(3), 100)

    # ACT
    r1 = paired_bootstrap(brier, a, b, labels, n_boot=100, seed=7)
    r2 = paired_bootstrap(brier, a, b, labels, n_boot=100, seed=7)

    # ASSERT
    assert r1 == r2


def test__pad_probs__given_ragged_rows__pads_with_zeros() -> None:
    # ARRANGE
    rows = [[0.5, 0.5], [0.2, 0.3, 0.5]]

    # ACT
    out = pad_probs(rows)

    # ASSERT
    np.testing.assert_allclose(out, [[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
