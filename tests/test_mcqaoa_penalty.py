from __future__ import annotations

import numpy as np
import pytest
from enumeration_solver import EnumerationSolver
from qkp_oracles import all_bitstrings, index_of, proposal_cost, random_instance

from mcqaoa import penalty as P
from mcqaoa.instances import QKPInstance


def proposal_objective(inst: QKPInstance):
    return lambda x: proposal_cost(inst.c, inst.edges.tolist(), inst.weights, x)


# ---------------------------------------------------------------- the full space


@pytest.mark.parametrize("seed", range(3))
def test__full_costs__given_random_instance__match_proposal_formula_at_every_index(seed: int) -> None:
    """Differential oracle: the Gray-code costs equal the proposal's formula for all 2^8 assignments."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(seed), n=8, k=3, negative_c=True)
    objective = proposal_objective(inst)

    # ACT
    C = P.full_costs(inst)

    # ASSERT
    expected = np.empty(2**8)
    for bits in all_bitstrings(8):
        expected[index_of(bits)] = objective(bits)
    assert C == pytest.approx(expected)


def test__hamming_weights__given_three_qubits__counts_ones_of_each_index() -> None:
    # ACT / ASSERT
    assert P.hamming_weights(3).tolist() == [0, 1, 1, 2, 1, 2, 2, 3]


def test__full_costs__given_too_many_qubits__raises_value_error() -> None:
    # ARRANGE
    inst = random_instance(np.random.default_rng(0), n=P.MAX_QUBITS + 1, k=2, p_edge=0.0)

    # ACT / ASSERT
    with pytest.raises(ValueError, match="exceeds"):
        P.full_costs(inst)


def test__transverse_field__given_three_qubits__equals_kronecker_sum() -> None:
    """Oracle: -(1/3)(X11 + 1X1 + 11X) built with Kronecker products, qubit i acting on bit i of the index."""
    # ARRANGE
    X, I2 = np.array([[0.0, 1.0], [1.0, 0.0]]), np.eye(2)
    terms = []
    for i in range(3):
        factors = [X if q == i else I2 for q in reversed(range(3))]  # leftmost factor is the highest bit
        M = factors[0]
        for f in factors[1:]:
            M = np.kron(M, f)
        terms.append(M)
    expected = -sum(terms) / 3

    # ACT
    op = P.transverse_field(3)

    # ASSERT
    assert op @ np.eye(8) == pytest.approx(expected)
    assert np.linalg.eigvalsh(expected)[0] == pytest.approx(-1.0)


def test__penalty_costs__given_feasible_states__leaves_cost_unchanged_for_any_rho() -> None:
    """Metamorphic: rho never changes C_rho on |x| = k, and raises it strictly elsewhere."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(1), n=6, k=2)
    C, w = P.full_costs(inst), P.hamming_weights(6)

    # ACT
    low, high = P.penalty_costs(C, w, 2, 0.5), P.penalty_costs(C, w, 2, 3.0)

    # ASSERT
    assert low[w == 2] == pytest.approx(C[w == 2])
    assert high[w == 2] == pytest.approx(C[w == 2])
    assert np.all(high[w != 2] > low[w != 2])


# ---------------------------------------------------------------- the exact threshold rho*


@pytest.mark.parametrize("seed", range(3))
def test__cardinality_minima__given_random_instance__match_enumeration_per_cardinality(seed: int) -> None:
    """Pseudo-oracle: the brute-force solver restricted to |x| = m, for every m."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(seed), n=8, k=3, negative_c=True)
    objective = proposal_objective(inst)

    # ACT
    minima = P.cardinality_minima(P.full_costs(inst), P.hamming_weights(8), 8)

    # ASSERT
    expected = [EnumerationSolver(objective, lambda x, m=m: sum(x) == m).run(8).objective_value for m in range(9)]
    assert minima == pytest.approx(expected)


@pytest.mark.parametrize("minima,k,expected", [
    ({0: 0.0, 1: 2.0, 2: 3.0}, 2, (1.0, 1)),
    ({1: 5.0, 2: 3.0, 3: 4.0}, 2, (-1.0, 3)),
    ([4.0, 1.0, 2.5, 0.0], 1, (0.25, 3)),
], ids=["binding-from-below", "non-binding", "array-input"])
def test__exact_threshold__given_hand_minima__returns_largest_scaled_drop(minima, k: int, expected) -> None:
    """Known oracle. Case 1: m=0 gives (3-0)/4 = 0.75, m=1 gives (3-2)/1 = 1. Case 2: (3-5)/1 = -2 and
    (3-4)/1 = -1. Case 3: m=0 gives (1-4)/1 = -3, m=2 gives (1-2.5)/1 = -1.5, m=3 gives (1-0)/4 = 0.25."""
    # ACT
    rho, m = P.exact_threshold(minima, k)

    # ASSERT
    assert (rho, m) == (pytest.approx(expected[0]), expected[1])


@pytest.mark.parametrize("seed", range(6))
def test__exact_threshold__given_random_instance__separates_feasible_from_infeasible_minimizers(seed: int) -> None:
    """T8: just above rho* every minimizer of C_rho is feasible; just below, none is (when rho* > 0)."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(seed), n=8, k=3, negative_c=seed % 2 == 1)
    C, w = P.full_costs(inst), P.hamming_weights(8)
    rho, _ = P.exact_threshold(P.cardinality_minima(C, w, 8), 3)

    # ACT
    above = P.penalty_costs(C, w, 3, max(rho, 0.0) + 1e-6)
    below = P.penalty_costs(C, w, 3, rho - 1e-6)

    # ASSERT
    assert np.all(w[np.isclose(above, above.min(), rtol=0, atol=1e-12)] == 3)
    if rho > 0:
        assert np.all(w[np.isclose(below, below.min(), rtol=0, atol=1e-12)] != 3)


@pytest.mark.parametrize("seed", range(5))
def test__pruned_threshold__given_true_lower_bound__equals_full_search(seed: int) -> None:
    """The pruned search stops early but returns the rho* of the search over every cardinality."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(seed), n=10, k=4, negative_c=seed % 2 == 0)
    C, w = P.full_costs(inst), P.hamming_weights(10)
    minima = P.cardinality_minima(C, w, 10)
    expected = P.exact_threshold(minima, 4)

    # ACT
    r = P.pruned_threshold(lambda m: minima[m], 10, 4, minima[4], C.min())

    # ASSERT
    assert (r.rho_star, r.m_star) == (pytest.approx(expected[0]), expected[1])
    assert all(r.minima[m] == pytest.approx(minima[m]) for m in r.minima)


def test__pruned_threshold__given_tight_bound__stops_before_the_far_cardinalities() -> None:
    """Known oracle: C*_k = 1 and C*_m = 0.5 for every m != k = 5, with lower bound 0.5. Distance 1 gives terms
    (1 - 0.5)/1 = 0.5, and the bound for distance 2 is (1 - 0.5)/4 = 0.125 <= 0.5, so only m = 4, 6 are solved."""
    # ARRANGE
    calls = []

    def minimum_at(m: int) -> float:
        calls.append(m)
        return 0.5

    # ACT
    r = P.pruned_threshold(minimum_at, 10, 5, 1.0, 0.5)

    # ASSERT
    assert r.rho_star == pytest.approx(0.5)
    assert sorted(calls) == [4, 6]


def test__pruned_threshold__given_maximum_two_away__keeps_searching_until_the_bound_allows_stopping() -> None:
    """Known oracle: k = 5, C*_5 = 1, C*_4 = C*_6 = 0.9 (terms 0.1) and C*_3 = C*_7 = 0 (terms 1/4), lower bound 0.
    After distance 1 the bound for distance 2 is (1 - 0)/4 = 0.25 > 0.1, so the search must go on; after distance
    2 the bound 1/9 < 0.25 stops it. rho* = 0.25 at m = 3 (found before m = 7)."""
    # ARRANGE
    table = {3: 0.0, 4: 0.9, 6: 0.9, 7: 0.0}
    calls = []

    def minimum_at(m: int) -> float:
        calls.append(m)
        return table.get(m, 0.5)

    # ACT
    r = P.pruned_threshold(minimum_at, 10, 5, 1.0, 0.0)

    # ASSERT
    assert (r.rho_star, r.m_star) == (pytest.approx(0.25), 3)
    assert sorted(calls) == [3, 4, 6, 7]


# ---------------------------------------------------------------- the worst-case bound rho_det (T9)


@pytest.mark.parametrize("seed", range(8))
def test__worst_case_threshold__given_random_instance__bounds_exact_threshold(seed: int) -> None:
    """T9: rho* <= rho_det, including instances with negative c_i."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(seed), n=9, k=seed % 7 + 1, negative_c=seed % 2 == 1)
    C, w = P.full_costs(inst), P.hamming_weights(9)

    # ACT
    rho_det = P.worst_case_threshold(inst)

    # ASSERT
    rho_star, _ = P.exact_threshold(P.cardinality_minima(C, w, 9), inst.k)
    assert rho_star <= rho_det + 1e-12


def test__worst_case_threshold__given_negative_demands__covers_case_where_max_c_w_fails() -> None:
    """Known oracle: n = 2, k = 1, c = (-1, -1), one pipe w = 0.5. C*_1 = -1, C*_2 = -2, C*_0 = 0.5, so
    rho* = max(-1 - 0.5, -1 + 2) = 1. The bound max(c_i, W_i) = 0.5 is too small; max(c_i, W_i - c_i) = 1.5."""
    # ARRANGE
    inst = QKPInstance(name="neg", n=2, k=1, linear=np.array([-1.5, -1.5]), edges=[(0, 1)], weights=[0.5],
                       constant=0.5)
    C, w = P.full_costs(inst), P.hamming_weights(2)

    # ACT
    rho_det = P.worst_case_threshold(inst)

    # ASSERT
    rho_star, _ = P.exact_threshold(P.cardinality_minima(C, w, 2), 1)
    assert rho_star == pytest.approx(1.0)
    assert np.max(np.maximum(inst.c, inst.degree_weight)) == pytest.approx(0.5)
    assert rho_det == pytest.approx(1.5)


@pytest.mark.parametrize("rho_star,span,expected", [
    (0.05, 1.0, "binding"),
    (1e-9, 1.0, "tied"),
    (-1e-9, 1.0, "tied"),
    (-0.01, 1.0, "slack"),
    (1e-9, 1e-5, "binding"),
], ids=["clearly-positive", "rounding-positive", "rounding-negative", "negative", "small-range"])
def test__threshold_regime__given_rho_star_and_range__classifies_relative_to_range(rho_star: float, span: float,
                                                                                    expected: str) -> None:
    # ACT / ASSERT
    assert P.threshold_regime(rho_star, span) == expected


# ---------------------------------------------------------------- the penalty arm's gap


def test__minimum_gap__given_penalty_arm_matrix_free__matches_dense_construction() -> None:
    """Differential oracle: the matrix-free transverse field with Lanczos (2^10 > DENSE_MAX states) against the
    dense Kronecker mixer with the dense eigensolver, on the same scaled penalty cost."""
    from mcqaoa.spectrum import DENSE_MAX, minimum_gap
    from mcqaoa.transforms import scale_to_unit

    # ARRANGE
    n = 10
    inst = random_instance(np.random.default_rng(6), n=n, k=4)
    w = P.hamming_weights(n)
    f = scale_to_unit(P.penalty_costs(P.full_costs(inst), w, 4, 0.3))
    dense = P.transverse_field(n) @ np.eye(2**n)
    assert 2**n > DENSE_MAX

    # ACT
    r = minimum_gap(P.transverse_field(n), f, grid=9)

    # ASSERT
    for s, g in zip(r.grid_s, r.grid_gaps):
        ev = np.linalg.eigvalsh((1 - s) * dense + np.diag(s * f))
        assert g == pytest.approx(ev[1] - ev[0], rel=1e-6), s
    assert r.gap <= r.grid_gaps.min() + 1e-12


# ---------------------------------------------------------------- kappa


def test__kappa__given_hand_values__is_feasible_span_over_penalty_span() -> None:
    # ACT / ASSERT
    assert P.kappa(3.0, 1.0, 11.0, 1.0) == pytest.approx(0.2)


def test__kappa__given_constant_penalty_cost__raises_value_error() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="constant"):
        P.kappa(1.0, 1.0, 2.0, 2.0)


def test__kappa_full__given_increasing_rho__never_increases() -> None:
    """Metamorphic: a larger penalty stretches the full range and leaves the feasible range alone."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(4), n=8, k=3)
    C, w = P.full_costs(inst), P.hamming_weights(8)

    # ACT
    values = [P.kappa_full(C, w, 3, rho) for rho in (0.1, 0.5, 1.0, 2.0, 8.0)]

    # ASSERT
    assert all(a >= b for a, b in zip(values, values[1:]))
    assert values[-1] < values[0]
