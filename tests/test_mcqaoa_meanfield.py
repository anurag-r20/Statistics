from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pytest

from mcqaoa import meanfield as MF
from mcqaoa.feasible import FeasibleSpace, XYMixer, complete_pairs
from mcqaoa.transforms import multicanonical, scale_to_unit


def tridiagonal(model: MF.ReducedModel, f: np.ndarray, s: float) -> np.ndarray:
    H = np.diag((1 - s) * model.mixer_diag + s * f)
    H += np.diag((1 - s) * model.mixer_off, 1) + np.diag((1 - s) * model.mixer_off, -1)
    return H


# ---------------------------------------------------------------- the p-spin model


def test__pspin__given_any_size__mixer_has_the_spin_spectrum_with_ground_energy_minus_one() -> None:
    """Known oracle: -(1/N) sum X_i on the symmetric (spin N/2) sector has eigenvalues -1 + 2j/N, j = 0..N."""
    # ARRANGE
    N = 12
    model = MF.pspin(N, 3)

    # ACT
    ev = np.linalg.eigvalsh(tridiagonal(model, np.zeros(N + 1), 0.0))

    # ASSERT
    assert ev == pytest.approx(-1 + 2 * np.arange(N + 1) / N, abs=1e-12)


def test__pspin__given_any_size__multiplicities_count_every_bit_string() -> None:
    # ACT / ASSERT
    assert MF.pspin(20, 3).log_size == pytest.approx(20 * np.log(2))


def test__transformed__given_pspin__matches_the_per_state_transform_over_all_bit_strings() -> None:
    """Pseudo-oracle: f_1 computed state by state over all 2^8 strings (transforms.multicanonical), read off by
    Hamming weight."""
    # ARRANGE
    N, p = 8, 3
    X = np.array(list(product([0, 1], repeat=N)))
    w = X.sum(1)
    E = -N * ((2 * w - N) / N) ** p
    per_state = multicanonical(E, 1.0)

    # ACT
    f = MF.transformed(MF.pspin(N, p), 1.0)

    # ASSERT
    for weight in range(N + 1):
        assert per_state[w == weight] == pytest.approx(f[weight])


def test__pspin__given_small_size__ground_level_matches_brute_force_on_all_bit_strings() -> None:
    """Brute-force oracle: the full 2^N Hamiltonian with the per-state f_1. The ground state is in the symmetric
    sector (the driver is stoquastic and connected), so the lowest levels agree; every reduced level is a full one."""
    # ARRANGE
    N, p, s = 6, 3, 0.45
    X = np.array(list(product([0, 1], repeat=N)))
    w = X.sum(1)
    f_full = multicanonical(-N * ((2 * w - N) / N) ** p, 1.0)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    drive = np.zeros((2**N, 2**N))
    for i in range(N):
        drive += np.kron(np.kron(np.eye(2**i), sx), np.eye(2 ** (N - i - 1)))
    full = np.linalg.eigvalsh(-(1 - s) * drive / N + s * np.diag(f_full))
    model = MF.pspin(N, p)

    # ACT
    reduced = np.linalg.eigvalsh(tridiagonal(model, MF.transformed(model, 1.0), s))

    # ASSERT
    assert reduced[0] == pytest.approx(full[0], abs=1e-12)
    assert all(np.min(np.abs(full - e)) < 1e-10 for e in reduced)


def test__class_log_G__given_tied_classes__gives_them_the_larger_count() -> None:
    """Known oracle: p = 2, N = 2. Weights 0 and 2 both cost -2 (one state each) and weight 1 costs 0 (two states),
    so G = 2 at the tied pair and 4 at weight 1."""
    # ACT
    log_G = MF.class_log_G(MF.pspin(2, 2))

    # ASSERT
    assert log_G == pytest.approx(np.log([2.0, 4.0, 2.0]))


# ---------------------------------------------------------------- the planted model


def planted_brute_force(n: int, k: int, p: int):
    """The planted model on all binom(n, k) placements with the repository's XY mixer; planted set {0..k-1}."""
    space = FeasibleSpace(n, k)
    q = np.array([sum(1 for j in c if j < k) for c in combinations(range(n), k)])
    order = np.argsort([space.rank(np.array([c]))[0] for c in combinations(range(n), k)])
    q = q[order]
    return XYMixer(space, complete_pairs(n)).hamiltonian().toarray(), -k * (q / k) ** p, q


def test__planted__given_small_instance__mixer_ground_energy_is_minus_one() -> None:
    # ARRANGE
    model = MF.planted(9, 3, 3)

    # ACT
    ev = np.linalg.eigvalsh(tridiagonal(model, np.zeros(model.dim), 0.0))

    # ASSERT
    assert ev[0] == pytest.approx(-1.0)


@pytest.mark.parametrize("alpha", [None, 1.0, 0.3], ids=["standard", "alpha=1", "alpha=0.3"])
def test__planted__given_small_instance__levels_match_brute_force_on_every_placement(alpha) -> None:
    """Brute-force oracle: the XY mixer on all binom(9, 3) = 84 placements (feasible.XYMixer) with the per-state
    cost. The reduced ground level is the full one, and every reduced level is a full level."""
    # ARRANGE
    n, k, p, s = 9, 3, 3, 0.55
    HM, E, q = planted_brute_force(n, k, p)
    f_full = scale_to_unit(E) if alpha is None else multicanonical(E, alpha)
    full = np.linalg.eigvalsh((1 - s) * HM + s * np.diag(f_full))
    model = MF.planted(n, k, p)
    f = MF.transformed(model, alpha)

    # ACT
    reduced = np.linalg.eigvalsh(tridiagonal(model, f, s))

    # ASSERT
    assert f[q] == pytest.approx(f_full)
    assert reduced[0] == pytest.approx(full[0], abs=1e-12)
    assert all(np.min(np.abs(full - e)) < 1e-10 for e in reduced)


# ---------------------------------------------------------------- gaps


def test__minimum_gap__given_reduced_model__matches_a_dense_scan() -> None:
    # ARRANGE
    model = MF.pspin(40, 3)
    f = MF.transformed(model, 1.0)
    ss = np.linspace(0.001, 0.999, 4001)
    dense = min(np.diff(np.linalg.eigvalsh(tridiagonal(model, f, s))[:2])[0] for s in ss)

    # ACT
    r = MF.minimum_gap(model, f)

    # ASSERT
    assert r.gap <= dense + 1e-12 and r.gap == pytest.approx(dense, rel=1e-3)


# ---------------------------------------------------------------- T6 and the semiclassical theory


def test__s_star__given_unit_and_pilot_range__matches_the_proposal() -> None:
    """Section 2.3: s* = 0.409 for w = 1 and 0.257 for w = 2."""
    # ACT / ASSERT
    assert (MF.s_star(1.0), MF.s_star(2.0)) == (pytest.approx(0.409, abs=5e-4), pytest.approx(0.257, abs=5e-4))


@pytest.mark.parametrize("w", [0.5, 1.0, 2.0])
def test__m2_coefficient__given_s_around_s_star__is_positive_below_and_negative_above(w: float) -> None:
    """T6, first part (property test of MulticanonicalQAOA.m2Coeff_pos and m2Coeff_neg)."""
    # ARRANGE
    ss = MF.s_star(w)
    below, above = np.linspace(-1.0, ss, 200, endpoint=False), np.linspace(ss, 2.0, 201)[1:]

    # ACT / ASSERT
    assert all(MF.m2_coefficient(s, w) > 0 for s in below)
    assert all(MF.m2_coefficient(s, w) < 0 for s in above)
    assert MF.m2_coefficient(ss, w) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("w", [0.5, 1.0, 2.0])
def test__m4_coefficient__given_s_star__equals_s_star_w_over_24_ln2(w: float) -> None:
    """T6, second part (property test of MulticanonicalQAOA.m4Coeff_sStar and m4Coeff_sStar_pos)."""
    # ACT
    b = MF.m4_coefficient(MF.s_star(w), w)

    # ASSERT
    assert b == pytest.approx(MF.s_star(w) * w / (24 * np.log(2)), rel=1e-12) and b > 0


@pytest.mark.parametrize("s", [0.2, MF.s_star(1.0), 0.6])
def test__semiclassical_energy__given_small_m__has_the_t6_taylor_coefficients(s: float) -> None:
    """Differential oracle: the m^2 and m^4 coefficients fitted from the exact energy (binary entropy and square
    root) at m = 0.01 and 0.02 match m2_coefficient and m4_coefficient, so the expansion in T6 is the one of the
    energy the anneal sees."""
    # ARRANGE
    m = np.array([0.01, 0.02])
    de = MF.semiclassical_energy(m, s) - MF.semiclassical_energy(0.0, s)

    # ACT
    a, b = np.linalg.solve(np.column_stack([m**2, m**4]), de)

    # ASSERT
    assert a == pytest.approx(MF.m2_coefficient(s), abs=1e-5)
    assert b == pytest.approx(MF.m4_coefficient(s), abs=5e-3)


def test__sinh_over_u__given_positive_u__is_strictly_increasing_and_above_one() -> None:
    """T6, global form (property test of sinh_div_self_strictMonoOn and one_lt_sinh_div_self)."""
    # ARRANGE
    u = np.linspace(1e-3, 30.0, 30000)

    # ACT
    r = np.sinh(u) / u

    # ASSERT
    assert np.all(np.diff(r) > 0) and np.all(r > 1)


@pytest.mark.parametrize("w", [1.0, 2.0], ids=["w=1", "w=2"])
@pytest.mark.parametrize("fraction", [0.25, 0.75, 1.0])
def test__semiclassical_energy__given_s_at_most_s_star__increases_with_m(fraction: float, w: float) -> None:
    """T6, global form: for s <= s* the minimum stays at m = 0 (on the low-energy side m > 0)."""
    # ARRANGE
    m = np.linspace(0.0, 0.999, 5000)
    s = fraction * MF.s_star(w)

    # ACT
    e = MF.semiclassical_energy(m, s, w)

    # ASSERT
    assert np.all(np.diff(e) > -1e-15)


@pytest.mark.parametrize("w", [1.0, 2.0], ids=["w=1", "w=2"])
@pytest.mark.parametrize("step", [0.05, 0.2, 0.4])
def test__predicted_magnetization__given_s_above_s_star__is_the_minimizer_of_the_energy(step: float, w: float) -> None:
    """T6, global form: above s* the unique minimizer is m* = tanh u*, sinh u*/u* = s w/((1 - s) ln 2)."""
    # ARRANGE
    m = np.linspace(0.0, 0.9999, 200001)
    s = MF.s_star(w) + step

    # ACT
    m_star = MF.predicted_magnetization(s, w)

    # ASSERT
    assert m[np.argmin(MF.semiclassical_energy(m, s, w))] == pytest.approx(m_star, abs=1e-4)


@pytest.mark.parametrize("w", [1.0, 2.0], ids=["w=1", "w=2"])
@pytest.mark.parametrize("eps", [1e-6, 1e-5])
def test__predicted_magnetization__given_s_just_above_s_star__grows_as_the_t6_coefficients_predict(eps: float,
                                                                                                   w: float) -> None:
    """T6, local and global forms agree. Hand oracle from the local expansion a(s) m^2 + b m^4 with
    a = (1 - s/s*)/2 and b = s* w/(24 ln 2): the minimizer has m^2 = -a/(2b) = 6 ln 2 (s - s*)/(s*^2 w), so the
    exact m* = tanh u* from the global form leaves 0 continuously, as sqrt(s - s*), with this constant."""
    # ARRANGE
    ss = MF.s_star(w)
    expected = 6 * np.log(2) / (ss**2 * w)

    # ACT
    m = MF.predicted_magnetization(ss + eps, w)

    # ASSERT
    assert m**2 / eps == pytest.approx(expected, rel=1e-3)


def test__minimum_gap__given_pspin_alpha_one__moves_to_s_star_as_n_grows() -> None:
    """T6 against the exact quantum model: the minimum gap of f_1 sits just above s* = 0.409 and closes in on it as
    N grows (E1: 0.4166 at N = 32, 0.4099 at N = 4096)."""
    # ARRANGE
    sizes = (64, 256, 1024)

    # ACT
    off = [MF.minimum_gap(m, MF.transformed(m, 1.0)).s - MF.s_star(1.0) for m in (MF.pspin(N, 3) for N in sizes)]

    # ASSERT
    assert all(d > 0 for d in off) and off[0] > off[1] > off[2]
    assert off[2] < 2e-3


def test__ground_coordinate__given_large_pspin__approaches_the_predicted_magnetization() -> None:
    """The quantum ground state at N = 2048 against m*(s): finite-size corrections are O(N^(-1/3)) near s*, so the
    check is made well above it."""
    # ARRANGE
    model = MF.pspin(2048, 3)
    f = MF.transformed(model, 1.0)

    # ACT
    m = MF.ground_coordinate(model, f, 0.7)

    # ASSERT
    assert m == pytest.approx(MF.predicted_magnetization(0.7), abs=0.02)


# ---------------------------------------------------------------- the design rule and the classical path


def test__pspin_design__given_alpha_one__puts_the_instability_at_s_star_before_the_crossing() -> None:
    """Known oracle: K_M = 1 and K_f = -1/ln 2 give s_loc = s*; f goes from 1 at m = 0 to 0 at m = 1 while the mixer
    goes from -1 to 0, so the endpoints cross at s = 1/2."""
    # ACT
    r = MF.pspin_design(3, 1.0)

    # ASSERT
    assert (r.s_loc, r.s_cross) == (pytest.approx(MF.s_star(1.0), abs=1e-4), pytest.approx(0.5, abs=1e-6))
    assert r.continuous


@pytest.mark.parametrize("alpha,first_order", [(None, True), (1.0, False), (0.3, False)],
                         ids=["standard", "alpha=1", "alpha=0.3"])
def test__classical_path__given_pspin__finds_the_first_order_jump_only_for_the_standard_cost(alpha,
                                                                                            first_order) -> None:
    # ACT
    c = MF.classical_path(MF.pspin_landscape(3, alpha), n_s=801, n_x=8001)

    # ASSERT
    assert c.first_order is first_order


def test__classical_path__given_continuous_onset__reports_no_barrier_however_fast_m_grows() -> None:
    """m* ~ sqrt(s - s*) moves x_star by more than 0.1 between grid points just above s*, without a barrier."""
    # ACT
    c = MF.classical_path(MF.pspin_landscape(3, 1.0), n_s=801, n_x=8001)

    # ASSERT
    assert c.jump > 0.1 and c.barrier == 0.0 and c.s_jump == pytest.approx(MF.s_star(1.0), abs=2e-3)


def test__classical_path__given_planted_half_budget__is_continuous_for_the_standard_cost_only() -> None:
    """Characterization (the pilot's k = n/2 row): the standard cost slopes at the typical overlap and moves the
    minimum continuously; f_1 is flat there and jumps."""
    # ACT
    std = MF.classical_path(MF.planted_landscape(1024, 512, 3, None), n_s=801, n_x=8001)
    one = MF.classical_path(MF.planted_landscape(1024, 512, 3, 1.0), n_s=801, n_x=8001)

    # ASSERT
    assert not std.first_order and one.first_order


@pytest.mark.parametrize("k_div", [4, 2], ids=["k=n/4", "k=n/2"])
@pytest.mark.parametrize("alpha", [0.5, 0.3])
def test__classical_path__given_planted_and_alpha_below_one__jumps_after_the_typical_point_turns_unstable(
        k_div: int, alpha: float) -> None:
    """Characterization of E1's secondary barrier (Section 2.3). The cusp makes the typical overlap unstable at
    every s > 0, so the local rule calls these rows continuous. But the minimizer only moves part of the way: it
    leaves the typical overlap at once and later jumps across a barrier to the planted state, and the quantum gap
    closes exponentially (E1). The global criterion sees the jump; the local rule does not."""
    # ARRANGE
    L = MF.planted_landscape(1024, 1024 // k_div, 3, alpha)

    # ACT
    rule = MF.design_rule(L)
    path = MF.classical_path(L, n_s=801, n_x=8001)

    # ASSERT
    j = int(np.argmax(np.abs(np.diff(path.x_star))))
    assert rule.continuous and rule.s_loc == 0.0
    assert path.x_star[np.searchsorted(path.s, 0.05)] > L.x0 + 0.005  # moved off the typical overlap at once
    assert path.first_order and path.s_jump > 0.5
    assert path.x_star[j] > L.x0 + 0.25 and path.x_star[j + 1] == pytest.approx(1.0)  # from far along, to the planted state


@pytest.mark.parametrize("k_div", [4, 2], ids=["k=n/4", "k=n/2"])
def test__classical_path__given_planted__lowers_the_barrier_as_alpha_falls_without_removing_it(k_div: int) -> None:
    """Characterization (E1): barrier(alpha = 0.3) < barrier(0.5) < barrier(1), all positive."""
    # ARRANGE
    landscapes = [MF.planted_landscape(1024, 1024 // k_div, 3, a) for a in (1.0, 0.5, 0.3)]

    # ACT
    barriers = [MF.classical_path(L, n_s=801, n_x=8001).barrier for L in landscapes]

    # ASSERT
    assert barriers[0] > barriers[1] > barriers[2] > 0


@pytest.mark.parametrize("bad", [(1, 3), (5, 3)], ids=["N=1", "k>n/2"])
def test__models__given_invalid_sizes__raise_value_error(bad) -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError):
        MF.pspin(bad[0], 3) if bad[0] == 1 else MF.planted(8, bad[0], bad[1])
