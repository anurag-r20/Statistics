from __future__ import annotations

from functools import reduce

import numpy as np
import pytest
import scipy.linalg as sl

from mcqaoa.feasible import FeasibleSpace, XYMixer, complete_pairs, johnson_hamiltonian, ring_pairs
from mcqaoa.penalty import transverse_field
from mcqaoa.qaoa import (QAOA, JohnsonHamiltonian, KrylovMixer, Loss, SparseHamiltonian, TransverseFieldMixer,
                         dicke_start, expm_krylov, measures, tqa_angles, tts99)

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])


def one_qubit(op, q: int, n: int) -> np.ndarray:
    """op on qubit q of n, index sum_q x_q 2^q (qubit 0 is the last kron factor)."""
    return reduce(np.kron, [op if t == q else I2 for t in reversed(range(n))])


def full_space_xy(n: int, pairs) -> np.ndarray:
    """-(1/2) sum_{(i,j)} (X_i X_j + Y_i Y_j) on {0,1}^n, from Pauli matrices (shares no code with production)."""
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for i, j in pairs:
        H -= 0.5 * (one_qubit(X, i, n) @ one_qubit(X, j, n) + one_qubit(Y, i, n) @ one_qubit(Y, j, n))
    return H


def feasible_indices(space: FeasibleSpace) -> np.ndarray:
    """The full-space index sum_{i in x} 2^i of each feasible state, in the space's order."""
    return np.array([sum(1 << int(i) for i in row) for row in space.combos])


# ---------------------------------------------------------------- the Lanczos exponential


@pytest.mark.parametrize("mixer", ["complete", "ring", "johnson"])
@pytest.mark.parametrize("t", [0.3, 2.0, 9.0], ids=["t0.3", "t2", "t9"])
def test__expm_krylov__given_a_normalized_mixer__matches_the_dense_exponential(mixer: str, t: float) -> None:
    """Oracle: scipy's dense expm of the same matrix."""
    # ARRANGE
    space = FeasibleSpace(8, 3)
    H = (johnson_hamiltonian(space) if mixer == "johnson" else
         XYMixer(space, complete_pairs(8) if mixer == "complete" else ring_pairs(8)).hamiltonian())
    dense = H @ np.eye(space.size) if mixer == "johnson" else H.toarray()
    v = np.random.default_rng(1).normal(size=space.size) + 1j * np.random.default_rng(2).normal(size=space.size)

    # ACT
    got = expm_krylov(H, v, t)

    # ASSERT
    assert np.allclose(got, sl.expm(-1j * t * dense) @ v, atol=1e-10)


def test__expm_krylov__given_the_complete_mixer__stops_within_k_plus_one_steps() -> None:
    """The Johnson graph J(n, k) has k + 1 distinct eigenvalues, so every Krylov space has dimension <= k + 1."""
    # ARRANGE
    space = FeasibleSpace(9, 3)
    H = johnson_hamiltonian(space)
    calls = []

    class Counting:
        shape = H.shape

        def __matmul__(self, x):
            calls.append(1)
            return H @ x

    v = np.random.default_rng(0).normal(size=space.size).astype(complex)

    # ACT
    expm_krylov(Counting(), v, 3.0)

    # ASSERT
    assert len(calls) <= space.k + 1


def test__expm_krylov__given_zero_time__returns_the_vector() -> None:
    # ARRANGE
    v = np.arange(4.0) + 1j

    # ACT
    got = expm_krylov(np.eye(4), v, 0.0)

    # ASSERT
    assert np.array_equal(got, v)


# ---------------------------------------------------------------- fast operators


def test__johnson_hamiltonian_operator__given_a_complex_vector__matches_the_stored_mixer() -> None:
    """Oracle: the stored complete-graph XY mixer, normalized by k (n - k)."""
    # ARRANGE
    space = FeasibleSpace(9, 4)
    stored = XYMixer(space, complete_pairs(9)).adjacency() * (-1.0 / (4 * 5))
    v = np.random.default_rng(3).normal(size=space.size) + 1j * np.random.default_rng(4).normal(size=space.size)

    # ACT
    got = JohnsonHamiltonian(space) @ v

    # ASSERT
    assert np.allclose(got, stored @ v, atol=1e-13)


def test__sparse_hamiltonian__given_a_complex_vector__matches_scipy() -> None:
    # ARRANGE
    space = FeasibleSpace(8, 3)
    H = XYMixer(space, ring_pairs(8)).hamiltonian()
    v = np.random.default_rng(5).normal(size=space.size) + 1j

    # ACT
    got = SparseHamiltonian(H) @ v

    # ASSERT
    assert np.allclose(got, H @ v, atol=1e-14)


@pytest.mark.parametrize("beta", [0.4, 3.0, -1.2], ids=["b0.4", "b3", "b-1.2"])
def test__transverse_field_mixer__given_a_state__matches_the_dense_exponential(beta: float) -> None:
    """Oracle: expm of -(1/n) sum_i X_i built from Pauli matrices."""
    # ARRANGE
    n = 5
    H = -sum(one_qubit(X, q, n) for q in range(n)) / n
    v = np.random.default_rng(6).normal(size=2 ** n) + 1j * np.random.default_rng(7).normal(size=2 ** n)

    # ACT
    got = TransverseFieldMixer(n).apply(v, beta)

    # ASSERT
    assert np.allclose(got, sl.expm(-1j * beta * H) @ v, atol=1e-12)
    assert np.allclose(H, transverse_field(n) @ np.eye(2 ** n))  # the same operator as the E2 penalty arm


# ---------------------------------------------------------------- the circuit


@pytest.mark.parametrize("pairs_kind", ["complete", "ring"])
def test__qaoa_state__given_angles__matches_the_full_space_circuit(pairs_kind: str) -> None:
    """Oracle: the same circuit on {0,1}^n from Pauli matrices, started in the Dicke state; amplitudes outside
    F_k stay zero and those inside agree."""
    # ARRANGE
    n, k = 6, 2
    space = FeasibleSpace(n, k)
    pairs = complete_pairs(n) if pairs_kind == "complete" else ring_pairs(n)
    mix = XYMixer(space, pairs)
    lam = mix.scale(mix.adjacency())
    rng = np.random.default_rng(8)
    f = rng.random(space.size)
    theta = np.array([0.7, 1.9, 0.4, 1.1])
    idx = feasible_indices(space)
    H_full = full_space_xy(n, pairs) / lam
    F_full = np.zeros(2 ** n)
    F_full[idx] = f
    psi_full = np.zeros(2 ** n, dtype=complex)
    psi_full[idx] = 1 / np.sqrt(space.size)
    for g, b in zip(theta[:2], theta[2:]):
        psi_full = sl.expm(-1j * b * H_full) @ (np.exp(-1j * g * F_full) * psi_full)

    # ACT
    psi = QAOA(KrylovMixer(mix.hamiltonian()), f).state(theta)

    # ASSERT
    outside = np.setdiff1d(np.arange(2 ** n), idx)
    assert np.allclose(psi_full[outside], 0, atol=1e-12)
    assert np.allclose(psi, psi_full[idx], atol=1e-10)


def test__qaoa_probabilities__given_zero_gamma_and_the_complete_mixer__stay_uniform() -> None:
    """The Dicke state is the mixer's ground state, so a layer with gamma = 0 only adds a global phase."""
    # ARRANGE
    space = FeasibleSpace(7, 3)
    circuit = QAOA(KrylovMixer(JohnsonHamiltonian(space)), np.random.default_rng(9).random(space.size))

    # ACT
    p = circuit.probabilities([0.0, 0.0, 1.3, 2.1])

    # ASSERT
    assert np.allclose(p, 1 / space.size, atol=1e-12)


def test__qaoa__given_a_phase_of_the_wrong_length__raises_value_error() -> None:
    # ARRANGE
    space = FeasibleSpace(5, 2)

    # ACT / ASSERT
    with pytest.raises(ValueError, match="phase"):
        QAOA(KrylovMixer(JohnsonHamiltonian(space)), np.zeros(3))


def test__qaoa_state__given_an_odd_angle_vector__raises_value_error() -> None:
    # ARRANGE
    space = FeasibleSpace(5, 2)
    circuit = QAOA(KrylovMixer(JohnsonHamiltonian(space)), np.zeros(space.size))

    # ACT / ASSERT
    with pytest.raises(ValueError, match="theta"):
        circuit.state([0.1, 0.2, 0.3])


def test__dicke_start__given_a_size__is_a_normalized_uniform_state() -> None:
    # ACT
    v = dicke_start(10)

    # ASSERT
    assert np.linalg.norm(v) == pytest.approx(1.0)
    assert np.allclose(v, v[0])


def test__tqa_angles__given_p2_dt1__returns_the_midpoint_schedule() -> None:
    """Hand-derived: s = (1/4, 3/4), gamma = s dt, beta = (1 - s) dt."""
    # ACT
    theta = tqa_angles(2, 1.0)

    # ASSERT
    assert theta.tolist() == pytest.approx([0.25, 0.75, 0.75, 0.25])


def test__tqa_angles__given_depth_zero__raises_value_error() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="depth"):
        tqa_angles(0, 1.0)


# ---------------------------------------------------------------- losses


def test__loss_exact__given_no_eta__returns_the_mean() -> None:
    # ARRANGE
    g, p = np.array([0.0, 0.5, 1.0]), np.array([0.2, 0.3, 0.5])

    # ACT / ASSERT
    assert Loss(g).exact(p) == pytest.approx(0.65)


@pytest.mark.parametrize("eta,expected", [
    (0.2, 0.0),                        # all of the mass 0.2 at g = 0
    (0.4, (0.2 * 0 + 0.2 * 0.5) / 0.4),  # 0.2 at g = 0, 0.2 of the 0.3 at g = 0.5
    (1.0, 0.65),                       # the mean
], ids=["eta0.2", "eta0.4", "eta1"])
def test__loss_exact__given_eta__returns_the_mean_of_the_lowest_mass(eta: float, expected: float) -> None:
    """Hand-derived CVaR of g = (0, 0.5, 1) with probabilities (0.2, 0.3, 0.5)."""
    # ARRANGE
    g, p = np.array([1.0, 0.0, 0.5]), np.array([0.5, 0.2, 0.3])  # unsorted on purpose

    # ACT / ASSERT
    assert Loss(g, eta).exact(p) == pytest.approx(expected)


@pytest.mark.parametrize("eta", [None, 0.25, 0.1], ids=["mean", "cvar0.25", "cvar0.1"])
def test__loss_sampled__given_many_shots__approaches_the_exact_loss(eta) -> None:
    """The shot estimate is consistent: 2e5 shots land within 4 standard errors."""
    # ARRANGE
    rng = np.random.default_rng(10)
    g = rng.random(40)
    p = rng.random(40)
    p /= p.sum()
    loss = Loss(g, eta)

    # ACT
    est, var = loss.sampled(p, 200_000, rng)

    # ASSERT
    assert abs(est - loss.exact(p)) < 4 * np.sqrt(var) + 1e-3


def test__loss_sampled__given_cvar__averages_exactly_ceil_eta_shots() -> None:
    """With a deterministic distribution split in two values, CVaR_0.5 of 10 shots keeps the 5 lowest."""
    # ARRANGE
    g, p = np.array([0.0, 1.0]), np.array([0.3, 0.7])
    rng = np.random.default_rng(11)

    # ACT
    est, _ = Loss(g, 0.5).sampled(p, 10, rng)

    # ASSERT: the 5 lowest of 10 shots, of which Binomial(10, 0.3) are 0
    assert est in {i / 5 for i in range(6)}


def test__loss__given_eta_outside_unit_interval__raises_value_error() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="eta"):
        Loss(np.zeros(3), 1.5)


# ---------------------------------------------------------------- measures


def test__measures__given_a_feasible_distribution__returns_hand_values() -> None:
    """Costs (1, 2, 3), probabilities (0.5, 0.25, 0.25): E[C] = 1.75, ratio (3 - 1.75) / 2 = 0.625."""
    # ACT
    m = measures(np.array([0.5, 0.25, 0.25]), np.array([1.0, 2.0, 3.0]), np.array([True, False, False]))

    # ASSERT
    assert m["p_opt"] == pytest.approx(0.5)
    assert m["approx_ratio"] == pytest.approx(0.625)
    assert m["feasible_fraction"] == pytest.approx(1.0)


def test__measures__given_infeasible_mass__conditions_the_ratio_on_feasible_states() -> None:
    """Penalty arm: 0.4 of the mass on an infeasible state is left out of the ratio but counted against P_opt."""
    # ARRANGE
    p = np.array([0.3, 0.3, 0.4])
    cost = np.array([1.0, 3.0, -5.0])
    feasible = np.array([True, True, False])

    # ACT
    m = measures(p, cost, np.array([True, False, False]), feasible)

    # ASSERT
    assert m["p_opt"] == pytest.approx(0.3)
    assert m["feasible_fraction"] == pytest.approx(0.6)
    assert m["approx_ratio"] == pytest.approx(0.5)


@pytest.mark.parametrize("p_opt,expected", [
    (0.0, np.inf), (0.5, np.log(0.01) / np.log(0.5)), (0.995, 1.0),
], ids=["never", "half", "certain"])
def test__tts99__given_success_probability__returns_samples_for_99_percent(p_opt: float, expected: float) -> None:
    # ACT / ASSERT
    assert tts99(p_opt) == pytest.approx(expected)


def test__penalty_circuit__given_angles__matches_the_full_space_construction() -> None:
    """Oracle: |+>^n, dense diag(f) and expm of the dense transverse field, layer by layer."""
    # ARRANGE
    n = 4
    rng = np.random.default_rng(12)
    f = rng.random(2 ** n)
    theta = np.array([0.9, 0.3, 1.7, 0.6])
    H = -sum(one_qubit(X, q, n) for q in range(n)) / n
    psi = np.full(2 ** n, 2 ** (-n / 2), dtype=complex)
    for g, b in zip(theta[:2], theta[2:]):
        psi = sl.expm(-1j * b * H) @ (np.exp(-1j * g * f) * psi)

    # ACT
    got = QAOA(TransverseFieldMixer(n), f).state(theta)

    # ASSERT
    assert np.allclose(got, psi, atol=1e-12)
