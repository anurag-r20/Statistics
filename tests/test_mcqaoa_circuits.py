from __future__ import annotations

import itertools

import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from qkp_oracles import random_instance

from mcqaoa import surrogate as S
from mcqaoa.circuits import (cost_quadratic, counts_to_probabilities, dicke_state, penalty_circuit,
                             penalty_quadratic, xy_circuit)
from mcqaoa.feasible import FeasibleSpace
from mcqaoa.instances import cost
from mcqaoa.penalty import full_costs, hamming_weights, penalty_costs
from mcqaoa.qaoa import QAOA, RingTrotterMixer, TransverseFieldMixer, ring_layers
from mcqaoa.transforms import scale_to_unit


def feasible_indices(space: FeasibleSpace) -> np.ndarray:
    return np.array([sum(1 << int(i) for i in row) for row in space.combos])


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """|<a|b>|, which is 1 when the states agree up to a global phase."""
    return float(abs(np.vdot(a, b)))


@pytest.mark.parametrize("n,k", [(3, 1), (4, 2), (5, 2), (6, 3), (7, 4), (6, 6), (5, 0)],
                         ids=lambda v: str(v))
def test__dicke_state__given_n_and_k__prepares_the_uniform_weight_k_superposition(n, k) -> None:
    """Oracle: the vector with 1/sqrt(binom(n, k)) on every index of Hamming weight k."""
    # ARRANGE
    weights = np.array([bin(i).count("1") for i in range(2 ** n)])
    target = (weights == k) / np.sqrt(np.sum(weights == k))

    # ACT
    psi = Statevector(dicke_state(n, k)).data

    # ASSERT
    assert overlap(psi, target) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("n", [3, 4, 5, 8])
def test__ring_layers__given_n__cover_each_ring_edge_once_in_disjoint_layers(n: int) -> None:
    # ACT
    layers = ring_layers(n)

    # ASSERT
    edges = [e for layer in layers for e in layer]
    assert sorted(tuple(sorted(e)) for e in edges) == sorted(tuple(sorted((i, (i + 1) % n))) for i in range(n))
    for layer in layers:
        used = [q for e in layer for q in e]
        assert len(used) == len(set(used))


def test__cost_quadratic__given_an_instance__equals_the_cost_on_every_string() -> None:
    # ARRANGE
    inst = random_instance(np.random.default_rng(0), 6, 3)
    X = np.array(list(itertools.product([0, 1], repeat=6)))

    # ACT / ASSERT
    assert np.allclose(cost_quadratic(inst)(X), cost(inst, X))


@pytest.mark.parametrize("rho", [0.0, 0.7, 3.0], ids=["rho0", "rho0.7", "rho3"])
def test__penalty_quadratic__given_rho__equals_the_penalized_cost_on_every_string(rho: float) -> None:
    """Oracle: C(x) + rho (|x| - k)^2 evaluated directly."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(1), 6, 2)
    X = np.array(list(itertools.product([0, 1], repeat=6)))

    # ACT
    got = penalty_quadratic(inst, rho)(X)

    # ASSERT
    assert np.allclose(got, cost(inst, X) + rho * (X.sum(axis=1) - 2) ** 2)


@pytest.mark.parametrize("n,k", [(5, 2), (6, 3), (7, 2)], ids=["n5k2", "n6k3", "n7k2"])
def test__xy_circuit__given_angles__matches_the_feasible_subspace_model(n: int, k: int) -> None:
    """The noiseless circuit equals QAOA with RingTrotterMixer and the scaled quadratic, up to a global phase,
    and leaves no amplitude outside F_k."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(2), n, k)
    space = FeasibleSpace(n, k)
    q = cost_quadratic(inst)
    qF = q.on_combos(space.combos)
    span = float(qF.max() - qF.min())
    mixer = RingTrotterMixer(space)
    theta = np.array([0.8, 1.7, 0.6, 0.35])
    model = QAOA(mixer, scale_to_unit(qF)).state(theta)

    # ACT
    psi = Statevector(xy_circuit(n, k, q, span, theta, mixer.scale, measure=False)).data

    # ASSERT
    idx = feasible_indices(space)
    assert np.sum(np.abs(np.delete(psi, idx)) ** 2) == pytest.approx(0.0, abs=1e-12)
    assert overlap(psi[idx], model) == pytest.approx(1.0, abs=1e-10)


def test__xy_circuit__given_a_fitted_surrogate__matches_the_model() -> None:
    """The same check for a pipe-pattern surrogate with arbitrary coefficients."""
    # ARRANGE
    rng = np.random.default_rng(3)
    n, k = 6, 2
    inst = random_instance(rng, n, k)
    space = FeasibleSpace(n, k)
    q = S.Surrogate(n=n, b0=0.3, b=rng.normal(size=n), pairs=inst.edges, bij=rng.normal(size=len(inst.edges)),
                    pattern="pipe")
    qF = q.on_combos(space.combos)
    mixer = RingTrotterMixer(space)
    theta = np.array([1.1, 0.4])

    # ACT
    psi = Statevector(xy_circuit(n, k, q, float(qF.max() - qF.min()), theta, mixer.scale, measure=False)).data

    # ASSERT
    assert overlap(psi[feasible_indices(space)], QAOA(mixer, scale_to_unit(qF)).state(theta)) == \
        pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("rho", [0.0, 0.5], ids=["rho0", "rho0.5"])
def test__penalty_circuit__given_angles__matches_the_full_space_model(rho: float) -> None:
    # ARRANGE
    inst = random_instance(np.random.default_rng(4), 6, 3)
    f_raw = penalty_costs(full_costs(inst), hamming_weights(6), 3, rho)
    theta = np.array([0.9, 2.1, 0.5, 1.4])
    model = QAOA(TransverseFieldMixer(6), scale_to_unit(f_raw)).state(theta)

    # ACT
    psi = Statevector(penalty_circuit(inst, rho, float(f_raw.max() - f_raw.min()), theta, measure=False)).data

    # ASSERT
    assert overlap(psi, model) == pytest.approx(1.0, abs=1e-10)


def test__ring_trotter_mixer__given_one_edge_ring_step__preserves_the_norm_and_mixes() -> None:
    # ARRANGE
    space = FeasibleSpace(5, 2)
    psi = np.zeros(space.size, dtype=complex)
    psi[0] = 1.0

    # ACT
    out = RingTrotterMixer(space).apply(psi, 1.0)

    # ASSERT
    assert np.linalg.norm(out) == pytest.approx(1.0) and np.count_nonzero(np.abs(out) > 1e-12) > 1


def test__counts_to_probabilities__given_qiskit_bitstrings__indexes_by_little_endian_value() -> None:
    """'010' is qubit 1 set (index 2); spaces between registers are ignored."""
    # ACT
    p = counts_to_probabilities({"010": 3, "1 00": 1}, 3)

    # ASSERT
    assert p[2] == pytest.approx(0.75) and p[4] == pytest.approx(0.25)
