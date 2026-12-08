from __future__ import annotations

import itertools
from math import comb

import numpy as np
import pytest
from qkp_oracles import random_instance, xy_adjacency_by_definition

from mcqaoa.feasible import (FeasibleSpace, XYMixer, complete_pairs, feasible_costs, johnson_hamiltonian,
                             ring_pairs)
from mcqaoa.instances import cost

SPACES = [(1, 0), (1, 1), (4, 2), (5, 2), (6, 3), (7, 1), (7, 6), (8, 4)]
SPACE_IDS = [f"n{n}k{k}" for n, k in SPACES]


# ---------------------------------------------------------------- FeasibleSpace


@pytest.mark.parametrize("n,k", SPACES, ids=SPACE_IDS)
def test__feasible_space__given_n_and_k__lists_every_k_subset_once(n: int, k: int) -> None:
    """Oracle: itertools.combinations enumerates the same set; size binom(n, k)."""
    # ACT
    space = FeasibleSpace(n, k)

    # ASSERT
    rows = {tuple(r) for r in space.combos.tolist()}
    assert space.size == comb(n, k) == len(rows)
    assert rows == set(itertools.combinations(range(n), k))


@pytest.mark.parametrize("n,k", SPACES, ids=SPACE_IDS)
def test__rank__given_enumerated_states__returns_their_positions(n: int, k: int) -> None:
    """The colex rank is a bijection onto 0..binom(n,k)-1 and the basis is stored in rank order."""
    # ARRANGE
    space = FeasibleSpace(n, k)

    # ACT
    ranks = space.rank(space.combos)

    # ASSERT
    assert ranks.tolist() == list(range(space.size))


def test__feasible_space__given_n4_k2__uses_colex_order() -> None:
    """Known oracle: colex order of the 2-subsets of {0,1,2,3}."""
    # ACT
    space = FeasibleSpace(4, 2)

    # ASSERT
    assert space.combos.tolist() == [[0, 1], [0, 2], [1, 2], [0, 3], [1, 3], [2, 3]]


@pytest.mark.parametrize("n,k,max_states,match", [
    (5, 6, 100, "0 <= k <= n"),
    (5, -1, 100, "0 <= k <= n"),
    (20, 10, 1000, "max_states"),
], ids=["k-above-n", "k-negative", "too-many-states"])
def test__feasible_space__given_invalid_size__raises_value_error(n: int, k: int, max_states: int, match: str) -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match=match):
        FeasibleSpace(n, k, max_states=max_states)


def test__bits__given_space__has_k_ones_per_row_matching_combos() -> None:
    # ARRANGE
    space = FeasibleSpace(6, 3)

    # ACT
    X = space.bits()

    # ASSERT
    assert X.sum(axis=1).tolist() == [3] * space.size
    assert [np.flatnonzero(x).tolist() for x in X] == space.combos.tolist()


# ---------------------------------------------------------------- feasible_costs


@pytest.mark.parametrize("seed", range(4))
def test__feasible_costs__given_random_instance__match_cost_of_each_state(seed: int) -> None:
    """Differential oracle: the vectorized costs equal cost() evaluated state by state."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(seed), n=9, k=4, negative_c=seed % 2 == 1)
    space = FeasibleSpace(inst.n, inst.k)

    # ACT
    E = feasible_costs(inst, space)

    # ASSERT
    assert E == pytest.approx(cost(inst, space.bits()))


def test__feasible_costs__given_mismatched_space__raises_value_error() -> None:
    # ARRANGE
    inst = random_instance(np.random.default_rng(0), n=6, k=2)

    # ACT / ASSERT
    with pytest.raises(ValueError, match="disagree"):
        feasible_costs(inst, FeasibleSpace(6, 3))


# ---------------------------------------------------------------- mixer pairs


def test__ring_pairs__given_order__closes_the_ring_in_that_order() -> None:
    """Known oracle: the ring 2-0-3-1-2 has pairs (0,2), (0,3), (1,3), (1,2)."""
    # ACT
    pairs = ring_pairs(4, order=[2, 0, 3, 1])

    # ASSERT
    assert pairs.tolist() == [[0, 2], [0, 3], [1, 3], [1, 2]]


@pytest.mark.parametrize("n,order", [(2, None), (4, [0, 1, 1, 3])], ids=["too-small", "not-a-permutation"])
def test__ring_pairs__given_invalid_input__raises_value_error(n: int, order) -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError):
        ring_pairs(n, order)


def test__complete_pairs__given_n__lists_every_pair_once() -> None:
    # ACT
    pairs = complete_pairs(5)

    # ASSERT
    assert sorted(map(tuple, pairs.tolist())) == list(itertools.combinations(range(5), 2))


# ---------------------------------------------------------------- XY mixer


def mixer_cases():
    rng = np.random.default_rng(5)
    inst = random_instance(rng, n=7, k=3)
    return [
        ("complete", 6, 2, complete_pairs(6)),
        ("ring", 7, 3, ring_pairs(7)),
        ("pipes", 7, 3, inst.edges),
        ("complete-k1", 5, 1, complete_pairs(5)),
    ]


@pytest.mark.parametrize("name,n,k,pairs", mixer_cases(), ids=[c[0] for c in mixer_cases()])
def test__adjacency__given_pairs__matches_one_sensor_moves_by_definition(name: str, n: int, k: int, pairs) -> None:
    """Pseudo-oracle: A[x, y] = 1 iff x and y differ by moving one sensor along a pair (built from sets)."""
    # ARRANGE
    space = FeasibleSpace(n, k)
    states, expected = xy_adjacency_by_definition(n, k, pairs)
    order = [states.index(frozenset(r)) for r in space.combos.tolist()]

    # ACT
    A = XYMixer(space, pairs).adjacency().toarray()

    # ASSERT
    assert np.array_equal(A, expected[np.ix_(order, order)])


@pytest.mark.parametrize("n,k", [(6, 2), (7, 3), (8, 4)], ids=["n6k2", "n7k3", "n8k4"])
def test__scale__given_complete_graph__equals_johnson_degree(n: int, k: int) -> None:
    """Known oracle: the Johnson graph J(n, k) is k(n - k)-regular, so its largest eigenvalue is k(n - k)."""
    # ARRANGE
    mixer = XYMixer(FeasibleSpace(n, k), complete_pairs(n))

    # ACT
    lam = mixer.scale(mixer.adjacency())

    # ASSERT
    assert lam == pytest.approx(k * (n - k))


def test__adjacency_operator__given_random_vectors__equals_sparse_matrix_product() -> None:
    """Differential oracle: the matrix-free product and the stored matrix give the same A v."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(8), n=10, k=4)
    mixer = XYMixer(FeasibleSpace(inst.n, inst.k), inst.edges)
    A, op = mixer.adjacency(), mixer.adjacency_operator()
    V = np.random.default_rng(9).normal(size=(A.shape[0], 3))

    # ACT
    products = [op @ V[:, j] for j in range(3)]

    # ASSERT
    for j in range(3):
        assert products[j] == pytest.approx(A @ V[:, j])


@pytest.mark.parametrize("matrix_free", [False, True], ids=["sparse", "matrix-free"])
def test__hamiltonian__given_pipe_mixer__has_ground_energy_minus_one(matrix_free: bool) -> None:
    """The normalization every arm shares: the mixer's lowest eigenvalue is -1."""
    # ARRANGE
    inst = random_instance(np.random.default_rng(2), n=8, k=3)
    mixer = XYMixer(FeasibleSpace(inst.n, inst.k), inst.edges)

    # ACT
    HM = mixer.hamiltonian(matrix_free=matrix_free)

    # ASSERT
    dense = HM @ np.eye(HM.shape[0])
    assert np.linalg.eigvalsh(dense)[0] == pytest.approx(-1.0)


@pytest.mark.parametrize("n,k", [(5, 1), (6, 2), (7, 3), (8, 4), (8, 7)],
                         ids=["n5k1", "n6k2", "n7k3", "n8k4", "n8k7"])
def test__johnson_hamiltonian__given_space__equals_the_complete_mixer_by_definition(n: int, k: int) -> None:
    """Pseudo-oracle: -A / (k (n - k)) with A the one-sensor moves along K_n, built from sets."""
    # ARRANGE
    space = FeasibleSpace(n, k)
    states, A = xy_adjacency_by_definition(n, k, complete_pairs(n))
    order = [states.index(frozenset(r)) for r in space.combos.tolist()]
    expected = -A[np.ix_(order, order)] / (k * (n - k))

    # ACT
    dense = johnson_hamiltonian(space) @ np.eye(space.size)

    # ASSERT
    assert dense == pytest.approx(expected, abs=1e-14)


def test__johnson_hamiltonian__given_random_vectors__equals_the_stored_complete_mixer() -> None:
    """Differential oracle against the stored sparse Hamiltonian at a size where it is cheap to build."""
    # ARRANGE
    space = FeasibleSpace(12, 5)
    stored = XYMixer(space, complete_pairs(12)).hamiltonian()
    V = np.random.default_rng(4).normal(size=(space.size, 3))

    # ACT
    products = [johnson_hamiltonian(space) @ V[:, j] for j in range(3)]

    # ASSERT
    for j in range(3):
        assert products[j] == pytest.approx(stored @ V[:, j], rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("k", [0, 4], ids=["empty", "full"])
def test__johnson_hamiltonian__given_no_moves__raises_value_error(k: int) -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="no moves"):
        johnson_hamiltonian(FeasibleSpace(4, k))


def test__xy_mixer__given_self_pair__raises_value_error() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="different"):
        XYMixer(FeasibleSpace(4, 2), [(1, 1)])
