from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from qkp_oracles import all_bitstrings, proposal_cost, random_instance

from mcqaoa.instances import QKPInstance, cost, instance_paths, load_instance

# A three-junction network in the proposal's form: c = (1, 2, 0.5), pipes (0,1) with w = 0.4 and (1,2) with
# w = 0.6. Expanded: W = (0.4, 1.0, 0.6), values = c - W = (0.6, 1.0, -0.1), constant = sum w = 1.0.
C_HAND = [1.0, 2.0, 0.5]
EDGES_HAND = [(0, 1), (1, 2)]
W_HAND = [0.4, 0.6]


def write_instance(path: Path, **overrides) -> Path:
    d = {
        "sense": "minimize", "num_items": 3, "capacity": 1, "weights": [1, 1, 1],
        "values": [0.6, 1.0, -0.1], "constant": 1.0,
        "quadratic_values": [{"items": [2, 1], "value": 0.6}, {"items": [0, 1], "value": 0.4}],
        "optimal_objective": 1.5, "optimal_solution": [1], "network": "Hand",
    }
    d.update(overrides)
    path.write_text(json.dumps(d))
    return path


# ---------------------------------------------------------------- load_instance


def test__load_instance__given_hand_file__recovers_proposal_coefficients(tmp_path: Path) -> None:
    """Known oracle: c_i = values[i] + W_i = (1, 2, 0.5) and W = (0.4, 1.0, 0.6), from the header comment."""
    # ARRANGE
    path = write_instance(tmp_path / "hand.json")

    # ACT
    inst = load_instance(path)

    # ASSERT
    assert (inst.n, inst.k, inst.name, inst.network) == (3, 1, "hand", "Hand")
    assert inst.edges.tolist() == [[0, 1], [1, 2]]  # sorted, with (2, 1) stored as (1, 2)
    assert inst.weights == pytest.approx([0.4, 0.6])
    assert inst.degree_weight == pytest.approx([0.4, 1.0, 0.6])
    assert inst.c == pytest.approx(C_HAND)
    assert inst.optimum == pytest.approx(1.5)
    assert inst.optimal_solution == (1,)


@pytest.mark.parametrize("override,message", [
    ({"sense": "maximize"}, "minimize"),
    ({"weights": [1, 2, 1]}, "weight"),
    ({"quadratic_values": [{"items": [0, 1], "value": -0.4}]}, "negative"),
    ({"quadratic_values": [{"items": [0, 1], "value": 0.4}, {"items": [1, 0], "value": 0.1}]}, "repeated"),
    ({"capacity": 4}, "budget"),
], ids=["maximize", "non-unit-weight", "negative-pipe", "repeated-pipe", "budget-above-n"])
def test__load_instance__given_invalid_file__raises_value_error(tmp_path: Path, override: dict, message: str) -> None:
    # ARRANGE
    path = write_instance(tmp_path / "bad.json", **override)

    # ACT / ASSERT
    with pytest.raises(ValueError, match=message):
        load_instance(path)


# ---------------------------------------------------------------- cost


def test__cost__given_hand_instance__matches_proposal_formula_on_every_assignment(tmp_path: Path) -> None:
    """Differential oracle: the expanded form must equal the proposal's factored form for all 8 assignments."""
    # ARRANGE
    inst = load_instance(write_instance(tmp_path / "hand.json"))

    # ACT
    values = [cost(inst, x) for x in all_bitstrings(3)]

    # ASSERT
    expected = [proposal_cost(C_HAND, EDGES_HAND, W_HAND, x) for x in all_bitstrings(3)]
    assert values == pytest.approx(expected)


@pytest.mark.parametrize("negative_c", [False, True], ids=["c-nonnegative", "c-signed"])
def test__cost__given_random_instance__matches_proposal_formula_on_every_assignment(negative_c: bool) -> None:
    """Differential oracle on a random 7-junction instance built in the proposal's form."""
    # ARRANGE
    rng = np.random.default_rng(11)
    inst = random_instance(rng, n=7, k=3, negative_c=negative_c)
    X = np.array(all_bitstrings(7))

    # ACT
    values = cost(inst, X)

    # ASSERT
    expected = [proposal_cost(inst.c, inst.edges.tolist(), inst.weights, x) for x in X]
    assert values == pytest.approx(expected)


def test__cost__given_single_vector__equals_row_of_batch() -> None:
    # ARRANGE
    inst = random_instance(np.random.default_rng(3), n=6, k=2)
    X = np.array(all_bitstrings(6))[::7]

    # ACT
    singles = [cost(inst, x) for x in X]

    # ASSERT
    assert singles == pytest.approx(cost(inst, X))


def test__cost__given_wrong_length__raises_value_error() -> None:
    # ARRANGE
    inst = random_instance(np.random.default_rng(3), n=6, k=2)

    # ACT / ASSERT
    with pytest.raises(ValueError, match="length 6"):
        cost(inst, [1, 0, 1])


def test__qkp_instance__given_edge_with_i_not_below_j__raises_value_error() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="i < j"):
        QKPInstance(name="x", n=3, k=1, linear=np.zeros(3), edges=[(1, 0)], weights=[1.0], constant=1.0)


def test__adjacency__given_hand_instance__lists_each_pipe_in_both_directions(tmp_path: Path) -> None:
    """Known oracle: junction 0 has neighbour 1 (0.4); 1 has 0 (0.4) and 2 (0.6); 2 has 1 (0.6)."""
    # ARRANGE
    inst = load_instance(write_instance(tmp_path / "hand.json"))

    # ACT
    indptr, indices, wts = inst.adjacency()

    # ASSERT
    assert indptr.tolist() == [0, 1, 3, 4]
    assert indices.tolist() == [1, 0, 2, 1]
    assert wts == pytest.approx([0.4, 0.4, 0.6, 0.6])


# ---------------------------------------------------------------- the project data


def test__instance_paths__given_project_data__finds_90_real_and_104_synthetic_sorted_by_size(project_data: Path) -> None:
    """100 synthetic instances exported from QOpt-Constraint-Handling plus 4 binding 12-junction instances made with
    the same generator for E4 (Project/Data/README.md)."""
    # ACT
    real, synthetic = instance_paths("real", project_data), instance_paths("synthetic", project_data)

    # ASSERT
    assert (len(real), len(synthetic)) == (90, 104)
    sizes = [load_instance(p).n for p in real]
    assert sizes == sorted(sizes)


def test__instance_paths__given_unknown_kind__raises_value_error() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="kind"):
        instance_paths("random")


def test__load_instance__given_every_project_instance__reproduces_stored_gurobi_optimum(project_data: Path) -> None:
    """Regression against logged results: the cost of each stored optimal solution is its stored optimum."""
    # ARRANGE
    paths = instance_paths("all", project_data)

    # ACT
    mismatches = []
    for p in paths:
        inst = load_instance(p)
        x = np.zeros(inst.n)
        x[list(inst.optimal_solution)] = 1
        if len(inst.optimal_solution) > inst.k or abs(cost(inst, x) - inst.optimum) > 1e-9 * max(1, abs(inst.optimum)):
            mismatches.append(p.name)

    # ASSERT
    assert mismatches == []
