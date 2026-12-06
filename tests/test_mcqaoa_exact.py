from __future__ import annotations

import numpy as np
import pytest
from enumeration_solver import EnumerationSolver
from qkp_oracles import proposal_cost, random_instance

from mcqaoa.exact import gurobi_available, solve
from mcqaoa.instances import cost

pytestmark = pytest.mark.skipif(not gurobi_available(), reason="gurobipy or a Gurobi license is not available")

N = 8


def instance(seed: int):
    return random_instance(np.random.default_rng(seed), n=N, k=3, negative_c=seed % 2 == 1)


def objective(inst):
    return lambda x: proposal_cost(inst.c, inst.edges.tolist(), inst.weights, x)


@pytest.mark.parametrize("m", range(N + 1))
def test__solve__given_cardinality__matches_enumerated_minimum(m: int) -> None:
    """Pseudo-oracle: brute force over |x| = m."""
    # ARRANGE
    inst = instance(m)

    # ACT
    r = solve(inst, cardinality=m, threads=1)

    # ASSERT
    best = EnumerationSolver(objective(inst), lambda x: sum(x) == m).run(N)
    assert r.optimal
    assert r.value == pytest.approx(best.objective_value, abs=1e-7)
    assert len(r.solution) == m


@pytest.mark.parametrize("seed", range(3))
def test__solve__given_maximize_on_feasible_set__matches_enumerated_maximum(seed: int) -> None:
    # ARRANGE
    inst = instance(seed)

    # ACT
    r = solve(inst, cardinality=inst.k, maximize=True, threads=1)

    # ASSERT
    best = EnumerationSolver(lambda x: -objective(inst)(x), lambda x: sum(x) == inst.k).run(N)
    assert r.value == pytest.approx(-best.objective_value, abs=1e-7)


@pytest.mark.parametrize("rho", [0.0, 0.3, 2.0])
def test__solve__given_penalty_maximum__matches_enumerated_maximum_of_c_rho(rho: float) -> None:
    # ARRANGE
    inst = instance(5)
    penalized = lambda x: objective(inst)(x) + rho * (sum(x) - inst.k) ** 2  # noqa: E731

    # ACT
    r = solve(inst, maximize=True, rho=rho, threads=1)

    # ASSERT
    best = EnumerationSolver(lambda x: -penalized(x)).run(N)
    assert r.value == pytest.approx(-best.objective_value, abs=1e-7)


def test__solve__given_no_constraint__returns_global_minimum_with_valid_bound() -> None:
    # ARRANGE
    inst = instance(2)

    # ACT
    r = solve(inst, threads=1)

    # ASSERT
    best = EnumerationSolver(objective(inst)).run(N)
    assert r.value == pytest.approx(best.objective_value, abs=1e-7)
    assert r.bound <= r.value + 1e-9
    x = np.zeros(N)
    x[list(r.solution)] = 1
    assert cost(inst, x) == pytest.approx(r.value, abs=1e-7)
