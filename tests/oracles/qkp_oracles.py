"""Brute-force oracles for the multicanonical QAOA project tests.

Each function is written from the proposal's definitions, not from the production code in Project/Scripts/mcqaoa,
so a bug would have to occur twice in the same way to pass a test. They enumerate, so keep n small (about 12).
"""

from __future__ import annotations

import itertools

import numpy as np

from mcqaoa.instances import QKPInstance


def random_instance(rng: np.random.Generator, n: int, k: int, p_edge: float = 0.4,
                    negative_c: bool = False) -> QKPInstance:
    """A random sensor-placement instance in the proposal's form, converted to the stored expanded form.

    c_i in [0, 1] (or [-1, 1] with negative_c), w_ij in (0, 1] on a random graph that always contains a path, so
    every junction has a pipe.
    """
    edges = {(i, i + 1) for i in range(n - 1)}
    edges |= {(i, j) for i in range(n) for j in range(i + 2, n) if rng.random() < p_edge}
    edges = sorted(edges)
    w = rng.uniform(0.05, 1.0, len(edges))
    c = rng.uniform(-1.0 if negative_c else 0.0, 1.0, n)
    W = np.zeros(n)
    for (i, j), wij in zip(edges, w):
        W[i] += wij
        W[j] += wij
    return QKPInstance(name="random", n=n, k=k, linear=c - W, edges=np.array(edges), weights=w, constant=w.sum())


def proposal_cost(c, edges, w, x) -> float:
    """C(x) = sum_i c_i x_i + sum_(i,j) w_ij (1 - x_i)(1 - x_j), straight from proposal Section 2.1."""
    x = [int(b) for b in x]
    return float(sum(ci * xi for ci, xi in zip(c, x))
                 + sum(wij * (1 - x[i]) * (1 - x[j]) for (i, j), wij in zip(edges, w)))


def all_bitstrings(n: int) -> list[tuple[int, ...]]:
    """Every x in {0,1}^n as a tuple whose position i holds x_i."""
    return list(itertools.product((0, 1), repeat=n))


def index_of(bits) -> int:
    """The production basis index sum_i x_i 2^i of a bit tuple."""
    return sum(int(b) << i for i, b in enumerate(bits))


def xy_adjacency_by_definition(n: int, k: int, pairs) -> tuple[list[frozenset], np.ndarray]:
    """States of F_k as sets, and A[x, y] = 1 iff y is x with one sensor moved along a pair of M."""
    states = [frozenset(s) for s in itertools.combinations(range(n), k)]
    M = {frozenset((int(i), int(j))) for i, j in pairs}
    A = np.zeros((len(states), len(states)))
    for a, x in enumerate(states):
        for b, y in enumerate(states):
            moved = x ^ y
            if len(moved) == 2 and moved in M:
                A[a, b] = 1.0
    return states, A
