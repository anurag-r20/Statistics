"""The penalty baseline on {0,1}^n and its penalty range (proposal Section 2.9).

    C_rho(x) = C(x) + rho (|x| - k)^2,   start |+>^n,   mixer -(1/n) sum_i X_i (ground energy -1).

A state x of {0,1}^n is indexed by the integer sum_i x_i 2^i. The full cost vector is built along a Gray code,
so each of the 2^n steps flips one bit and costs O(degree).

Thresholds, with C*_m = min_{|x| = m} C(x):
    rho*     = max_{m != k} (C*_k - C*_m) / (m - k)^2    exact: above it every minimizer of C_rho is feasible
    rho_det  = max_i max(c_i, W_i - c_i)                  worst case, needs only w_ij >= 0
    kappa    = (max_F C - min_F C) / (max_x C_rho - min_x C_rho)   share of the scaled range left to the cost

rho_det: removing sensor i changes C by -c_i + sum_{j~i} w_ij (1 - x_j) <= W_i - c_i, adding it changes C by
c_i - sum_{j~i} w_ij (1 - x_j) <= c_i, and either step towards |x| = k lowers the penalty by at least rho. So for
rho > rho_det every infeasible x has a neighbour with smaller C_rho, and rho* <= rho_det. (The proposal's
max(c_i, W_i) assumed c_i >= 0, which fails on six real networks with negative demands.)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numba as nb
import numpy as np
from scipy.sparse.linalg import LinearOperator

from mcqaoa.instances import QKPInstance

MAX_QUBITS = 28


@nb.njit(cache=True)
def _gray_costs(linear, indptr, indices, wts, constant, n):
    N = 1 << n
    out = np.empty(N)
    occ = np.zeros(n, dtype=np.bool_)
    E = constant
    out[0] = E
    g = 0
    for t in range(1, N):
        b = 0
        tt = t
        while (tt & 1) == 0:
            tt >>= 1
            b += 1
        d = 0.0
        for p in range(indptr[b], indptr[b + 1]):
            if occ[indices[p]]:
                d += wts[p]
        if occ[b]:
            E -= linear[b] + d
            occ[b] = False
        else:
            E += linear[b] + d
            occ[b] = True
        g ^= 1 << b
        out[g] = E
    return out


def full_costs(instance: QKPInstance) -> np.ndarray:
    """C(x) for all 2^n states, indexed by sum_i x_i 2^i."""
    if instance.n > MAX_QUBITS:
        raise ValueError(f"2^{instance.n} states exceeds the limit of 2^{MAX_QUBITS}")
    indptr, indices, wts = instance.adjacency()
    return _gray_costs(instance.linear, indptr, indices, wts, instance.constant, instance.n)


def hamming_weights(n: int) -> np.ndarray:
    """|x| for every index 0, ..., 2^n - 1."""
    if n > MAX_QUBITS:
        raise ValueError(f"2^{n} states exceeds the limit of 2^{MAX_QUBITS}")
    return np.bitwise_count(np.arange(1 << n, dtype=np.uint32)).astype(np.int64)


def penalty_costs(costs, weights, k: int, rho: float) -> np.ndarray:
    """C_rho = C + rho (|x| - k)^2 on the full space."""
    return np.asarray(costs, dtype=float) + rho * (np.asarray(weights) - k) ** 2


@nb.njit(cache=True, parallel=True)
def _tf_matvec(v, n, out):
    N = v.shape[0]
    for x in nb.prange(N):
        acc = 0.0
        for i in range(n):
            acc += v[x ^ (1 << i)]
        out[x] = -acc / n


def transverse_field(n: int) -> LinearOperator:
    """-(1/n) sum_i X_i on 2^n amplitudes, matrix-free."""
    N = 1 << n

    def matvec(v):
        v = np.ascontiguousarray(np.ravel(v), dtype=float)
        out = np.empty(N)
        _tf_matvec(v, n, out)
        return out

    return LinearOperator((N, N), matvec=matvec, rmatvec=matvec, dtype=float)


@nb.njit(cache=True)
def _minima_by_weight(costs, weights, n):
    out = np.full(n + 1, np.inf)
    for x in range(costs.shape[0]):
        w = weights[x]
        if costs[x] < out[w]:
            out[w] = costs[x]
    return out


def cardinality_minima(costs, weights, n: int) -> np.ndarray:
    """C*_m = min_{|x| = m} C(x) for m = 0, ..., n, from the full cost vector."""
    return _minima_by_weight(np.asarray(costs, dtype=float), np.asarray(weights, dtype=np.int64), n)


def exact_threshold(minima, k: int) -> tuple[float, int]:
    """rho* and the cardinality m that attains it, from C*_m for every m listed (a dict or a full array)."""
    items = minima.items() if isinstance(minima, dict) else enumerate(minima)
    table = {int(m): float(v) for m, v in items}
    if k not in table or len(table) < 2:
        raise ValueError("need C*_k and at least one other cardinality")
    best, arg = -np.inf, -1
    for m, v in sorted(table.items()):
        if m != k:
            term = (table[k] - v) / (m - k) ** 2
            if term > best:
                best, arg = term, m
    return float(best), arg


@dataclass
class ThresholdResult:
    rho_star: float
    m_star: int
    minima: dict[int, float] = field(default_factory=dict)  # C*_m for every m evaluated
    max_distance: int = 0                                   # largest |m - k| evaluated


def pruned_threshold(minimum_at: Callable[[int], float], n: int, k: int, c_k: float, lower_bound: float) \
        -> ThresholdResult:
    """rho* from C*_m at cardinalities moving out from k, stopping once no farther m can raise it.

    The term for |m - k| = d is at most (C*_k - lower_bound) / d^2 for any lower bound on C, so the search stops
    after distance d when that bound at d + 1 is at most the running maximum.
    """
    if not 0 <= k <= n or n < 1:
        raise ValueError("need 0 <= k <= n and n >= 1")
    minima = {k: float(c_k)}
    best, arg, d = -np.inf, -1, 1
    while True:
        for m in (k - d, k + d):
            if 0 <= m <= n:
                minima[m] = float(minimum_at(m))
                term = (c_k - minima[m]) / d**2
                if term > best:
                    best, arg = term, m
        if k - d <= 0 and k + d >= n:
            break
        if (c_k - lower_bound) / (d + 1) ** 2 <= best:
            break
        d += 1
    return ThresholdResult(rho_star=float(best), m_star=arg, minima=minima, max_distance=d)


REGIME_RTOL = 1e-6


def threshold_regime(rho_star: float, feasible_range: float, rtol: float = REGIME_RTOL) -> str:
    """'binding' (rho* > 0), 'tied' (rho* = 0 to within rtol of the feasible cost range) or 'slack' (rho* < 0)."""
    tol = rtol * max(abs(feasible_range), np.finfo(float).tiny)
    if rho_star > tol:
        return "binding"
    return "tied" if rho_star >= -tol else "slack"


def worst_case_threshold(instance: QKPInstance) -> float:
    """rho_det = max_i max(c_i, W_i - c_i)."""
    c, W = instance.c, instance.degree_weight
    return float(np.max(np.maximum(c, W - c)))


def kappa(feasible_max: float, feasible_min: float, penalty_max: float, penalty_min: float) -> float:
    """Share of the scaled [0, 1] range of C_rho occupied by the feasible costs."""
    span = penalty_max - penalty_min
    if span <= 0:
        raise ValueError("C_rho is constant")
    return (feasible_max - feasible_min) / span


def kappa_full(costs, weights, k: int, rho: float) -> float:
    """kappa(rho) from the full cost vector."""
    costs = np.asarray(costs, dtype=float)
    feasible = costs[np.asarray(weights) == k]
    P = penalty_costs(costs, weights, k, rho)
    return kappa(feasible.max(), feasible.min(), P.max(), P.min())
