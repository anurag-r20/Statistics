"""The feasible set F_k = {x in {0,1}^n : |x| = k} and the XY mixer restricted to it (proposal Section 2.2).

A state of F_k is stored as its k occupied junctions in increasing order. States are indexed by the colexicographic
rank

    rank(c_0 < c_1 < ... < c_{k-1}) = sum_i binom(c_i, i + 1),

which runs over 0, ..., binom(n, k) - 1, so the basis needs no hash table and works for any n (the bitmask form
of the pilot stops at n = 63).

On two qubits (X X + Y Y)/2 = |01><10| + |10><01|, so the mixer H_M = -(1/2) sum_{(i,j) in M} (X_i X_j + Y_i Y_j)
restricted to F_k is -A, with A the 0/1 adjacency of "move one sensor along a pair of M". The annealing mixer is
H_M / lambda_M, with lambda_M the largest eigenvalue of A, so its ground energy is -1. On the complete graph A is
the Johnson graph J(n, k), which is k(n - k)-regular, so lambda_M = k(n - k).

The Johnson graph also factors through F_{k-1}: with L the 0/1 incidence "y is x minus one sensor" (F_{k-1} by
F_k), (L^T L)[x, x'] counts the (k-1)-sets inside both, which is k on the diagonal, 1 for neighbours and 0
otherwise. So A = L^T L - k I, and ``johnson_hamiltonian`` applies it with 2 k |F_k| nonzeros instead of the
k (n - k) |F_k| of the stored adjacency (8.6e7 at n = 30, k = 6).
"""

from __future__ import annotations

from math import comb

import numba as nb
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh

from mcqaoa.instances import QKPInstance

MAX_STATES = 50_000_000  # enumeration limit (the proposal's SV range ends at 2.5e6)


def binomial_table(n: int, k: int) -> np.ndarray:
    """B[a, b] = binom(a, b) for 0 <= a <= n, 0 <= b <= k + 1, as int64."""
    if comb(n, k) >= 2**62:
        raise OverflowError(f"binom({n}, {k}) does not fit in int64")
    B = np.zeros((n + 1, k + 2), dtype=np.int64)
    for a in range(n + 1):
        for b in range(min(a, k + 1) + 1):
            B[a, b] = comb(a, b)
    return B


@nb.njit(cache=True)
def _colex_enumerate(n, k, total):
    out = np.empty((total, k), dtype=np.int32)
    c = np.arange(k).astype(np.int32)
    for r in range(total):
        out[r] = c
        # colex successor: raise the first entry that has room below the next one, reset the ones before it
        i = 0
        while i < k:
            limit = c[i + 1] if i + 1 < k else n
            if c[i] + 1 < limit:
                c[i] += 1
                for j in range(i):
                    c[j] = j
                break
            i += 1
    return out


@nb.njit(cache=True)
def _rank_rows(combos, B):
    out = np.empty(combos.shape[0], dtype=np.int64)
    for r in range(combos.shape[0]):
        s = 0
        for i in range(combos.shape[1]):
            s += B[combos[r, i], i + 1]
        out[r] = s
    return out


class FeasibleSpace:
    """The basis of F_k in colex order: ``combos[r]`` holds the occupied junctions of state r."""

    def __init__(self, n: int, k: int, max_states: int = MAX_STATES) -> None:
        if not 0 <= k <= n:
            raise ValueError(f"need 0 <= k <= n, got n={n}, k={k}")
        self.n, self.k = n, k
        self.size = comb(n, k)
        if self.size > max_states:
            raise ValueError(f"binom({n}, {k}) = {self.size} states exceeds max_states={max_states}")
        self.binomials = binomial_table(n, k)
        self.combos = _colex_enumerate(n, k, self.size)

    def rank(self, combos) -> np.ndarray:
        """Colex rank of each row of sorted occupied-junction lists (shape (N, k))."""
        c = np.atleast_2d(np.asarray(combos, dtype=np.int32))
        if self.k == 0:
            return np.zeros(c.shape[0], dtype=np.int64)
        return _rank_rows(c.reshape(-1, self.k), self.binomials)

    def bits(self) -> np.ndarray:
        """The states as 0/1 vectors, shape (size, n). Memory size * n bytes: for small spaces and tests."""
        X = np.zeros((self.size, self.n), dtype=np.uint8)
        rows = np.repeat(np.arange(self.size), self.k)
        X[rows, self.combos.ravel()] = 1
        return X


def feasible_costs(instance: QKPInstance, space: FeasibleSpace) -> np.ndarray:
    """C(x) for every state of F_k, in the space's order."""
    if (space.n, space.k) != (instance.n, instance.k):
        raise ValueError("space and instance disagree on n or k")
    c = space.combos
    E = instance.constant + instance.linear[c].sum(axis=1)
    Q = instance.weight_matrix()
    for a in range(space.k):
        for b in range(a + 1, space.k):
            E += Q[c[:, a], c[:, b]]
    return E


# ------------------------------------------------------------------ mixer pairs
def complete_pairs(n: int) -> np.ndarray:
    """All pairs i < j: the complete-graph mixer M = K_n."""
    i, j = np.triu_indices(n, 1)
    return np.column_stack([i, j]).astype(np.int64)


def ring_pairs(n: int, order=None) -> np.ndarray:
    """The ring (order[t], order[t+1 mod n]); the natural order by default (needs n >= 3)."""
    if n < 3:
        raise ValueError("a ring needs at least 3 junctions")
    o = np.arange(n) if order is None else np.asarray(order, dtype=np.int64)
    if sorted(o.tolist()) != list(range(n)):
        raise ValueError("order must be a permutation of range(n)")
    a, b = o, np.roll(o, -1)
    return np.column_stack([np.minimum(a, b), np.maximum(a, b)]).astype(np.int64)


def _pairs_csr(n: int, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if len(pairs) and (pairs.min() < 0 or pairs.max() >= n or np.any(pairs[:, 0] == pairs[:, 1])):
        raise ValueError("pairs must join two different junctions in range(n)")
    G = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    G = ((G + G.T) > 0).tocsr()
    G.sort_indices()
    return G.indptr.astype(np.int64), G.indices.astype(np.int64)


# ------------------------------------------------------------------ XY mixer kernels
@nb.njit(cache=True)
def _contains(combo, v):
    lo, hi = 0, combo.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if combo[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return lo < combo.shape[0] and combo[lo] == v


@nb.njit(cache=True)
def _moved_rank(combo, a, j, B):
    """Rank of combo with entry a removed and junction j inserted (kept sorted)."""
    k = combo.shape[0]
    s = 0
    pos = 0
    placed = False
    for t in range(k):
        if t == a:
            continue
        v = combo[t]
        if not placed and j < v:
            s += B[j, pos + 1]
            pos += 1
            placed = True
        s += B[v, pos + 1]
        pos += 1
    if not placed:
        s += B[j, pos + 1]
    return s


@nb.njit(cache=True, parallel=True)
def _xy_counts(combos, mptr, midx):
    N, k = combos.shape
    counts = np.zeros(N, dtype=np.int64)
    for r in nb.prange(N):
        c = combos[r]
        m = 0
        for a in range(k):
            i = c[a]
            for p in range(mptr[i], mptr[i + 1]):
                if not _contains(c, midx[p]):
                    m += 1
        counts[r] = m
    return counts


@nb.njit(cache=True, parallel=True)
def _xy_fill(combos, mptr, midx, B, indptr, cols):
    N, k = combos.shape
    for r in nb.prange(N):
        c = combos[r]
        q = indptr[r]
        for a in range(k):
            i = c[a]
            for p in range(mptr[i], mptr[i + 1]):
                j = midx[p]
                if not _contains(c, j):
                    cols[q] = _moved_rank(c, a, j, B)
                    q += 1


@nb.njit(cache=True, parallel=True)
def _xy_matvec(combos, mptr, midx, B, x, y):
    N, k = combos.shape
    for r in nb.prange(N):
        c = combos[r]
        acc = 0.0
        for a in range(k):
            i = c[a]
            for p in range(mptr[i], mptr[i + 1]):
                j = midx[p]
                if not _contains(c, j):
                    acc += x[_moved_rank(c, a, j, B)]
        y[r] = acc


class XYMixer:
    """The XY mixer of a pair set M on F_k: the adjacency A (H_M = -A) as a sparse matrix or matrix-free."""

    def __init__(self, space: FeasibleSpace, pairs) -> None:
        self.space = space
        self.mptr, self.midx = _pairs_csr(space.n, pairs)

    def adjacency(self) -> sp.csr_matrix:
        s = self.space
        counts = _xy_counts(s.combos, self.mptr, self.midx)
        indptr = np.zeros(s.size + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        cols = np.empty(indptr[-1], dtype=np.int64)
        _xy_fill(s.combos, self.mptr, self.midx, s.binomials, indptr, cols)
        if indptr[-1] < np.iinfo(np.int32).max:  # int32 indices halve the index memory and speed up the product
            cols, indptr = cols.astype(np.int32), indptr.astype(np.int32)
        A = sp.csr_matrix((np.ones(len(cols)), cols, indptr), shape=(s.size, s.size))
        A.sort_indices()
        return A

    def adjacency_operator(self) -> LinearOperator:
        s = self.space

        def matvec(x):
            x = np.ascontiguousarray(np.ravel(x), dtype=float)
            y = np.empty(s.size)
            _xy_matvec(s.combos, self.mptr, self.midx, s.binomials, x, y)
            return y

        return LinearOperator((s.size, s.size), matvec=matvec, rmatvec=matvec, dtype=float)

    def scale(self, A=None) -> float:
        """lambda_M, the largest eigenvalue of A (Lanczos; exact enough for normalization)."""
        A = self.adjacency_operator() if A is None else A
        if self.space.size == 1:
            return 0.0
        if self.space.size <= 2000:
            dense = A.toarray() if sp.issparse(A) else A @ np.eye(self.space.size)
            return float(np.linalg.eigvalsh(dense)[-1])
        return float(eigsh(A, k=1, which="LA", tol=1e-12, return_eigenvectors=False)[0])

    def hamiltonian(self, matrix_free: bool = False):
        """The normalized mixer H_M / lambda_M = -A / lambda_M, ground energy -1."""
        A = self.adjacency_operator() if matrix_free else self.adjacency()
        lam = self.scale(A)
        if lam <= 0:
            raise ValueError("the mixer has no moves on this space")
        return (-1.0 / lam) * A


# ------------------------------------------------------------------ the complete mixer, factored
@nb.njit(cache=True, parallel=True)
def _drop_ranks(combos, B):
    """out[r, a] = colex rank in F_{k-1} of state r with its a-th sensor removed."""
    N, k = combos.shape
    out = np.empty((N, k), dtype=np.int64)
    for r in nb.prange(N):
        c = combos[r]
        for a in range(k):
            s = 0
            for t in range(k):
                if t < a:
                    s += B[c[t], t + 1]
                elif t > a:
                    s += B[c[t], t]
            out[r, a] = s
    return out


def johnson_hamiltonian(space: FeasibleSpace) -> LinearOperator:
    """The normalized complete-graph mixer -A / (k (n - k)) on F_k, applied as -(L^T L - k I) / (k (n - k)).

    Equal to ``XYMixer(space, complete_pairs(n)).hamiltonian()`` (up to the Lanczos error in its lambda_M), in
    O(k |F_k|) memory and time per product."""
    n, k = space.n, space.k
    if k == 0 or k == n:
        raise ValueError("the mixer has no moves on this space")
    idx = _drop_ranks(space.combos, space.binomials)
    lower = comb(n, k - 1)
    itype = np.int32 if max(lower, idx.size) < np.iinfo(np.int32).max else np.int64
    Lt = sp.csr_matrix((np.ones(idx.size), idx.ravel().astype(itype),
                        np.arange(0, idx.size + 1, k, dtype=itype)), shape=(space.size, lower))
    L = Lt.T.tocsr()
    scale = -1.0 / (k * (n - k))

    def matvec(v):
        v = np.ravel(v)
        return scale * (Lt @ (L @ v) - k * v)

    return LinearOperator((space.size, space.size), matvec=matvec, rmatvec=matvec, dtype=float)
