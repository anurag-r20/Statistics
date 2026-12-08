"""Exact statevector QAOA for E3 (proposal Sections 2.7, 2.8 and 2.10).

A depth-p circuit with angles theta = (gamma_1, ..., gamma_p, beta_1, ..., beta_p) prepares

    |psi(theta)> = e^{-i beta_p H_M} e^{-i gamma_p F} ... e^{-i beta_1 H_M} e^{-i gamma_1 F} |psi_0>,

with F = diag(f) the phase separator's cost (f in [0, 1]) and H_M the normalized mixer (ground energy -1), the
same operators whose interpolation (1 - s) H_M + s F gives the gaps of E1 and E2.

* XY arms: the state lives on F_k, in the order of ``feasible.FeasibleSpace``, and starts in the Dicke state (the
  uniform superposition over F_k, the ground state of the complete and of any connected XY mixer). The mixer is
  applied exactly by a Lanczos exponential (``KrylovMixer``); for the complete mixer the Krylov space of any vector
  has dimension at most k + 1 (the Johnson graph has k + 1 distinct eigenvalues), so the recursion ends there.
* The penalty arm: the state lives on {0,1}^n, index sum_i x_i 2^i (as ``penalty.full_costs``), starts in
  |+>^n, and the mixer is the transverse field -(1/n) sum_i X_i, whose exponential is a product of one-qubit
  rotations (``TransverseFieldMixer``).

The loss of Section 2.7 is the mean of a per-state value g(x) under the output distribution, or the CVaR of
Section 2.8, the mean of the best fraction eta. Both are exact from the distribution, or estimated from shots.
For the log-rank arms g is the transform f-hat whatever the phase layer (exact f-hat, or a surrogate q); for the
standard arm g is the scaled cost; for the penalty arm, the scaled penalized cost.

The trotterized annealing (TQA) initialization of Sack and Serbyn discretizes s(t) = t / T into p steps of
length dt: gamma_l = s_l dt and beta_l = (1 - s_l) dt with s_l = (l - 1/2) / p.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, comb

import numba as nb
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh_tridiagonal

from mcqaoa.feasible import _drop_ranks

KRYLOV_TOL = 1e-12
KRYLOV_MAX = 80


# ---------------------------------------------------------------- mixers
@nb.njit(cache=True, parallel=True)
def _csr_matvec(indptr, indices, data, x, out):
    """out = M x for a real CSR matrix M and a complex vector x."""
    for r in nb.prange(indptr.size - 1):
        acc = 0j
        for q in range(indptr[r], indptr[r + 1]):
            acc += data[q] * x[indices[q]]
        out[r] = acc


@nb.njit(cache=True, parallel=True)
def _gather_sum(indptr, indices, x, out):
    """out[r] = sum of x over the columns of row r of a 0/1 CSR pattern."""
    for r in nb.prange(indptr.size - 1):
        acc = 0j
        for q in range(indptr[r], indptr[r + 1]):
            acc += x[indices[q]]
        out[r] = acc


class SparseHamiltonian:
    """A real symmetric sparse matrix with a fast complex product (``H @ x``)."""

    def __init__(self, H) -> None:
        H = sp.csr_matrix(H)
        H.sort_indices()
        self.shape = H.shape
        self.indptr, self.indices = H.indptr.astype(np.int64), H.indices.astype(np.int64)
        self.data = H.data.astype(float)

    def __matmul__(self, x):
        out = np.empty(self.shape[0], dtype=complex)
        _csr_matvec(self.indptr, self.indices, self.data, np.ascontiguousarray(x, dtype=complex), out)
        return out


class JohnsonHamiltonian:
    """The normalized complete mixer -(L^T L - k I) / (k (n - k)) of ``feasible.johnson_hamiltonian``, with
    both factors stored as 0/1 patterns so that each product is two parallel gathers."""

    def __init__(self, space) -> None:
        n, k = space.n, space.k
        if k == 0 or k == n:
            raise ValueError("the mixer has no moves on this space")
        idx = _drop_ranks(space.combos, space.binomials)               # row x of L^T: the k subsets of x
        lower = comb(n, k - 1)
        Lt = sp.csr_matrix((np.ones(idx.size), idx.ravel(), np.arange(0, idx.size + 1, k)),
                           shape=(space.size, lower))
        L = Lt.T.tocsr()
        L.sort_indices()
        self.shape = (space.size, space.size)
        self.k, self.scale = k, -1.0 / (k * (n - k))
        self.t_ptr, self.t_idx = Lt.indptr.astype(np.int64), Lt.indices.astype(np.int64)
        self.l_ptr, self.l_idx = L.indptr.astype(np.int64), L.indices.astype(np.int64)
        self._mid = np.empty(lower, dtype=complex)

    def __matmul__(self, x):
        x = np.ascontiguousarray(x, dtype=complex)
        _gather_sum(self.l_ptr, self.l_idx, x, self._mid)
        out = np.empty(self.shape[0], dtype=complex)
        _gather_sum(self.t_ptr, self.t_idx, self._mid, out)
        return self.scale * (out - self.k * x)


def expm_krylov(H, v: np.ndarray, t: float, tol: float = KRYLOV_TOL, m_max: int = KRYLOV_MAX,
                work: np.ndarray | None = None) -> np.ndarray:
    """e^{-i t H} v for a real symmetric H (anything with ``H @ x``), by Lanczos with full reorthogonalization.

    Stops when the a posteriori error estimate b_m |e_m^T e^{-i t T_m} e_1| (Saad 1992) falls below ``tol`` times
    |v|, or when the Krylov space is invariant (b_m ~ 0). ``work`` is an optional (m_max + 1, N) complex buffer."""
    v = np.asarray(v, dtype=complex)
    nv = float(np.linalg.norm(v))
    if nv == 0.0 or t == 0.0:
        return v.copy()
    V = np.empty((m_max + 1, v.size), dtype=complex) if work is None else work
    V[0] = v / nv
    a = np.zeros(m_max)
    b = np.zeros(m_max)
    for j in range(m_max):
        w = np.asarray(H @ V[j], dtype=complex)
        a[j] = np.vdot(V[j], w).real
        w -= a[j] * V[j]
        if j:
            w -= b[j - 1] * V[j - 1]
        Q = V[: j + 1]
        w -= Q.T @ (Q @ w.conj()).conj()  # full reorthogonalization: the basis is short
        bj = float(np.linalg.norm(w))
        if j:
            evals, evecs = eigh_tridiagonal(a[: j + 1], b[:j])
        else:
            evals, evecs = a[:1], np.ones((1, 1))
        y = evecs @ (np.exp(-1j * t * evals) * evecs[0])
        if bj * abs(y[-1]) < tol or bj < 1e-13:
            return nv * (Q.T @ y)
        b[j] = bj
        V[j + 1] = w / bj
    raise RuntimeError(f"Lanczos exponential did not converge in {m_max} steps (|t| = {abs(t):.3g})")


class KrylovMixer:
    """e^{-i beta H_M} on F_k for a normalized XY mixer: a ``JohnsonHamiltonian``, a ``SparseHamiltonian``, or any
    real symmetric operator with ``@`` (a scipy sparse matrix is wrapped in ``SparseHamiltonian``)."""

    def __init__(self, HM) -> None:
        self.HM = SparseHamiltonian(HM) if sp.issparse(HM) else HM
        self.size = HM.shape[0]
        self._work = np.empty((KRYLOV_MAX + 1, self.size), dtype=complex)

    def apply(self, psi: np.ndarray, beta: float) -> np.ndarray:
        return expm_krylov(self.HM, psi, beta, work=self._work)


@nb.njit(cache=True, parallel=True)
def _phase(psi, f, gamma):
    for i in nb.prange(psi.size):
        psi[i] *= np.cos(gamma * f[i]) - 1j * np.sin(gamma * f[i])


@nb.njit(cache=True, parallel=True)
def _rx_all(psi, n, c, s):
    """psi <- prod_q (c I + i s X_q) psi, in place; index sum_q x_q 2^q."""
    half = psi.size // 2
    for q in range(n):
        bit = 1 << q
        for idx in nb.prange(half):
            low = idx & (bit - 1)
            i0 = ((idx >> q) << (q + 1)) | low
            i1 = i0 | bit
            x0 = psi[i0]
            x1 = psi[i1]
            psi[i0] = c * x0 + 1j * s * x1
            psi[i1] = c * x1 + 1j * s * x0


class TransverseFieldMixer:
    """e^{-i beta H_M} on {0,1}^n for H_M = -(1/n) sum_i X_i: the product of e^{i (beta/n) X_i}."""

    def __init__(self, n: int) -> None:
        if n < 1:
            raise ValueError("need at least one qubit")
        self.n = n
        self.size = 1 << n

    def apply(self, psi: np.ndarray, beta: float) -> np.ndarray:
        out = np.array(psi, dtype=complex, copy=True)
        _rx_all(out, self.n, np.cos(beta / self.n), np.sin(beta / self.n))
        return out


@nb.njit(cache=True)
def _pair_rotations(psi, first, second, starts, c, s):
    """For each two-qubit rotation in order: (psi[a], psi[b]) <- (c a + i s b, c b + i s a) over its state pairs."""
    for g in range(starts.size - 1):
        for q in range(starts[g], starts[g + 1]):
            a, b = first[q], second[q]
            xa, xb = psi[a], psi[b]
            psi[a] = c * xa + 1j * s * xb
            psi[b] = c * xb + 1j * s * xa


def ring_layers(n: int) -> list[list[tuple[int, int]]]:
    """The ring's edges in the order the hardware layer applies them: (0,1), (2,3), ...; then (1,2), (3,4), ...;
    for odd n the closing edge (n-1, 0) comes last on its own."""
    edges = [(i, (i + 1) % n) for i in range(n)]
    even = [e for t, e in enumerate(edges) if t % 2 == 0 and not (n % 2 and t == n - 1)]
    odd = [e for t, e in enumerate(edges) if t % 2 == 1]
    last = [edges[-1]] if n % 2 else []
    return [layer for layer in (even, odd, last) if layer]


class RingTrotterMixer:
    """One trotter step of the ring XY mixer on F_k: the product over the ring's edges, in ``ring_layers`` order,
    of e^{i (beta / scale) (X_i X_j + Y_i Y_j) / 2}, the circuit the hardware runs. ``scale`` defaults to the
    largest eigenvalue of the ring's adjacency on F_k, the normalization of the exact mixer."""

    def __init__(self, space, scale: float | None = None) -> None:
        from mcqaoa.feasible import XYMixer, ring_pairs  # noqa: PLC0415 (avoids a cycle at import)
        n = space.n
        self.size = space.size
        self.scale = XYMixer(space, ring_pairs(n)).scale() if scale is None else float(scale)
        occupied = np.zeros((space.size, n), dtype=bool)
        occupied[np.repeat(np.arange(space.size), space.k), space.combos.ravel()] = True
        first, second, starts = [], [], [0]
        for layer in ring_layers(n):
            for i, j in layer:
                rows = np.flatnonzero(occupied[:, i] & ~occupied[:, j])  # i occupied, j empty: its partner swaps them
                moved = space.combos[rows].copy()
                moved[moved == i] = j
                partner = space.rank(np.sort(moved, axis=1))
                first.append(rows)
                second.append(partner)
                starts.append(starts[-1] + rows.size)
        self.first = np.concatenate(first).astype(np.int64)
        self.second = np.concatenate(second).astype(np.int64)
        self.starts = np.array(starts, dtype=np.int64)

    def apply(self, psi: np.ndarray, beta: float) -> np.ndarray:
        out = np.array(psi, dtype=complex, copy=True)
        theta = beta / self.scale
        _pair_rotations(out, self.first, self.second, self.starts, np.cos(theta), np.sin(theta))
        return out


def dicke_start(size: int) -> np.ndarray:
    """The uniform superposition over the basis (the Dicke state on F_k, |+>^n on the full space)."""
    return np.full(size, 1.0 / np.sqrt(size), dtype=complex)


# ---------------------------------------------------------------- the circuit
class QAOA:
    """The depth-p circuit for a mixer (``apply(psi, beta)``) and phase values f, from ``psi0``."""

    def __init__(self, mixer, phase, psi0=None) -> None:
        self.mixer = mixer
        self.phase = np.asarray(phase, dtype=float)
        if self.phase.shape != (mixer.size,):
            raise ValueError(f"phase has shape {self.phase.shape}, the mixer acts on {mixer.size} states")
        self.psi0 = dicke_start(mixer.size) if psi0 is None else np.asarray(psi0, dtype=complex)

    def state(self, theta) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        if theta.ndim != 1 or theta.size % 2:
            raise ValueError("theta must be (gamma_1..gamma_p, beta_1..beta_p)")
        p = theta.size // 2
        psi = self.psi0.copy()
        for gamma, beta in zip(theta[:p], theta[p:]):
            _phase(psi, self.phase, gamma)
            psi = self.mixer.apply(psi, beta)
        return psi

    def probabilities(self, theta) -> np.ndarray:
        q = np.abs(self.state(theta)) ** 2
        return q / q.sum()


def tqa_angles(p: int, dt: float) -> np.ndarray:
    """Trotterized annealing with step dt: gamma_l = s_l dt, beta_l = (1 - s_l) dt, s_l = (l - 1/2) / p."""
    if p < 1:
        raise ValueError("depth must be at least 1")
    s = (np.arange(1, p + 1) - 0.5) / p
    return np.concatenate([s * dt, (1.0 - s) * dt])


# ---------------------------------------------------------------- losses
@dataclass(frozen=True)
class Loss:
    """The loss over per-state values g: the mean (eta = None) or CVaR_eta, exact or from shots."""

    values: np.ndarray
    eta: float | None = None

    def __post_init__(self) -> None:
        g = np.asarray(self.values, dtype=float)
        if self.eta is not None and not 0 < self.eta <= 1:
            raise ValueError("eta must lie in (0, 1]")
        object.__setattr__(self, "values", g)
        object.__setattr__(self, "_order", np.argsort(g, kind="stable"))

    def exact(self, p: np.ndarray) -> float:
        """E_p[g], or the mean of g over the lowest eta of the probability mass (the last state taken in part)."""
        if self.eta is None:
            return float(p @ self.values)
        ps = p[self._order]
        cum = np.cumsum(ps)
        cut = int(np.searchsorted(cum, self.eta))  # states [0, cut) lie wholly inside the mass eta
        inside = float(ps[:cut] @ self.values[self._order[:cut]])
        rest = self.eta - (cum[cut - 1] if cut else 0.0)
        if cut < ps.size:
            inside += rest * self.values[self._order[cut]]
        return inside / self.eta

    def sampled(self, p: np.ndarray, shots: int, rng: np.random.Generator) -> tuple[float, float]:
        """(estimate, its variance estimated from the same shots) from ``shots`` samples of p."""
        counts = rng.multinomial(shots, p)
        idx = np.flatnonzero(counts)
        g, c = self.values[idx], counts[idx]
        if self.eta is not None:
            keep = ceil(self.eta * shots)
            o = np.argsort(g, kind="stable")
            g, c = g[o], c[o]
            c = np.minimum(c, np.maximum(keep - np.concatenate([[0], np.cumsum(c)[:-1]]), 0))
            g, c = g[c > 0], c[c > 0]
        m = int(c.sum())
        mean = float(c @ g) / m
        var = float(c @ (g - mean) ** 2) / max(m - 1, 1) / m
        return mean, var


# ---------------------------------------------------------------- measures
def measures(p: np.ndarray, cost: np.ndarray, optimal: np.ndarray, feasible: np.ndarray | None = None) -> dict:
    """P_opt, the approximation ratio (C_max - E[C | feasible]) / (C_max - C*) over the feasible states, and the
    feasible fraction (1 for the XY arms)."""
    feas = np.ones(p.size, dtype=bool) if feasible is None else np.asarray(feasible, dtype=bool)
    pf = float(p[feas].sum())
    c_f = cost[feas]
    c_max, c_min = float(c_f.max()), float(c_f.min())
    mean_c = float(p[feas] @ c_f) / pf if pf > 0 else float("nan")
    ratio = (c_max - mean_c) / (c_max - c_min) if c_max > c_min else 1.0
    return dict(p_opt=float(p[np.asarray(optimal, dtype=bool)].sum()), approx_ratio=ratio,
                feasible_fraction=pf, mean_cost=mean_c)


def tts99(p_opt: float, shots_per_sample: float = 1.0) -> float:
    """Samples (times ``shots_per_sample``) to see the optimum with probability 0.99: ln 0.01 / ln(1 - P_opt)."""
    if p_opt <= 0:
        return float("inf")
    if p_opt >= 0.99:
        return shots_per_sample
    return shots_per_sample * np.log(0.01) / np.log1p(-p_opt)
