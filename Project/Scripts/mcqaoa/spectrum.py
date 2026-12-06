"""Annealing gaps of H(s) = (1 - s) H_M + s diag(f) for s in [0, 1] (proposal Sections 2.2 and 2.6).

H_M is the normalized mixer (ground energy -1): -A / lambda_M for the XY arms on F_k, or -(1/n) sum_i X_i for the
penalty arm on {0,1}^n. It may be a dense array, a sparse matrix or a scipy LinearOperator; f is the transformed
cost in [0, 1] on the same basis.

The minimum gap is searched as in the pilot: a grid on [0.02, 0.98], then a bounded scalar minimization around the
smallest grid value. The ends are left out because a degenerate optimum (ties in f) closes the gap at s = 1
without slowing the anneal; the final gap of f is reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import LinearOperator, eigsh

DENSE_MAX = 600  # above this, Lanczos for the two lowest eigenvalues is much faster than a full dense solve


@dataclass(frozen=True)
class GapResult:
    gap: float               # minimum gap found
    s: float                 # where it occurs
    grid_s: np.ndarray       # the coarse grid
    grid_gaps: np.ndarray    # gaps on the coarse grid
    final_gap: float         # f_(2) - f_(1): the gap at s = 1


def _hamiltonian(HM, f: np.ndarray, s: float):
    if isinstance(HM, LinearOperator):
        def matvec(v):
            v = np.ravel(v)
            return (1 - s) * (HM @ v) + s * f * v

        return LinearOperator(HM.shape, matvec=matvec, rmatvec=matvec, dtype=float)
    if sp.issparse(HM):
        return ((1 - s) * HM + sp.diags(s * f)).tocsr()
    return (1 - s) * np.asarray(HM) + np.diag(s * f)


def lowest_two(H) -> tuple[float, float]:
    """The two lowest eigenvalues of a symmetric matrix or LinearOperator."""
    N = H.shape[0]
    if N < 2:
        raise ValueError("a gap needs at least two states")
    if N <= DENSE_MAX and not isinstance(H, LinearOperator):
        dense = H.toarray() if sp.issparse(H) else H
        ev = np.linalg.eigvalsh(dense)
        return float(ev[0]), float(ev[1])
    ev = np.sort(eigsh(H, k=2, which="SA", tol=1e-10, return_eigenvectors=False))
    return float(ev[0]), float(ev[1])


def gap_at(HM, f, s: float) -> float:
    """E_1(s) - E_0(s)."""
    f = np.asarray(f, dtype=float)
    if HM.shape != (len(f), len(f)):
        raise ValueError(f"mixer shape {HM.shape} does not match {len(f)} costs")
    e0, e1 = lowest_two(_hamiltonian(HM, f, s))
    return e1 - e0


def minimum_gap(HM, f, grid: int = 41, s_range=(0.02, 0.98), xatol: float = 1e-6) -> GapResult:
    """Minimum of gap_at over s in s_range: coarse grid, then bounded refinement."""
    f = np.asarray(f, dtype=float)
    ss = np.linspace(s_range[0], s_range[1], grid)
    gs = np.array([gap_at(HM, f, s) for s in ss])
    i = int(np.argmin(gs))
    lo, hi = ss[max(i - 1, 0)], ss[min(i + 1, grid - 1)]
    r = minimize_scalar(lambda s: gap_at(HM, f, s), bounds=(lo, hi), method="bounded", options={"xatol": xatol})
    gap, s_min = (float(r.fun), float(r.x)) if r.fun < gs[i] else (float(gs[i]), float(ss[i]))
    fs = np.sort(f)
    return GapResult(gap=gap, s=s_min, grid_s=ss, grid_gaps=gs, final_gap=float(fs[1] - fs[0]))
