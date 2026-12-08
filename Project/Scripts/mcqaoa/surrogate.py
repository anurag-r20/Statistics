"""Quadratic surrogates of the transformed cost (proposal Section 2.5) and their diagnostics.

On F_k every function is a polynomial of degree at most k in x; the circuit's phase layer needs one of degree 2,

    q(x) = b_0 + sum_i b_i x_i + sum_{(i,j) in M_q} b_ij x_i x_j,

fitted by weighted least squares to f-hat_alpha on the states SAMC visited. The weights keep SAMC's measure, flat
over the energy bins: each visited bin gets the same total weight, shared by its samples, times
1 + tau / (1 + rank(x)) for the best samples (rank 0 the lowest sampled cost). ``tempered`` = gamma multiplies the
bin weights by g-hat_J^gamma, a step toward the uniform measure on F_k (gamma = 1), as the check of Section 2.5.

Three patterns M_q: the pipe edges; all pairs; and the pipe edges plus the pairs a Lasso (Tibshirani 1996) picks
from the others, at most ``budget`` of them, fitted to what the pipe fit leaves and then refitted together
(the relaxed Lasso). On F_k, sum_i x_i = k, so the design is rank deficient (b_0 and sum_i b_i are aliased, and
with all pairs so is sum_j b_ij against b_i); the minimum-norm least-squares solution is used, which changes no
fitted value.

The target is v-hat = log G-hat(C(x)) / log binom(n, k), the transform as SAMC estimates it, mapped by f_alpha; it
needs no enumeration of F_k. The phase layer uses q scaled to [0, 1] on F_k, which on hardware is a rescaling of
gamma.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, log

import numpy as np
from sklearn.linear_model import lasso_path

from mcqaoa.estimates import BinnedDOS
from mcqaoa.transforms import f_alpha

PATTERNS = ("pipe", "all", "lasso")
TAU = 10.0          # the rank factor's weight on the best samples, fixed before any fit
LOWEST_BINS = 5     # the "best solutions" diagnostic: samples in the lowest five visited bins


@dataclass(frozen=True)
class Surrogate:
    n: int
    b0: float
    b: np.ndarray        # linear coefficients, shape (n,)
    pairs: np.ndarray    # (m, 2), i < j
    bij: np.ndarray      # shape (m,)
    pattern: str

    def __call__(self, X) -> np.ndarray:
        """q(x) for each 0/1 row of X (shape (N, n))."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        out = self.b0 + X @ self.b
        if self.pairs.size:
            out = out + (X[:, self.pairs[:, 0]] * X[:, self.pairs[:, 1]]) @ self.bij
        return out

    def on_combos(self, combos) -> np.ndarray:
        """q on states given by their occupied junctions (shape (N, k)), without forming 0/1 rows."""
        c = np.asarray(combos, dtype=np.int64)
        out = self.b0 + self.b[c].sum(axis=1)
        if self.pairs.size:
            Q = np.zeros((self.n, self.n))
            Q[self.pairs[:, 0], self.pairs[:, 1]] = self.bij
            Q = Q + Q.T
            for a in range(c.shape[1]):
                for b in range(a + 1, c.shape[1]):
                    out = out + Q[c[:, a], c[:, b]]
        return out


def all_pairs(n: int) -> np.ndarray:
    i, j = np.triu_indices(n, 1)
    return np.column_stack([i, j]).astype(np.int64)


def to_bits(combos, n: int) -> np.ndarray:
    c = np.asarray(combos, dtype=np.int64)
    X = np.zeros((c.shape[0], n), dtype=np.uint8)
    X[np.repeat(np.arange(c.shape[0]), c.shape[1]), c.ravel()] = 1
    return X


def design(X, pairs) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    cols = [np.ones((X.shape[0], 1)), X]
    if len(pairs):
        cols.append(X[:, pairs[:, 0]] * X[:, pairs[:, 1]])
    return np.hstack(cols)


def weighted_lstsq(A, y, w) -> np.ndarray:
    r = np.sqrt(np.asarray(w, dtype=float))
    coef, *_ = np.linalg.lstsq(A * r[:, None], y * r, rcond=None)
    return coef


def _unpack(coef, n, pairs, pattern) -> Surrogate:
    return Surrogate(n=n, b0=float(coef[0]), b=np.asarray(coef[1:n + 1]), pairs=np.asarray(pairs, dtype=np.int64),
                     bij=np.asarray(coef[n + 1:]), pattern=pattern)


@dataclass(frozen=True)
class FitData:
    """Distinct sampled states (0/1 rows), their target f-hat, fit weights, costs and bins."""

    X: np.ndarray
    y: np.ndarray
    w: np.ndarray
    costs: np.ndarray
    regions: np.ndarray


def fit_data(dos: BinnedDOS, n: int, k: int, alpha: float = 1.0, tau: float = TAU, tempered: float = 0.0,
             below: str = "flat") -> FitData:
    """The weighted fitting set from a SAMC estimate run with ``thin`` > 0."""
    if dos.samples is None or len(dos.samples) == 0:
        raise ValueError("the estimate holds no samples (run samc_two_stage with thin > 0)")
    states, inverse = np.unique(np.sort(dos.samples, axis=1), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    regions = np.asarray(dos.sample_regions, dtype=np.int64)
    per_bin = np.bincount(regions, minlength=dos.log_g.size).astype(float)
    w_sample = 1.0 / per_bin[regions]
    if tempered:
        log_g = np.where(np.isfinite(dos.log_g), dos.log_g, -np.inf)
        w_sample = w_sample * np.exp(tempered * (log_g[regions] - np.max(log_g)))
    w = np.bincount(inverse, weights=w_sample, minlength=len(states))
    costs = np.zeros(len(states))
    costs[inverse] = dos.sample_costs
    reg = np.zeros(len(states), dtype=np.int64)
    reg[inverse] = regions
    rank = np.empty(len(states))
    rank[np.argsort(costs, kind="stable")] = np.arange(len(states))
    w = w * (1.0 + tau / (1.0 + rank))
    v = np.clip(dos.log_G(below)(costs) / log(comb(n, k)), 0.0, 1.0)
    return FitData(X=to_bits(states, n), y=f_alpha(v, alpha), w=w / w.sum(), costs=costs, regions=reg)


def lasso_select(data: FitData, base: np.ndarray, candidates: np.ndarray, budget: int) -> np.ndarray:
    """Up to ``budget`` pairs from ``candidates``: the largest Lasso path point within the budget, fitted to the
    residual of the ``base`` pattern's fit."""
    if budget <= 0 or len(candidates) == 0:
        return np.empty((0, 2), dtype=np.int64)
    A = design(data.X, base)
    resid = data.y - A @ weighted_lstsq(A, data.y, data.w)
    Z = data.X[:, candidates[:, 0]].astype(float) * data.X[:, candidates[:, 1]]
    r = np.sqrt(data.w)
    Zc = Z - data.w @ Z               # weighted centring: no intercept in the path
    yc = resid - data.w @ resid
    scale = np.sqrt(data.w @ Zc ** 2)
    keep = scale > 0
    Zs = (Zc[:, keep] / scale[keep]) * r[:, None]
    _, coefs, _ = lasso_path(Zs, yc * r, alphas=100, eps=1e-4, max_iter=20000)
    nnz = (np.abs(coefs) > 0).sum(axis=0)
    ok = np.flatnonzero(nnz <= budget)
    best = coefs[:, ok[-1]] if ok.size else np.zeros(Zs.shape[1])
    chosen = np.flatnonzero(keep)[np.flatnonzero(best)]
    return candidates[chosen]


def fit_surrogate(data: FitData, n: int, pipes: np.ndarray, pattern: str, budget: int | None = None) -> Surrogate:
    """Weighted least squares on the pattern; for "lasso", pipes plus at most ``budget`` (default: as many as there
    are pipes) Lasso-selected pairs."""
    pipes = np.asarray(pipes, dtype=np.int64).reshape(-1, 2)
    if pattern == "pipe":
        pairs = pipes
    elif pattern == "all":
        pairs = all_pairs(n)
    elif pattern == "lasso":
        known = {(int(i), int(j)) for i, j in pipes}
        cand = np.array([p for p in all_pairs(n).tolist() if tuple(p) not in known], dtype=np.int64).reshape(-1, 2)
        extra = lasso_select(data, pipes, cand, len(pipes) if budget is None else budget)
        pairs = np.vstack([pipes, extra])
    else:
        raise ValueError(f"pattern must be one of {PATTERNS}")
    coef = weighted_lstsq(design(data.X, pairs), data.y, data.w)
    return _unpack(coef, n, pairs, pattern)


def diagnostics(q: Surrogate, data: FitData, q_on_F: np.ndarray, optimal: np.ndarray,
                lowest_bins: int = LOWEST_BINS) -> dict:
    """Weighted R^2 on the fit set; the weighted RMS and max error on samples in the lowest visited bins; the rank
    (0 = lowest) under q on F_k of the best optimal state; whether q's minimizer on F_k is optimal."""
    pred = q(data.X)
    mean = data.w @ data.y
    r2 = 1.0 - data.w @ (data.y - pred) ** 2 / (data.w @ (data.y - mean) ** 2)
    low = data.regions <= np.unique(data.regions)[:lowest_bins].max()
    err = data.y[low] - pred[low]
    wl = data.w[low] / data.w[low].sum()
    order = np.argsort(q_on_F, kind="stable")
    rank = np.empty(q_on_F.size, dtype=np.int64)
    rank[order] = np.arange(q_on_F.size)
    opt = np.flatnonzero(np.asarray(optimal, dtype=bool))
    return dict(r2=float(r2), low_rms=float(np.sqrt(wl @ err ** 2)), low_max=float(np.abs(err).max()),
                opt_rank=int(rank[opt].min()), argmin_optimal=bool(np.asarray(optimal)[order[0]]),
                n_pairs=int(len(q.pairs)), n_fit=int(len(data.y)))
