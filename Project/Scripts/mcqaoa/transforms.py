"""The multicanonical transform and the controls it is compared with (proposal Sections 2.3 and 2.8).

    G(E) = |{x in F : C(x) <= E}|,    v(x) = log G(C(x)) / log |F|  in [0, 1],    f_alpha = 1 - (1 - v)^alpha.

alpha = 1 gives f_1 = v, the normalized log-rank; alpha -> infinity gives the threshold-QAOA oracle
1{x not optimal} when the optimum is unique. Costs that differ by at most ``rtol`` times the cost range count as
tied, so the summation order of a cost never changes a rank; tied states share the larger count.

The controls use no density of states: concave powers of the scaled cost (which are given the exact optimum to
scale with), the linear rank G/|F| and the threshold oracle.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

TIE_RTOL = 1e-9


def scale_to_unit(E) -> np.ndarray:
    """(E - min E) / (max E - min E); all zeros when E is constant."""
    E = np.asarray(E, dtype=float)
    span = E.max() - E.min()
    return np.zeros_like(E) if span == 0 else (E - E.min()) / span


def cumulative_counts(E, rtol: float = TIE_RTOL) -> np.ndarray:
    """G(C(x)) for every state: the number of states with cost at most C(x), ties counted together."""
    E = np.asarray(E, dtype=float)
    if E.size == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(E, kind="stable")
    se = E[order]
    tol = rtol * max(se[-1] - se[0], np.finfo(float).tiny)
    new_group = np.concatenate([[True], np.diff(se) > tol])
    group = np.cumsum(new_group) - 1
    last_index = np.flatnonzero(np.concatenate([new_group[1:], [True]]))  # end of each group in sorted order
    counts = np.empty(E.size, dtype=np.int64)
    counts[order] = last_index[group] + 1
    return counts


def log_rank(E, rtol: float = TIE_RTOL) -> np.ndarray:
    """v = log G(C(x)) / log |F|, with |F| the number of states given."""
    E = np.asarray(E, dtype=float)
    if E.size < 2:
        return np.zeros(E.size)
    return np.log(cumulative_counts(E, rtol)) / np.log(E.size)


def f_alpha(v, alpha: float) -> np.ndarray:
    """1 - (1 - v)^alpha for alpha > 0; alpha = inf gives the indicator v > 0."""
    v = np.clip(np.asarray(v, dtype=float), 0.0, 1.0)
    if not alpha > 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    if np.isinf(alpha):
        return (v > 0).astype(float)
    return 1.0 - (1.0 - v) ** alpha


def multicanonical(E, alpha: float = 1.0, rtol: float = TIE_RTOL) -> np.ndarray:
    """f_alpha computed from the exact density of states of the given costs."""
    return f_alpha(log_rank(E, rtol), alpha)


def concave_power(E, p: float) -> np.ndarray:
    """Control: ((E - E_min) / (E_max - E_min))^p with 0 < p <= 1 (uses the exact optimum)."""
    if not 0 < p <= 1:
        raise ValueError(f"p must be in (0, 1], got {p}")
    return scale_to_unit(E) ** p


def linear_rank(E, rtol: float = TIE_RTOL) -> np.ndarray:
    """Control: the linear rank G / |F|, scaled to [0, 1]."""
    return scale_to_unit(cumulative_counts(E, rtol).astype(float))


def threshold_oracle(E, rtol: float = TIE_RTOL) -> np.ndarray:
    """Control: 1{C(x) > C*}, the threshold-QAOA oracle with the threshold at the optimum."""
    E = np.asarray(E, dtype=float)
    tol = rtol * max(E.max() - E.min(), np.finfo(float).tiny)
    return (E > E.min() + tol).astype(float)


FILL_RULES = ("flat", "linear")


def log_cumulative_interpolator(levels, log_g, e_low: float, e_high: float, below: str = "flat",
                                slope_bins: int = 3) -> Callable[[np.ndarray], np.ndarray]:
    """log G(E) from a binned density of states, linear in E between bin edges.

    The bins are SAMC's subregions for increasing levels u_1 < ... < u_{m-1}: E_1 = {C <= u_1}, ...,
    E_m = {C > u_{m-1}}, with log_g[i] = log g_i (-inf for an empty bin). At each level, G(u_j) = sum_{i<=j} g_i
    is known exactly. The knots are (e_low, 0), the levels inside (e_low, e_high), and (e_high, log |F|), where
    e_low is the lowest cost seen, taken to be unique (G = 1), and e_high the highest. log G is interpolated
    linearly between knots and held at log |F| above e_high.

    Below e_low, where nothing was seen, one of the two fill rules of the truncation experiment (E2) applies:
    ``flat`` holds log G at 0, so every unseen state ties with the lowest seen one (a threshold); ``linear``
    continues log G with the secant slope from e_low to the top of the ``slope_bins``-th lowest visited bin, so
    log G is affine in E there and goes negative.
    """
    if below not in FILL_RULES:
        raise ValueError(f"below must be one of {FILL_RULES}, got {below!r}")
    if slope_bins < 1:
        raise ValueError("slope_bins must be at least 1")
    levels = np.asarray(levels, dtype=float)
    g = np.exp(np.asarray(log_g, dtype=float) - np.max(log_g))
    if g.shape != (levels.size + 1,):
        raise ValueError("need one log_g per subregion (len(levels) + 1)")
    if not e_low < e_high:
        raise ValueError("need e_low < e_high")
    with np.errstate(divide="ignore"):  # leading empty subregions give log 0 = -inf, raised to 0 below
        log_cum = np.log(np.cumsum(g)) + np.max(log_g)  # log G at the top of each subregion
    inside = (levels > e_low) & (levels < e_high)
    knots_e = np.concatenate([[e_low], levels[inside], [e_high]])
    knots_l = np.concatenate([[0.0], log_cum[:-1][inside], [log_cum[-1]]])
    knots_l = np.maximum.accumulate(np.maximum(knots_l, 0.0))  # G >= 1 and nondecreasing
    slope = 0.0
    if below == "linear":
        tops = np.concatenate([levels, [e_high]])  # upper edge of each subregion
        visited_tops = np.sort(tops[np.isfinite(np.asarray(log_g, dtype=float)) & (tops > e_low)])
        top = min(visited_tops[min(slope_bins, visited_tops.size) - 1], e_high) if visited_tops.size else e_high
        slope = float(np.interp(top, knots_e, knots_l)) / (top - e_low)

    def log_G(E) -> np.ndarray:
        E = np.asarray(E, dtype=float)
        out = np.interp(E, knots_e, knots_l)
        return np.where(E < e_low, slope * (E - e_low), out) if slope else out

    return log_G
