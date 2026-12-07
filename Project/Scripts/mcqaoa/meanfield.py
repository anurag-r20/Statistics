"""Exactly reducible mean-field models for E1, and the semiclassical theory of Section 2.3.

Both models keep the anneal inside a small symmetric subspace, so sizes in the thousands are exact:

* the p-spin ferromagnet with a transverse field: C = -N m^p with m = (2w - N)/N for w up spins, in the N + 1
  Dicke states, with the driver -(1/N) sum_i X_i (ground energy -1);
* the planted k-subset with the complete-graph XY mixer: C = -k (q/k)^p for overlap q with a planted k-subset, in
  the k + 1 overlap classes, with the mixer -A / (k (n - k)) (ground energy -1, the Johnson graph's degree).

This is the experimental normalization (f in [0, 1], mixer ground energy -1), so w = 1 in Section 2.3; the pilot
code used the cost range [-N, N] and the driver -sum_i X_i, which is w = 2. Gaps here are the pilot's divided by
N, and the mixer's own gap at s = 0 is 2/N (p-spin).

Semiclassically, for f_1 = v on the p-spin model, v = h((1 + m)/2) in bits for m > 0 (where log G is the entropy of
the states below m) and v = 1 for m < 0, so the energy is e_s(m) = -(1 - s) sqrt(1 - m^2) + s w h((1 + m)/2).
Its m^2 coefficient (1 - s)/2 - s w/(2 ln 2) changes sign at s* = 1/(1 + w/ln 2) (T6), and above s* the unique
minimum is m* = tanh u*, with sinh u*/u* = s w/((1 - s) ln 2).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma, log

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp

from mcqaoa.transforms import f_alpha, scale_to_unit

LN2 = log(2.0)
TIE_RTOL = 1e-12


def _log_binom(a: int, b: int) -> float:
    return lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1)


@dataclass(frozen=True)
class ReducedModel:
    """A model reduced to classes of states: tridiagonal mixer, one cost and one multiplicity per class."""

    name: str
    cost: np.ndarray        # C on each class
    log_mult: np.ndarray    # log of the number of states in each class
    mixer_diag: np.ndarray  # the normalized mixer (ground energy -1) in the orthonormal class basis
    mixer_off: np.ndarray
    coordinate: np.ndarray  # m for the p-spin model, q/k for the planted model

    @property
    def log_size(self) -> float:
        return float(logsumexp(self.log_mult))

    @property
    def dim(self) -> int:
        return self.cost.size


def pspin(N: int, p: int) -> ReducedModel:
    """The p-spin ferromagnet in the Dicke basis |w>, w = number of up spins, with the driver -(1/N) sum_i X_i."""
    if N < 2 or p < 1:
        raise ValueError("need N >= 2 and p >= 1")
    w = np.arange(N + 1)
    m = (2 * w - N) / N
    return ReducedModel(name=f"pspin(N={N},p={p})", cost=-N * m**p,
                        log_mult=np.array([_log_binom(N, x) for x in w]), mixer_diag=np.zeros(N + 1),
                        mixer_off=-np.sqrt((w[:-1] + 1.0) * (N - w[:-1])) / N, coordinate=m)


def planted(n: int, k: int, p: int) -> ReducedModel:
    """The planted k-subset on the overlap classes q = 0..k, with the complete-graph XY mixer -A / (k (n - k)).

    From a placement with overlap q, a swap moves one sensor: q -> q + 1 in (k - q)^2 ways (an unplanted sensor to
    an empty planted junction), q -> q - 1 in q (n - 2k + q) ways, and stays in q in q (k - q) + (k - q)(n - 2k + q)
    ways. In the basis of uniform superpositions over each class the off-diagonal element is the geometric mean of
    the up and down counts.
    """
    if not 1 <= k < n or 2 * k > n or p < 1:
        raise ValueError("need 1 <= k <= n/2 and p >= 1")
    q = np.arange(k + 1, dtype=float)
    lam = k * (n - k)
    up = (k - q[:-1]) ** 2
    down = q[1:] * (n - 2 * k + q[1:])
    same = q * (k - q) + (k - q) * (n - 2 * k + q)
    return ReducedModel(name=f"planted(n={n},k={k},p={p})", cost=-k * (q / k) ** p,
                        log_mult=np.array([_log_binom(k, int(x)) + _log_binom(n - k, k - int(x)) for x in q]),
                        mixer_diag=-same / lam, mixer_off=-np.sqrt(up * down) / lam, coordinate=q / k)


# ---------------------------------------------------------------- transforms on classes


def class_log_G(model: ReducedModel) -> np.ndarray:
    """log G(C) for each class: log of the number of states with cost at most the class's cost (ties together)."""
    order = np.argsort(model.cost, kind="stable")
    c = model.cost[order]
    tol = TIE_RTOL * max(c[-1] - c[0], np.finfo(float).tiny)
    cum = np.logaddexp.accumulate(model.log_mult[order])
    cum[-1] = model.log_size  # the top group holds every state; pinned so rounding cannot leave v a few ulps below 1,
    # which a cusp (alpha < 1) would amplify to 1e-5 in f
    last = np.flatnonzero(np.concatenate([np.diff(c) > tol, [True]]))  # end of each tie group
    group_end = last[np.searchsorted(last, np.arange(c.size))]
    out = np.empty(c.size)
    out[order] = cum[group_end]
    return out


def transformed(model: ReducedModel, alpha: float | None) -> np.ndarray:
    """The cost in [0, 1]: the scaled cost (alpha None) or f_alpha from the exact density of states."""
    if alpha is None:
        return scale_to_unit(model.cost)
    return f_alpha(class_log_G(model) / model.log_size, alpha)


# ---------------------------------------------------------------- spectra


def _levels(model: ReducedModel, f: np.ndarray, s: float, count: int = 2, vectors: bool = False):
    d = (1 - s) * model.mixer_diag + s * f
    e = (1 - s) * model.mixer_off
    return eigh_tridiagonal(d, e, select="i", select_range=(0, count - 1), eigvals_only=not vectors)


def gap_at(model: ReducedModel, f: np.ndarray, s: float) -> float:
    ev = _levels(model, f, s)
    return float(ev[1] - ev[0])


def ground_coordinate(model: ReducedModel, f: np.ndarray, s: float) -> float:
    """<m> (p-spin) or <q/k> (planted) in the ground state of H(s)."""
    _, V = _levels(model, f, s, count=1, vectors=True)
    return float(np.sum(V[:, 0] ** 2 * model.coordinate))


@dataclass(frozen=True)
class MeanFieldGap:
    gap: float
    s: float


def minimum_gap(model: ReducedModel, f: np.ndarray, grid: int = 2001, s_range=(1e-3, 1 - 1e-3),
                xatol: float = 1e-12, candidates: int = 3) -> MeanFieldGap:
    """Minimum of gap_at over s: a fine grid, then bounded refinement around each of the ``candidates`` lowest local
    minima of the grid. A first-order avoided crossing is narrower than the grid spacing, so the grid value next to
    it can exceed a shallow minimum elsewhere; refining several candidates finds it."""
    ss = np.linspace(s_range[0], s_range[1], grid)
    gs = np.array([gap_at(model, f, s) for s in ss])
    interior = np.flatnonzero((gs[1:-1] <= gs[:-2]) & (gs[1:-1] <= gs[2:])) + 1
    ends = [i for i in (0, grid - 1) if gs[i] == gs.min()]
    cand = sorted(set(interior.tolist() + ends), key=lambda i: gs[i])[:candidates] or [int(np.argmin(gs))]
    best = (float(gs.min()), float(ss[int(np.argmin(gs))]))
    for i in cand:
        lo, hi = ss[max(i - 1, 0)], ss[min(i + 1, grid - 1)]
        r = minimize_scalar(lambda s: gap_at(model, f, s), bounds=(lo, hi), method="bounded",
                            options={"xatol": xatol})
        if r.fun < best[0]:
            best = (float(r.fun), float(r.x))
    return MeanFieldGap(*best)


# ---------------------------------------------------------------- semiclassical theory (Section 2.3, T6)


def s_star(w: float = 1.0) -> float:
    """Where the m^2 coefficient of the alpha = 1 energy changes sign: 1/(1 + w/ln 2)."""
    return 1.0 / (1.0 + w / LN2)


def m2_coefficient(s: float, w: float = 1.0) -> float:
    return (1 - s) / 2 - s * w / (2 * LN2)


def m4_coefficient(s: float, w: float = 1.0) -> float:
    return (1 - s) / 8 - s * w / (12 * LN2)


def binary_entropy(p) -> np.ndarray:
    """h(p) in bits, with h(0) = h(1) = 0."""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return np.where((p <= 0) | (p >= 1), 0.0, h)


def semiclassical_energy(m, s: float, w: float = 1.0, alpha: float = 1.0) -> np.ndarray:
    """e_s(m) = -(1 - s) sqrt(1 - m^2) + s w f(m) for the p-spin model with odd p, where f = 1 - (1 - v)^alpha with
    v = h((1 + m)/2) for m >= 0 and v = 1 for m < 0."""
    m = np.asarray(m, dtype=float)
    v = np.where(m >= 0, binary_entropy((1 + m) / 2), 1.0)
    return -(1 - s) * np.sqrt(1 - m**2) + s * w * (1 - (1 - v) ** alpha)


def predicted_magnetization(s: float, w: float = 1.0) -> float:
    """m*(s): 0 for s <= s*, else tanh u* with sinh(u*)/u* = s w/((1 - s) ln 2)."""
    r = s * w / ((1 - s) * LN2)
    if r <= 1:
        return 0.0
    u = brentq(lambda u: np.sinh(u) / u - r, 1e-12, 60.0)
    return float(np.tanh(u))


# ---------------------------------------------------------------- the design rule (Section 2.3)
#
# On the macroscopic scale (x = q/k or m of order 1, sizes to infinity) the energy of the class at x is
# e_s(x) = (1 - s) e_M(x) + s f(x). The start sits at the typical x0 with e_M(x0) = -1; the target is the
# lowest-cost class. The endpoint energies cross at s_cross; the typical point turns unstable where
# (1 - s) e_M''(x0) + s f''(x0) changes sign, at s_loc = K_M / (K_M - K_f). The rule: choose f so that
# s_loc < s_cross, and the transition is predicted to be continuous. A cusp (alpha < 1) has K_f = -inf (s_loc = 0);
# alpha > 1 flattens f at x0 (K_f = 0, s_loc = 1).


def _entropy(x) -> np.ndarray:
    """Binary entropy in nats."""
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(x * np.log(x) + (1 - x) * np.log(1 - x))
    return np.where((x <= 0) | (x >= 1), 0.0, h)


@dataclass(frozen=True)
class Landscape:
    """The classical energy e_s(x) = (1 - s) e_M(x) + s f(x) on the macroscopic coordinate x of a model."""

    e_m: object
    f: object
    x0: float        # the typical point, where the anneal starts
    x1: float        # the lowest-cost point
    alpha: float | None
    lo: float        # the domain of x
    hi: float

    def energy(self, x, s: float) -> np.ndarray:
        return (1 - s) * self.e_m(x) + s * self.f(x)


@dataclass(frozen=True)
class DesignRule:
    s_loc: float
    s_cross: float

    @property
    def continuous(self) -> bool:
        """The rule's prediction: the typical point turns unstable before the endpoint energies cross. It assumes f
        is flat at the typical point, as every density-of-states transform is."""
        return self.s_loc < self.s_cross


def design_rule(L: Landscape, h: float = 1e-4) -> DesignRule:
    start_mixer, target_mixer = float(L.e_m(L.x0)), float(L.e_m(L.x1))
    A, B = start_mixer - target_mixer, float(L.f(L.x0)) - float(L.f(L.x1))
    s_cross = A / (A - B) if A != B else float("nan")  # (1 - s) start + s f0 = (1 - s) target + s f1
    if L.alpha is not None and L.alpha < 1:
        return DesignRule(s_loc=0.0, s_cross=float(s_cross))
    K_M = float((L.e_m(L.x0 + h) - 2 * L.e_m(L.x0) + L.e_m(L.x0 - h)) / h**2)
    side = 1.0 if L.x1 > L.x0 else -1.0  # the instability is on the low-cost side
    K_f = float((L.f(L.x0 + 2 * side * h) - 2 * L.f(L.x0 + side * h) + L.f(L.x0)) / h**2)
    s_loc = K_M / (K_M - K_f) if K_f < 0 else 1.0
    return DesignRule(s_loc=float(s_loc), s_cross=float(s_cross))


@dataclass(frozen=True)
class ClassicalPath:
    s: np.ndarray
    x_star: np.ndarray   # the global minimizer of e_s on a fine grid
    jump: float          # the largest change of x_star between neighbouring s
    s_jump: float        # where it happens
    barrier: float       # at s_jump, how far e_s rises between the two minimizers above the higher of them

    @property
    def first_order(self) -> bool:
        """A jump across a barrier: two separated minima exchange the global minimum. A continuous onset such as
        m* ~ sqrt(s - s*) can move x_star quickly between grid points, but e_s falls monotonically along the way."""
        return self.barrier > 1e-9 * max(1.0, abs(self.jump))


def classical_path(L: Landscape, n_s: int = 2001, n_x: int = 20001) -> ClassicalPath:
    """The exact classical criterion: does the global minimizer of e_s(x) jump across a barrier as s goes from 0 to
    1?"""
    xs = np.linspace(L.lo, L.hi, n_x)
    em, fx = L.e_m(xs), L.f(xs)
    ss = np.linspace(0.0, 1.0, n_s)[1:-1]
    idx = np.array([int(np.argmin((1 - s) * em + s * fx)) for s in ss])
    x_star = xs[idx]
    d = np.abs(np.diff(x_star))
    j = int(np.argmax(d))
    s_mid = 0.5 * (ss[j] + ss[j + 1])
    e = (1 - s_mid) * em + s_mid * fx
    a, b = sorted((idx[j], idx[j + 1]))
    barrier = float(e[a:b + 1].max() - max(e[a], e[b])) if b > a + 1 else 0.0
    return ClassicalPath(s=ss, x_star=x_star, jump=float(d[j]), s_jump=float(s_mid), barrier=barrier)


def pspin_landscape(p: int, alpha: float | None, w: float = 1.0) -> Landscape:
    """p-spin with odd p: e_M(m) = -sqrt(1 - m^2); f is the scaled cost w (1 - m^p)/2 (alpha None) or f_alpha with
    v = h((1 + m)/2) for m >= 0 and v = 1 below."""
    def e_m(m):
        return -np.sqrt(np.clip(1 - np.asarray(m, dtype=float) ** 2, 0.0, None))

    def f(m):
        m = np.asarray(m, dtype=float)
        if alpha is None:
            return w * (1 - m**p) / 2
        v = np.where(m >= 0, binary_entropy((1 + m) / 2), 1.0)
        return w * (1 - (1 - v) ** alpha)

    return Landscape(e_m=e_m, f=f, x0=0.0, x1=1.0, alpha=alpha, lo=-1.0, hi=1.0)


def planted_landscape(n: int, k: int, p: int, alpha: float | None) -> Landscape:
    """Planted k-subset with x = q/k: e_M(x) = (d + 2 o)(x) from the class counts (minimized over the hopping phase),
    and f the scaled cost 1 - x^p (alpha None) or f_alpha with the large-deviation form of log G,
    v = [k H(x) + (n - k) H(k (1 - x)/(n - k))] / (n H(k/n)) for x >= k/n and v = 1 below."""
    lam = k * (n - k)
    x0 = k / n

    def e_m(x):
        q = np.asarray(x, dtype=float) * k
        up = np.maximum(k - q, 0.0) ** 2
        down = np.maximum(q * (n - 2 * k + q), 0.0)
        same = q * (k - q) + (k - q) * (n - 2 * k + q)
        return (-same - 2 * np.sqrt(up * down)) / lam

    def f(x):
        x = np.asarray(x, dtype=float)
        if alpha is None:
            return 1 - x**p
        with np.errstate(invalid="ignore"):
            v = (k * _entropy(x) + (n - k) * _entropy(k * (1 - x) / (n - k))) / (n * _entropy(x0))
        v = np.where(x >= x0, np.clip(v, 0.0, 1.0), 1.0)
        return 1 - (1 - v) ** alpha

    return Landscape(e_m=e_m, f=f, x0=x0, x1=1.0, alpha=alpha, lo=0.0, hi=1.0)


def pspin_design(p: int, alpha: float | None, w: float = 1.0) -> DesignRule:
    return design_rule(pspin_landscape(p, alpha, w))


def planted_design(n: int, k: int, p: int, alpha: float | None) -> DesignRule:
    return design_rule(planted_landscape(n, k, p, alpha))
