"""Pilot: does a density-of-states (multicanonical) transform of the cost change the
quantum-annealing minimum gap from exponential to polynomial?

Two exactly reducible models (dynamics stay in a small symmetric subspace):
  (A) unconstrained p-spin ferromagnet, transverse-field mixer, Dicke basis (dim N+1);
  (B) constrained analog: Hamming weight k fixed, complete-graph XY mixer (Johnson graph
      J(n,k)), cost = -k (q/k)^p with q = overlap with a planted k-subset; basis = overlap
      classes q = 0..k.
Cost transforms (both rescaled to the same [E_min, E_max] range):
  'identity'  : f(E) = E
  'logcdf'    : f(E) = log G(E), G(E) = #{x : E(x) <= E}   (multicanonical / log-rank)
"""
import numpy as np
from math import lgamma
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize_scalar


def logbinom(a, b):
    return lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1)


def logsumexp_cum_from_top(logg):
    # G(level i) = sum_{j >= i} g_j  (levels ordered so higher index = lower energy)
    out = np.empty_like(logg)
    acc = -np.inf
    for i in range(len(logg) - 1, -1, -1):
        acc = np.logaddexp(acc, logg[i])
        out[i] = acc
    return out


def transform(E, logg, kind):
    if kind == "identity":
        return E.copy()
    order = np.argsort(-E)            # highest energy first ... lowest last
    logG_sorted = logsumexp_cum_from_top(logg[order])
    f = np.empty_like(E)
    f[order] = logG_sorted
    lo, hi = E.min(), E.max()
    return lo + (hi - lo) * (f - f.min()) / (f.max() - f.min())


def pspin_model(N, p):
    w = np.arange(N + 1)                  # number of up spins
    m = (2 * w - N) / N
    E = -N * m ** p
    logg = np.array([logbinom(N, x) for x in w])
    off = -np.sqrt((w[:-1] + 1) * (N - w[:-1]))   # -sum X_i in Dicke basis
    diag_mix = np.zeros(N + 1)
    return E, logg, diag_mix, off


def planted_model(n, k, p):
    q = np.arange(k + 1)
    E = -k * (q / k) ** p
    logg = np.array([logbinom(k, x) + logbinom(n - k, k - x) for x in q])
    up = (k - q[:-1]) ** 2                      # q -> q+1 neighbor counts
    down = (q[1:]) * (n - 2 * k + q[1:])        # q+1 -> q neighbor counts
    off = -np.sqrt(up * down) / (n - k)          # -A / (n-k), symmetrized
    same = q * (k - q) + (k - q) * (n - 2 * k + q)
    diag_mix = -same / (n - k)
    return E, logg, diag_mix, off


def gap(s, Ef, diag_mix, off):
    d = (1 - s) * diag_mix + s * Ef
    e = (1 - s) * off
    ev = eigh_tridiagonal(d, e, select="i", select_range=(0, 1), eigvals_only=True)
    return ev[1] - ev[0]


def min_gap(Ef, diag_mix, off, grid=400):
    ss = np.linspace(1e-3, 1 - 1e-3, grid)
    gs = np.array([gap(s, Ef, diag_mix, off) for s in ss])
    i = int(np.argmin(gs))
    a, b = ss[max(i - 1, 0)], ss[min(i + 1, grid - 1)]
    r = minimize_scalar(lambda s: gap(s, Ef, diag_mix, off), bounds=(a, b), method="bounded",
                        options={"xatol": 1e-10})
    return min(r.fun, gs[i]), r.x


if __name__ == "__main__":
    print("(A) p-spin ferromagnet, transverse field")
    for p in (3, 5):
        for N in (16, 32, 64, 96, 128, 192):
            E, logg, dm, off = pspin_model(N, p)
            row = [f"p={p} N={N:4d}"]
            for kind in ("identity", "logcdf"):
                g, s = min_gap(transform(E, logg, kind), dm, off)
                row.append(f"{kind:8s} gap={g:.3e} at s={s:.3f}")
            print("  ".join(row))
    print("\n(B) planted k-subset, Hamming weight k, complete-graph XY mixer")
    for p in (3, 5):
        for n in (16, 32, 64, 128, 256, 512):
            k = n // 4
            E, logg, dm, off = planted_model(n, k, p)
            row = [f"p={p} n={n:4d} k={k:3d}"]
            for kind in ("identity", "logcdf"):
                g, s = min_gap(transform(E, logg, kind), dm, off)
                row.append(f"{kind:8s} gap={g:.3e} at s={s:.3f}")
            print("  ".join(row))
