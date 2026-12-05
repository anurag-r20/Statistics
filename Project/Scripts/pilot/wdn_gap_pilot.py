"""Pilot: minimum annealing gap on real WDN sensor-placement QKP instances, restricted to the
feasible subspace |x| = k (Dicke / XY-mixer dynamics), standard cost vs log-rank transforms.

H(s) = (1 - s) * (-A / lambda_max(A)) + s * F,   F = diag(f(E)) with E scaled to [0, 1].
A = XY mixer adjacency on the feasible subspace, either the complete graph (Johnson graph J(n,k))
or the pipe graph of the network (a sensor hops along a pipe). The exact density of states comes
from enumerating all C(n,k) feasible placements.
"""
import itertools
import json
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.optimize import minimize_scalar

INST = "/mnt/c/Users/rames102/Desktop/QOpt-Constraint-Handling/benchmarks/qkp/instances/"


def load(name):
    d = json.load(open(name if name.endswith(".json") else INST + name + ".json"))
    n = d["num_items"]
    V = np.zeros((n, n))
    edges = []
    for t in d["quadratic_values"]:
        i, j = t["items"]
        V[i, j] += t["value"]
        edges.append((min(i, j), max(i, j)))
    return d, n, d["capacity"], np.array(d["values"], float), V, sorted(set(edges)), float(d.get("constant", 0.0))


def enumerate_states(n, k, c, V, const):
    idx = np.array(list(itertools.combinations(range(n), k)), dtype=np.int64)
    E = const + c[idx].sum(1)
    for a in range(k):
        for b in range(a + 1, k):
            E += V[idx[:, a], idx[:, b]] + V[idx[:, b], idx[:, a]]
    masks = (np.int64(1) << idx).sum(1)
    order = np.argsort(masks)
    return masks[order], E[order]


def mixer(masks, pairs):
    rows, cols = [], []
    for i, j in pairs:
        bi = (masks >> i) & 1
        bj = (masks >> j) & 1
        sel = np.nonzero(bi != bj)[0]
        nb = masks[sel] ^ ((np.int64(1) << i) | (np.int64(1) << j))
        rows.append(sel)
        cols.append(np.searchsorted(masks, nb))
    r = np.concatenate(rows)
    cc = np.concatenate(cols)
    A = sp.csr_matrix((np.ones(len(r)), (r, cc)), shape=(len(masks), len(masks)))
    lam = eigsh(A, k=1, which="LA", return_eigenvectors=False)[0]
    return A / lam


def transform(E, alpha):
    e = (E - E.min()) / (E.max() - E.min())
    if alpha is None:
        return e
    if isinstance(alpha, str):          # control: concave power of the scaled energy, no DOS used
        return e ** float(alpha[3:])
    order = np.argsort(e, kind="stable")
    ranks = np.empty(len(e))
    # G(E) = number of states with energy <= E (ties share the larger count)
    se = e[order]
    G_sorted = np.searchsorted(se, se, side="right").astype(float)
    ranks[order] = G_sorted
    logG = np.log(ranks)
    u = 1 - logG / logG.max()          # 1 at the ground state, 0 at the top
    return 1 - u ** alpha               # 0 at ground, 1 at top; order preserved


def gap(s, A, f):
    H = (-(1 - s)) * A + sp.diags(s * f)
    if H.shape[0] <= 1500:
        ev = np.linalg.eigvalsh(H.toarray())[:2]
    else:
        ev = np.sort(eigsh(H, k=2, which="SA", tol=1e-10, return_eigenvectors=False))
    return ev[1] - ev[0]


def min_gap(A, f, grid=41):
    ss = np.linspace(0.02, 0.98, grid)
    gs = np.array([gap(s, A, f) for s in ss])
    i = int(np.argmin(gs))
    r = minimize_scalar(lambda s: gap(s, A, f), bounds=(ss[max(i - 1, 0)], ss[min(i + 1, grid - 1)]),
                        method="bounded", options={"xatol": 1e-6})
    return min(r.fun, gs[i]), r.x


if __name__ == "__main__":
    names = sys.argv[1:]
    transforms = [("std", None), ("a=1", 1.0), ("a=0.5", 0.5), ("pow.5", "pow0.5")]
    for name in names:
        t0 = time.time()
        d, n, k, c, V, edges, const = load(name)
        masks, E = enumerate_states(n, k, c, V, const)
        Es = np.sort(E)
        ok = abs(Es[0] - d["optimal_objective"]) < 1e-6
        print(f"\n{name.split('/')[-1]}: n={n} k={k} dim={len(E)} Emin={Es[0]:.5f} (Gurobi {d['optimal_objective']:.5f}, match={ok}) "
              f"E1-E0={Es[1]-Es[0]:.2e} range={Es[-1]-Es[0]:.3f}", flush=True)
        for mname, pairs in (("complete-XY", list(itertools.combinations(range(n), 2))), ("pipe-XY", edges)):
            A = mixer(masks, pairs)
            out = []
            for tname, a in transforms:
                f = transform(E, a)
                g, s = min_gap(A, f)
                fs = np.sort(f)
                out.append(f"{tname}: {g:.2e}@s={s:.2f} (end {fs[1]-fs[0]:.1e})")
            print(f"  {mname:11s} " + " | ".join(out), flush=True)
        print(f"  [{time.time()-t0:.0f}s]", flush=True)
