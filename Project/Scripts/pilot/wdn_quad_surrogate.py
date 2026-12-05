"""Can the log-rank-transformed cost be replaced by a QUBO fitted on the feasible set?

On {x : |x| = k}, fit q(x) = b0 + sum_i b_i x_i + sum_{i<j} b_ij x_i x_j to f(E(x)) by weighted
least squares (weights favour low-energy states so the optimum is kept). A QUBO surrogate costs the
same gates as standard QAOA (one RZZ per nonzero b_ij), so it is hardware-ready.
Reports fit R^2, whether argmin q = true optimum, rank of the true optimum under q, and min gaps.
"""
import itertools
import sys

import numpy as np

from wdn_gap_pilot import enumerate_states, load, min_gap, mixer, transform


def design(masks, n):
    bits = ((masks[:, None] >> np.arange(n)) & 1).astype(float)
    pairs = list(itertools.combinations(range(n), 2))
    quad = np.stack([bits[:, i] * bits[:, j] for i, j in pairs], axis=1)
    return np.hstack([np.ones((len(masks), 1)), bits, quad])


def fit(masks, n, f, E, tail_weight):
    X = design(masks, n)
    r = np.argsort(np.argsort(E))                      # 0 = best
    w = 1.0 + tail_weight / (1.0 + r)                  # heavier weight on the best few states
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], f * sw, rcond=None)
    q = X @ coef
    r2 = 1 - np.sum((f - q) ** 2) / np.sum((f - f.mean()) ** 2)
    return q, r2


if __name__ == "__main__":
    for name in sys.argv[1:]:
        d, n, k, c, V, edges, const = load(name)
        masks, E = enumerate_states(n, k, c, V, const)
        A = mixer(masks, edges)                         # pipe-XY mixer
        f = transform(E, 1.0)
        g_std, _ = min_gap(A, transform(E, None))
        g_f, _ = min_gap(A, f)
        print(f"{name}: n={n} k={k} dim={len(E)}  pipe-XY min gap  std={g_std:.2e}  log-rank={g_f:.2e}", flush=True)
        for tw in (0.0, 1e2, 1e4):
            q, r2 = fit(masks, n, f, E, tw)
            qn = (q - q.min()) / (q.max() - q.min())
            opt = int(np.argmin(E))
            rank_opt = int(np.sum(qn < qn[opt]))
            g_q, _ = min_gap(A, qn)
            print(f"   tail_weight={tw:g}: R2={r2:.3f}  true optimum ranked {rank_opt} under q  "
                  f"min gap with QUBO surrogate={g_q:.2e}", flush=True)
