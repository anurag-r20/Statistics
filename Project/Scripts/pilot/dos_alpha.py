"""Power family of the multicanonical transform:
   f_alpha(E) = E_min + (E_max-E_min) * (logG(E)/logG_max)^... rewritten so that
   f = E_max - (E_max-E_min) * (1 - logG/logG_max)^alpha  (alpha=1 is the plain log-rank transform).
alpha < 1 makes the cost drop steeply just below the typical energy, where the driver's ground state sits."""
import numpy as np
from dos_transform_gap import pspin_model, planted_model, logsumexp_cum_from_top, gap
from scipy.optimize import minimize_scalar

def f_alpha(E, logg, alpha):
    if alpha is None:
        return E.copy()
    order = np.argsort(-E)
    lg = logsumexp_cum_from_top(logg[order])
    logG = np.empty_like(E); logG[order] = lg
    u = 1 - (logG - logG.min()) / (logG.max() - logG.min())   # 0 at top energies, 1 at ground state
    lo, hi = E.min(), E.max()
    return hi - (hi - lo) * u ** alpha

def min_gap(Ef, dm, off, grid=3000):
    ss = np.linspace(1e-3, 1 - 1e-3, grid)
    gs = np.array([gap(s, Ef, dm, off) for s in ss])
    i = int(np.argmin(gs))
    r = minimize_scalar(lambda s: gap(s, Ef, dm, off), bounds=(ss[max(i-1,0)], ss[min(i+1,grid-1)]),
                        method="bounded", options={"xatol": 1e-12})
    return min(r.fun, gs[i]), r.x

if __name__ == "__main__":
    alphas = [None, 1.0, 0.5, 0.3]
    names = ["identity", "a=1", "a=0.5", "a=0.3"]
    print("(A) p-spin p=3")
    for N in (32, 64, 128, 256):
        E, lg, dm, off = pspin_model(N, 3)
        print(f"N={N:4d} " + "  ".join(f"{nm}:{min_gap(f_alpha(E,lg,a),dm,off)[0]:.2e}" for nm, a in zip(names, alphas)))
    for kfrac in (4, 2):
        print(f"(B) planted, p=3, k=n/{kfrac}")
        for n in (32, 64, 128, 256, 512):
            k = n // kfrac
            E, lg, dm, off = planted_model(n, k, 3)
            print(f"n={n:4d} k={k:3d} " + "  ".join(f"{nm}:{min_gap(f_alpha(E,lg,a),dm,off)[0]:.2e}" for nm, a in zip(names, alphas)))
