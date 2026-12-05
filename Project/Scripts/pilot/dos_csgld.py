"""CSGLD-style flattened energy as the quantum cost: f = E + zeta * lam * log g(E),
lam puts log g on the energy scale. Compared against identity and the alpha=0.3 log-rank transform."""
import numpy as np
from dos_transform_gap import pspin_model, planted_model
from dos_alpha import f_alpha, min_gap

def f_csgld(E, logg, zeta):
    lam = (E.max() - E.min()) / (logg.max() - logg.min())
    return E + zeta * lam * (logg - logg.max())

print("(A) p-spin p=3")
for N in (64, 128, 256):
    E, lg, dm, off = pspin_model(N, 3)
    out = [f"id:{min_gap(E,dm,off)[0]:.2e}", f"a=0.3:{min_gap(f_alpha(E,lg,0.3),dm,off)[0]:.2e}"]
    out += [f"z={z}:{min_gap(f_csgld(E,lg,z),dm,off)[0]:.2e}" for z in (0.5, 1.0, 2.0)]
    print(f"N={N:4d} " + "  ".join(out))
for kfrac in (4, 2):
    print(f"(B) planted p=3 k=n/{kfrac}")
    for n in (64, 128, 256, 512):
        k = n // kfrac
        E, lg, dm, off = planted_model(n, k, 3)
        out = [f"id:{min_gap(E,dm,off)[0]:.2e}", f"a=0.3:{min_gap(f_alpha(E,lg,0.3),dm,off)[0]:.2e}"]
        out += [f"z={z}:{min_gap(f_csgld(E,lg,z),dm,off)[0]:.2e}" for z in (0.5, 1.0, 2.0)]
        print(f"n={n:4d} " + "  ".join(out))
