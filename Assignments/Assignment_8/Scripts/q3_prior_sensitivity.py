"""
STAT546 HW8, Problem 3, sensitivity of the sparse Landsat network to the strength of the prior,
from one random start (seed 0). The main study (q3_landsat.py) uses the authors' schedule: slab
variance 0.04, lambda = 1e-7, learning rate divided by 10 when annealing starts (epoch 100) and when
the spike variance reaches its final value (epoch 150). Each variant changes the slab variance,
lambda, or the epochs of the learning-rate drops; a later first drop gives the prior more effective
steps to pull weights into the spike. These runs show the size-accuracy trade-off of the prior; they
were not used to choose the settings of the main study.
"""

import copy

import common  # noqa: F401
from common import parallel_map, save_results
from q3_landsat import SETTINGS
from real_data import run

VARIANTS = [
    dict(var1=0.04, lam=1e-7, lr_drops=[100, 150]),
    dict(var1=0.04, lam=1e-4, lr_drops=[100, 150]),
    dict(var1=0.01, lam=1e-7, lr_drops=[100, 150]),
    dict(var1=0.04, lam=1e-7, lr_drops=[150, 200]),
    dict(var1=0.01, lam=1e-7, lr_drops=[150, 200]),
    dict(var1=0.003, lam=1e-7, lr_drops=[150, 200]),
]

if __name__ == "__main__":
    jobs = []
    for v in VARIANTS:
        s = copy.deepcopy(SETTINGS)
        s.update(v)
        jobs.append((s, "sparse", 0))
    results = parallel_map(run, jobs, workers=len(jobs))
    rows = []
    for v, r in zip(VARIANTS, results):
        rows.append(dict(v, train=r["train"], test=r["test"], kept=r["kept"], cpu_time=r["cpu_time"]))
        print(f"var1 {v['var1']:<6g} lambda {v['lam']:<6g} drops {v['lr_drops']}: train {r['train']:.4f} "
              f"test {r['test']:.4f} kept {100 * r['kept']:.2f}%")
    save_results("q3_prior_sensitivity", rows)
