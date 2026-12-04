"""
STAT546 HW8, Problem 3: a deep neural network for the Statlog Landsat Satellite data (UCI 146),
4,435 training and 2,000 test pixels, 36 standardised features, 6 classes. A dense 36-300-100-6
ReLU network and a sparse one learned by prior annealing (real_data.py), 5 random starts each.
"""

import sys

import numpy as np

import common  # noqa: F401
import data
from real_data import replot, report, run_study

SETTINGS = dict(loader=data.load_landsat, dtype=np.float64, sizes=[36, 300, 100, 6], batch=32, lr=0.01,
                weight_decay=5e-4, epochs=200, anneal_start=100, prior_full=133, prior_end=150, fine_tune=20, lr_drops=[100, 150],
                lam=1e-7, var0_start=1e-4, var0_end=1e-5, var1=0.04, temp=0.01)

if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        replot(SETTINGS, "q3", "Landsat")
        sys.exit()
    out = run_study(SETTINGS, seeds=range(1, 6))
    report(out, SETTINGS, "q3", "Landsat")
