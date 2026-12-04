"""
STAT546 HW8, Problem 4: a deep neural network for MNIST (60,000 training and 10,000 test images,
pixels scaled to [0, 1]). A dense LeNet-300-100 (784-300-100-10, ReLU) and a sparse one learned by
prior annealing (real_data.py), 3 random starts each. No data augmentation.
"""

import sys

import numpy as np

import common  # noqa: F401
import data
from real_data import replot, report, run_study

SETTINGS = dict(loader=data.load_mnist, dtype=np.float32, sizes=[784, 300, 100, 10], batch=128, lr=0.05,
                weight_decay=5e-4, epochs=80, anneal_start=40, prior_full=53, prior_end=60, fine_tune=10, lr_drops=[40, 60],
                lam=5e-9, var0_start=4e-5, var0_end=4e-6, var1=0.04, temp=0.01)

if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        replot(SETTINGS, "q4", "MNIST")
        sys.exit()
    out = run_study(SETTINGS, seeds=range(1, 4))
    report(out, SETTINGS, "q4", "MNIST")
