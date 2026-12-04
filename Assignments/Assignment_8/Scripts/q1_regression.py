"""
STAT546 HW8, Problem 1: a sparse DNN for variable selection in the nonlinear regression
y = 5 x2 / (1 + x1^2) + 5 sin(x3 x4) + 2 x5 + e, with 10 candidate inputs, n = 1000, 10 datasets.
The methods and settings are in sparse_study.py; each dataset also has 1000 test observations.
"""

import common  # noqa: F401  (puts the project root on sys.path)
import sys

from sparse_study import Q1_SETTINGS, replot, report, run_study

if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        replot(Q1_SETTINGS, "q1", "MSE")
        sys.exit()
    out = run_study(Q1_SETTINGS)
    report(out, Q1_SETTINGS, "q1", "MSE")
