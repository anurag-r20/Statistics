"""
STAT546 HW8, Problem 2: a sparse DNN for variable selection in the nonlinear classification model
y = 1{exp(x1) + x2^2 + 5 sin(x3 x4) - 3 > 0}, with 10 candidate inputs, n = 1000 (500 of each
class), 10 datasets. The methods and settings are in sparse_study.py; each dataset also has 1000
balanced test observations.
"""

import common  # noqa: F401  (puts the project root on sys.path)
import sys

from sparse_study import Q2_SETTINGS, replot, report, run_study

if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        replot(Q2_SETTINGS, "q2", "error rate")
        sys.exit()
    out = run_study(Q2_SETTINGS)
    report(out, Q2_SETTINGS, "q2", "error rate")
