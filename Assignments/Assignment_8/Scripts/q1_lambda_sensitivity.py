"""
STAT546 HW8, Problem 1, sensitivity of prior annealing (Algorithm II) to the prior slab probability
lambda. The main study (q1_regression.py) uses lambda = 1e-9; this script reruns Algorithm II on
the same 10 datasets with lambda = 1e-12 and 1e-15, everything else unchanged. A smaller lambda
raises the cost of each kept connection, log[(1 - lambda) sigma1 / (lambda sigma0)], by
log(1000) = 6.9 nats per factor of 1000.
"""

import common  # noqa: F401
from common import save_results
from sparse_study import Q1_SETTINGS, run_lambda_sensitivity, selection_rates

LAMS = [1e-12, 1e-15]

if __name__ == "__main__":
    out = run_lambda_sensitivity(Q1_SETTINGS, LAMS)
    summary = {}
    for lam, runs in out.items():
        row = selection_rates(runs, Q1_SETTINGS["relevant"])
        row.update(n_nonzero=sum(r["n_nonzero"] for r in runs) / len(runs),
                   train=sum(r["train"] for r in runs) / len(runs), test=sum(r["test"] for r in runs) / len(runs))
        summary[str(lam)] = row
        print(f"lambda={lam:g}: |S| {row['size_mean']:.1f} ({row['size_sd']:.2f}) FSR {row['fsr']:.3f} "
              f"NSR {row['nsr']:.3f} exact {row['exact']} kept {row['n_nonzero']:.0f} "
              f"train {row['train']:.3f} test {row['test']:.3f}")
    save_results("q1_lambda", dict(summary=summary, runs={str(k): v for k, v in out.items()}))
