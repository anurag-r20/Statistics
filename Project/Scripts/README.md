# Project code: multicanonical QAOA

The package `mcqaoa` implements the method of `Project/Proposal/STAT546_Project_Proposal.tex`. The exploratory
scripts behind the proposal's pilot are kept unchanged in `pilot/`.

| Module | What it does | Proposal |
|---|---|---|
| `mcqaoa/instances.py` | Loads an instance and evaluates C(x); recovers c_i and W_i from the stored expanded form | 2.1 |
| `mcqaoa/feasible.py` | The basis of F_k in colex order, costs on F_k, and the XY mixer (sparse or matrix-free) | 2.2 |
| `mcqaoa/spectrum.py` | Annealing gaps of H(s) = (1 - s) H_M + s diag(f) and the minimum-gap search | 2.2, 2.6 |
| `mcqaoa/transforms.py` | f_alpha, the log-rank, the DOS-free controls, and log G interpolated from SAMC bins | 2.3, 2.8 |
| `mcqaoa/samc.py` | SAMC with swap moves on F_k in Numba, with the course module's update rule | 2.4 |
| `mcqaoa/penalty.py` | The penalty arm on {0,1}^n: costs by Gray code, the transverse field, rho*, rho_det, kappa | 2.9 |
| `mcqaoa/exact.py` | Gurobi solves for C*_m and the maxima behind kappa (optional dependency) | 2.9 |
| `run_thresholds.py` | rho*, rho_det and kappa for all 190 instances, written to `Results/thresholds/` | 2.9, E2 |

## Running

From the repository root, with the repository's `.venv` (Python 3.12, `requirements.txt`):

```bash
.venv/bin/python -m pytest tests/ -m "not integration"   # unit tests, about one minute
.venv/bin/python -m pytest tests/                        # adds the pilot regression and a long SAMC check
.venv/bin/python Project/Scripts/run_thresholds.py       # thresholds for every instance, about 12 minutes
```

The project tests are `tests/test_mcqaoa_*.py` and `tests/integration/`. Each takes its expected values from a
hand calculation, a brute-force oracle in `tests/oracles/`, or a provable relation; the integration test
re-derives the pilot table in `Results/pilot/wdn_gap_pilot_run2.txt`. Numba compiles on first use and caches the
result, so the first run is slower.
