# Instances

Water-network sensor-placement instances posed as quadratic knapsack problems, the benchmark of the project
(proposal Section 2.1).

- `instances/real/`: 90 instances on 45 real networks (12 to 964 junctions, two budgets each), from pull
  request #19 of QOpt-Constraint-Handling.
- `instances/synthetic/`: 100 instances on synthetic networks (10 to 100 junctions, 5 seeds, 2 budgets), from
  pull request #20.

The files were exported unchanged from QOpt-Constraint-Handling commit `68b95c3` (branch
`qkp-instance-generators`), with `git archive`. The real-network files are identical to those at commit `41f8c14`
(branch `quadratic-knapsack-instances`), which the pilot read. The instances and their generators are my own
prior code. The 60 random quadratic knapsack instances of that commit are for the Layer 3 extension and are not
copied.

Each file stores the cost in expanded form, `constant + sum_i values[i] x_i + sum_(i,j) v_ij x_i x_j`, with unit
weights, a capacity `k`, and the Gurobi optimum of the `|x| <= k` problem. `Project/Scripts/mcqaoa/instances.py`
documents how this maps to the proposal's `sum_i c_i x_i + sum w_ij (1 - x_i)(1 - x_j)`.

Two properties found when the project started (December 5, 2026), which the code relies on or reports:

- Every pipe weight is nonnegative, but 12 real instances (6 networks: CA1, EPANET Net 2, Nineteen Pipe, Modified
  Nineteen Pipe, PA1 and WA1) have some negative `c_i`, from negative junction demands. The worst-case penalty
  bound uses `max_i max(c_i, W_i - c_i)`, which holds for any sign of `c_i`.
- The stored optimum uses exactly `k` sensors on all but 3 real instances (KY3 with k = 83, KY14 with k = 125,
  KY18 with k = 398).
