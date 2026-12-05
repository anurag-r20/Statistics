# Pilot scripts (December 3–4, 2026)

These are the exploratory scripts behind the pilot evidence in
`Project/Proposal/STAT546_Project_Proposal.tex` (the two pilot tables and the synthetic sweep). They are kept
exactly as they were run, so they include a hard-coded path to the local QOpt-Constraint-Handling checkout and
are not part of the tested project code. The project code that replaces them goes in `Project/Scripts`.

| Script | What it does | Produced |
|---|---|---|
| `dos_transform_gap.py` | Exact minimum annealing gap for two models that reduce to a small symmetric subspace: the p-spin ferromagnet with a transverse field (dimension N+1) and the planted k-subset with the complete-graph XY mixer (dimension k+1). It compares the standard cost with the log-rank transform. | Console output |
| `dos_alpha.py` | The power family f_alpha (alpha = 1, 0.5, 0.3) on the same two models. | Top pilot table (console output) |
| `dos_csgld.py` | A contour-SGLD-style flattened cost, E + zeta * lambda * log g(E), compared with f_alpha. | Console output, not used in the proposal |
| `wdn_gap_pilot.py` | Exact minimum gap on water-network QKP instances, restricted to the C(n,k) feasible placements, with the complete-graph and pipe-graph XY mixers. It compares the standard cost, f_alpha and DOS-free concave controls. | `Results/pilot/wdn_gap_pilot_run2.txt` (bottom pilot table) and `Results/pilot/sweep/` |
| `wdn_quad_surrogate.py` | Weighted least-squares quadratic surrogate of the transform over all pairs on the feasible set (R², rank of the optimum, gap of the surrogate). | Console output (the R² of 0.96 to 0.99 quoted in the proposal) |

## Scales

The mean-field scripts (`dos_*.py`) rescale every transform to the range of the original cost, which is
[-1, 1] per spin for the p-spin model, and use the driver -sum X_i. The water-network scripts use a cost in
[0, 1] and a mixer normalized to ground energy -1. Section 2.3 of the proposal gives s* for both scales.

## Instances

- **Real networks:** QOpt-Constraint-Handling, branch `quadratic-knapsack-instances`, commit `41f8c14`,
  `benchmarks/qkp/instances/` (pull request #19).
- **Synthetic networks:** branch `qkp-instance-generators`, commit `68b95c3` (pull request #20). Both
  branches were unchanged between November 30 and the pilot.

`wdn_gap_pilot.py` takes instance names (looked up in the real-network folder) or paths to `.json` files.

## Reproducing

```bash
python dos_alpha.py                     # top pilot table
python wdn_gap_pilot.py wdn_anytown_22nodes_3cap wdn_nineteen_pipe_14nodes_7cap ...   # bottom table
python wdn_gap_pilot.py $(cat ../../Results/pilot/sweep/instances.txt)               # synthetic sweep
python wdn_quad_surrogate.py <instance> ...                                          # surrogate fit
```

The sweep's `instances.txt` lists the synthetic `.json` paths as they were in the pilot workspace, under
`qopt_pr20/benchmarks/qkp/instances/`. Point them at a checkout of commit `68b95c3` to rerun.

`wdn_gap_pilot_run2.txt` was produced with an earlier transform list that also included the power-1/4
control. The current script, which ran the sweep, lists the standard cost, alpha = 1, alpha = 0.5 and the
power-1/2 control.
