"""Multicanonical QAOA for water-network sensor placement (STAT 546 course project).

Modules:
    instances   load the quadratic knapsack instances and evaluate the cost C(x)
    feasible    the feasible set F_k = {x : |x| = k}, its costs and the XY mixer on it
    spectrum    annealing gaps of H(s) = (1 - s) H_M + s diag(f)
    transforms  the multicanonical transform f_alpha and the DOS-free controls
    samc        SAMC estimate of the density of states on F_k (Numba)
    penalty     the penalty baseline on {0,1}^n: costs, the transverse-field mixer and the thresholds
    exact       Gurobi solves behind the penalty thresholds (optional dependency)

The proposal is Project/Proposal/STAT546_Project_Proposal.tex; section numbers in docstrings refer to it.
"""
