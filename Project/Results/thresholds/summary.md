# Penalty thresholds: summary

190 instances; every Gurobi solve optimal: True (largest MIP gap 9.5e-08); rho* <= rho_det on every instance: True.

Enumeration check on 32 instances with n <= 22: largest difference 1.2e-11 in rho* and 6.8e-12 in kappa.

| Kind | Regime | Instances | median rho* | median rho_det / rho* | median kappa | min kappa |
|---|---|---|---|---|---|---|
| real | binding | 45 | 0.0708 | 16.6 | 0.00701 | 0.000156 |
| real | slack | 18 | - | - | 0.876 | 0.0153 |
| real | tied | 27 | - | - | 0.899 | 0.321 |
| synthetic | binding | 50 | 0.135 | 7.4 | 0.0236 | 0.00902 |
| synthetic | slack | 49 | - | - | 0.913 | 0.448 |
| synthetic | tied | 1 | - | - | 0.989 | 0.989 |

Binding instances where m* = k + 1 (one sensor too many is the cheapest violation): 95 of 95.
Binding instances in the penalty arm's SV range (n <= 24): 17, kappa(rho*) median 0.072 (range 0.036 to 0.177).
