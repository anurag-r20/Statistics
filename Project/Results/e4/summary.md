# E4: noisy simulation of the hardware circuits

Device model: fake_fez; 4000 shots per circuit; 6 instances (2 binding, 4 slack).

## Transpilation check

Noiseless Aer on the transpiled circuits against the statevector model: P_opt z-scores (binomial) have max |z| = 1.82, mean -0.33, sd 0.81 over 60 circuits; total variation distance median 0.041 (finite shots). The XY circuits keep a feasible fraction of 1.000000 or more without noise.

## Transpiled size (two-qubit gates, median and range over instances; depth)

| arm | p | two-qubit gates | depth |
|---|---|---|---|
| logrank | 1 | 227 (177 to 279) | 517 |
| logrank | 2 | 349 (297 to 393) | 647 |
| penalty | 1 | 101 (33 to 149) | 188 |
| penalty | 2 | 366 (69 to 366) | 630 |
| sqrt | 1 | 227 (177 to 279) | 520 |
| sqrt | 2 | 349 (297 to 393) | 648 |
| std | 1 | 227 (177 to 279) | 520 |
| std | 2 | 349 (297 to 393) | 646 |
| std-cvar | 1 | 227 (177 to 279) | 517 |
| std-cvar | 2 | 349 (297 to 393) | 646 |

## Binding instances (2)

Medians over instances. Post: shots with |x| = k only. Uniform: post-selected P_opt over the uniform baseline on F_k; beats uniform: one-sided binomial p < 0.01.

| arm | p | model P_opt | noisy P_opt | noisy feasible fraction | noisy P_opt post | post / uniform | beats uniform | model approx. ratio | noisy approx. ratio post |
|---|---|---|---|---|---|---|---|---|---|
| logrank | 1 | 0.139 | 0.067 | 0.567 | 0.118 | 5.3 | 2/2 | 0.726 | 0.704 |
| logrank | 2 | 0.161 | 0.056 | 0.436 | 0.127 | 5.7 | 2/2 | 0.764 | 0.709 |
| penalty | 1 | 0.037 | 0.026 | 0.317 | 0.082 | 3.7 | 2/2 | 0.739 | 0.699 |
| penalty | 2 | 0.078 | 0.031 | 0.274 | 0.114 | 5.1 | 2/2 | 0.860 | 0.758 |
| sqrt | 1 | 0.150 | 0.071 | 0.568 | 0.124 | 5.6 | 2/2 | 0.745 | 0.718 |
| sqrt | 2 | 0.166 | 0.048 | 0.435 | 0.111 | 5.0 | 2/2 | 0.780 | 0.720 |
| std | 1 | 0.122 | 0.060 | 0.578 | 0.104 | 4.7 | 2/2 | 0.746 | 0.718 |
| std | 2 | 0.124 | 0.040 | 0.435 | 0.092 | 4.1 | 2/2 | 0.785 | 0.724 |
| std-cvar | 1 | 0.121 | 0.060 | 0.568 | 0.105 | 4.7 | 2/2 | 0.744 | 0.717 |
| std-cvar | 2 | 0.112 | 0.040 | 0.440 | 0.090 | 4.0 | 2/2 | 0.742 | 0.693 |

P_opt over the standard arm, paired over instances:

| arm | p | model | noisy | noisy post |
|---|---|---|---|---|
| logrank | 1 | 1.15 (2/2 above 1) | 1.11 (2/2 above 1) | 1.13 (2/2 above 1) |
| sqrt | 1 | 1.23 (2/2 above 1) | 1.18 (2/2 above 1) | 1.20 (2/2 above 1) |
| std-cvar | 1 | 0.99 (1/2 above 1) | 1.00 (1/2 above 1) | 1.01 (2/2 above 1) |
| penalty | 1 | 0.30 (0/2 above 1) | 0.43 (0/2 above 1) | 0.79 (0/2 above 1) |
| logrank | 2 | 1.35 (2/2 above 1) | 1.48 (2/2 above 1) | 1.48 (2/2 above 1) |
| sqrt | 2 | 1.38 (2/2 above 1) | 1.28 (1/2 above 1) | 1.28 (1/2 above 1) |
| std-cvar | 2 | 0.94 (1/2 above 1) | 1.05 (1/2 above 1) | 1.04 (1/2 above 1) |
| penalty | 2 | 0.65 (0/2 above 1) | 0.82 (1/2 above 1) | 1.30 (1/2 above 1) |

Noisy post-selected P_opt per instance (uniform baseline in the last column):

| instance | logrank p=1 | logrank p=2 | penalty p=1 | penalty p=2 | sqrt p=1 | sqrt p=2 | std p=1 | std p=2 | std-cvar p=1 | std-cvar p=2 | uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_010nodes_seed2_2cap | 0.127 | 0.130 | 0.088 | 0.132 | 0.132 | 0.107 | 0.111 | 0.060 | 0.114 | 0.095 | 0.0222 |
| syn_010nodes_seed4_2cap | 0.108 | 0.125 | 0.077 | 0.095 | 0.117 | 0.115 | 0.097 | 0.123 | 0.097 | 0.085 | 0.0222 |

## Slack instances (4)

Medians over instances. Post: shots with |x| = k only. Uniform: post-selected P_opt over the uniform baseline on F_k; beats uniform: one-sided binomial p < 0.01.

| arm | p | model P_opt | noisy P_opt | noisy feasible fraction | noisy P_opt post | post / uniform | beats uniform | model approx. ratio | noisy approx. ratio post |
|---|---|---|---|---|---|---|---|---|---|
| logrank | 1 | 0.062 | 0.025 | 0.513 | 0.053 | 3.7 | 4/4 | 0.671 | 0.633 |
| logrank | 2 | 0.078 | 0.025 | 0.411 | 0.056 | 4.1 | 4/4 | 0.716 | 0.651 |
| penalty | 1 | 0.068 | 0.065 | 0.305 | 0.214 | 14.7 | 4/4 | 0.811 | 0.798 |
| penalty | 2 | 0.125 | 0.087 | 0.320 | 0.248 | 20.4 | 4/4 | 0.868 | 0.802 |
| sqrt | 1 | 0.067 | 0.028 | 0.514 | 0.055 | 4.1 | 4/4 | 0.677 | 0.638 |
| sqrt | 2 | 0.087 | 0.028 | 0.400 | 0.065 | 5.0 | 4/4 | 0.712 | 0.649 |
| std | 1 | 0.059 | 0.026 | 0.508 | 0.054 | 3.8 | 4/4 | 0.679 | 0.639 |
| std | 2 | 0.076 | 0.025 | 0.405 | 0.062 | 4.4 | 4/4 | 0.709 | 0.648 |
| std-cvar | 1 | 0.061 | 0.022 | 0.507 | 0.046 | 3.2 | 4/4 | 0.661 | 0.625 |
| std-cvar | 2 | 0.084 | 0.026 | 0.405 | 0.060 | 4.5 | 4/4 | 0.606 | 0.557 |

P_opt over the standard arm, paired over instances:

| arm | p | model | noisy | noisy post |
|---|---|---|---|---|
| logrank | 1 | 1.03 (2/4 above 1) | 0.97 (0/4 above 1) | 0.96 (0/4 above 1) |
| sqrt | 1 | 1.17 (4/4 above 1) | 1.05 (4/4 above 1) | 1.05 (3/4 above 1) |
| std-cvar | 1 | 1.04 (3/4 above 1) | 0.93 (2/4 above 1) | 0.93 (2/4 above 1) |
| penalty | 1 | 1.15 (2/4 above 1) | 2.17 (3/4 above 1) | 3.73 (4/4 above 1) |
| logrank | 2 | 1.19 (3/4 above 1) | 1.07 (3/4 above 1) | 1.05 (2/4 above 1) |
| sqrt | 2 | 1.36 (4/4 above 1) | 1.20 (3/4 above 1) | 1.23 (3/4 above 1) |
| std-cvar | 2 | 1.08 (4/4 above 1) | 0.98 (1/4 above 1) | 0.97 (1/4 above 1) |
| penalty | 2 | 1.60 (2/4 above 1) | 2.77 (2/4 above 1) | 3.99 (4/4 above 1) |

Noisy post-selected P_opt per instance (uniform baseline in the last column):

| instance | logrank p=1 | logrank p=2 | penalty p=1 | penalty p=2 | sqrt p=1 | sqrt p=2 | std p=1 | std p=2 | std-cvar p=1 | std-cvar p=2 | uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_010nodes_seed0_2cap | 0.067 | 0.071 | 0.180 | 0.116 | 0.068 | 0.081 | 0.068 | 0.081 | 0.073 | 0.073 | 0.0222 |
| syn_010nodes_seed1_3cap | 0.039 | 0.042 | 0.058 | 0.100 | 0.042 | 0.050 | 0.041 | 0.042 | 0.045 | 0.048 | 0.0083 |
| syn_010nodes_seed3_3cap | 0.021 | 0.027 | 0.248 | 0.380 | 0.023 | 0.034 | 0.023 | 0.026 | 0.021 | 0.023 | 0.0083 |
| wdn_fourteen_pipe_12nodes_2cap | 0.066 | 0.117 | 0.324 | 0.437 | 0.078 | 0.128 | 0.067 | 0.087 | 0.047 | 0.085 | 0.0152 |

## How much of the model's P_opt survives the noise (noisy post-selected / model post-selected, median; for the XY arms the model is all in F_k, so its post-selected P_opt is its P_opt)

| arm | p | kept |
|---|---|---|
| logrank | 1 | 0.84 |
| logrank | 2 | 0.72 |
| penalty | 1 | 0.88 |
| penalty | 2 | 0.59 |
| sqrt | 1 | 0.83 |
| sqrt | 2 | 0.69 |
| std | 1 | 0.91 |
| std | 2 | 0.79 |
| std-cvar | 1 | 0.85 |
| std-cvar | 2 | 0.73 |

