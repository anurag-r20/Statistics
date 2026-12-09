# E4: noisy simulation of the hardware circuits

Device model: fake_fez; 4000 shots per circuit; 10 instances (6 binding, 4 slack).

## Transpilation check

Noiseless Aer on the transpiled circuits against the statevector model: P_opt z-scores (binomial) have max |z| = 2.29, mean -0.07, sd 0.87 over 100 circuits; total variation distance median 0.044 (finite shots). The XY circuits lose no probability out of F_k without noise (feasible fraction at least 1.000000000).

## Transpiled size (two-qubit gates, median and range over instances; depth)

| arm | p | two-qubit gates | depth |
|---|---|---|---|
| logrank | 1 | 272 (177 to 366) | 553 |
| logrank | 2 | 388 (297 to 520) | 679 |
| penalty | 1 | 149 (33 to 279) | 277 |
| penalty | 2 | 366 (69 to 535) | 636 |
| sqrt | 1 | 272 (177 to 366) | 556 |
| sqrt | 2 | 388 (297 to 520) | 680 |
| std | 1 | 272 (177 to 366) | 556 |
| std | 2 | 388 (297 to 520) | 680 |
| std-cvar | 1 | 272 (177 to 366) | 554 |
| std-cvar | 2 | 388 (297 to 520) | 680 |

## Binding instances (6)

Medians over instances. Post: shots with |x| = k only. Uniform: post-selected P_opt over the uniform baseline on F_k; beats uniform: one-sided binomial p < 0.01.

| arm | p | model P_opt | noisy P_opt | noisy feasible fraction | noisy P_opt post | post / uniform | beats uniform | model approx. ratio | noisy approx. ratio post |
|---|---|---|---|---|---|---|---|---|---|
| logrank | 1 | 0.064 | 0.023 | 0.456 | 0.050 | 3.3 | 4/6 | 0.706 | 0.680 |
| logrank | 2 | 0.106 | 0.024 | 0.339 | 0.072 | 4.4 | 4/6 | 0.743 | 0.678 |
| penalty | 1 | 0.028 | 0.013 | 0.209 | 0.063 | 5.2 | 6/6 | 0.768 | 0.721 |
| penalty | 2 | 0.049 | 0.021 | 0.230 | 0.086 | 5.7 | 6/6 | 0.832 | 0.730 |
| sqrt | 1 | 0.065 | 0.023 | 0.452 | 0.050 | 3.3 | 5/6 | 0.716 | 0.682 |
| sqrt | 2 | 0.107 | 0.021 | 0.335 | 0.064 | 3.9 | 4/6 | 0.754 | 0.686 |
| std | 1 | 0.057 | 0.020 | 0.454 | 0.043 | 2.8 | 4/6 | 0.718 | 0.686 |
| std | 2 | 0.076 | 0.019 | 0.342 | 0.049 | 2.6 | 4/6 | 0.750 | 0.680 |
| std-cvar | 1 | 0.059 | 0.023 | 0.453 | 0.051 | 3.3 | 4/6 | 0.704 | 0.678 |
| std-cvar | 2 | 0.100 | 0.021 | 0.330 | 0.064 | 3.4 | 5/6 | 0.706 | 0.657 |

P_opt over the standard arm, paired over instances:

| arm | p | model | noisy | noisy post |
|---|---|---|---|---|
| logrank | 1 | 1.12 (5/6 above 1) | 1.20 (6/6 above 1) | 1.21 (6/6 above 1) |
| sqrt | 1 | 1.17 (5/6 above 1) | 1.21 (6/6 above 1) | 1.22 (6/6 above 1) |
| std-cvar | 1 | 1.05 (4/6 above 1) | 1.14 (5/6 above 1) | 1.15 (6/6 above 1) |
| penalty | 1 | 0.62 (2/6 above 1) | 0.88 (3/6 above 1) | 1.97 (4/6 above 1) |
| logrank | 2 | 1.34 (5/6 above 1) | 1.13 (4/6 above 1) | 1.13 (4/6 above 1) |
| sqrt | 2 | 1.35 (5/6 above 1) | 0.99 (3/6 above 1) | 1.00 (4/6 above 1) |
| std-cvar | 2 | 0.81 (3/6 above 1) | 1.26 (5/6 above 1) | 1.28 (5/6 above 1) |
| penalty | 2 | 1.31 (3/6 above 1) | 1.63 (4/6 above 1) | 2.67 (4/6 above 1) |

Noisy post-selected P_opt per instance (uniform baseline in the last column):

| instance | logrank p=1 | logrank p=2 | penalty p=1 | penalty p=2 | sqrt p=1 | sqrt p=2 | std p=1 | std p=2 | std-cvar p=1 | std-cvar p=2 | uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_010nodes_seed2_2cap | 0.127 | 0.130 | 0.143 | 0.132 | 0.132 | 0.107 | 0.111 | 0.060 | 0.114 | 0.095 | 0.0222 |
| syn_010nodes_seed4_2cap | 0.108 | 0.125 | 0.090 | 0.117 | 0.117 | 0.115 | 0.097 | 0.123 | 0.097 | 0.085 | 0.0222 |
| syn_012nodes_seed11_2cap | 0.059 | 0.097 | 0.036 | 0.054 | 0.058 | 0.081 | 0.050 | 0.074 | 0.062 | 0.082 | 0.0152 |
| syn_012nodes_seed5_2cap | 0.041 | 0.047 | 0.105 | 0.214 | 0.042 | 0.046 | 0.036 | 0.037 | 0.039 | 0.047 | 0.0152 |
| syn_012nodes_seed6_3cap | 0.009 | 0.003 | 0.018 | 0.025 | 0.010 | 0.005 | 0.007 | 0.004 | 0.007 | 0.011 | 0.0045 |
| syn_012nodes_seed8_3cap | 0.005 | 0.004 | 0.032 | 0.038 | 0.004 | 0.002 | 0.004 | 0.005 | 0.006 | 0.006 | 0.0045 |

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
| logrank | 1 | 0.82 |
| logrank | 2 | 0.71 |
| penalty | 1 | 0.87 |
| penalty | 2 | 0.61 |
| sqrt | 1 | 0.80 |
| sqrt | 2 | 0.66 |
| std | 1 | 0.86 |
| std | 2 | 0.79 |
| std-cvar | 1 | 0.86 |
| std-cvar | 2 | 0.75 |

## Hardware

Backend ibm_fez, block(s) 1: 100 circuits of 4000 shots in 10 jobs, 132 QPU seconds charged to the jobs (13 to 14 a job). M3: readout-mitigated quasi-probabilities, projected to the nearest probability distribution.

### Binding instances (6)

Medians over instances. Post: shots with |x| = k only. Beats uniform: one-sided binomial p < 0.01 on the raw post-selected shots. Device / sim: hardware over the noisy simulation of the same circuit (fake_fez).

| arm | p | feasible fraction | sim feasible fraction | P_opt post | P_opt post (M3) | sim P_opt post | device / sim | post / uniform | beats uniform | approx. ratio post |
|---|---|---|---|---|---|---|---|---|---|---|
| logrank | 1 | 0.22 | 0.46 | 0.031 | 0.032 | 0.050 | 0.69 | 2.0 | 4/6 | 0.613 |
| logrank | 2 | 0.22 | 0.34 | 0.044 | 0.044 | 0.072 | 0.60 | 2.3 | 4/6 | 0.594 |
| penalty | 1 | 0.23 | 0.21 | 0.060 | 0.062 | 0.063 | 0.84 | 3.3 | 5/6 | 0.672 |
| penalty | 2 | 0.24 | 0.23 | 0.038 | 0.039 | 0.086 | 0.35 | 2.1 | 3/6 | 0.686 |
| sqrt | 1 | 0.20 | 0.45 | 0.028 | 0.029 | 0.050 | 0.58 | 1.9 | 3/6 | 0.628 |
| sqrt | 2 | 0.21 | 0.34 | 0.052 | 0.054 | 0.064 | 0.76 | 2.8 | 4/6 | 0.600 |
| std | 1 | 0.21 | 0.45 | 0.029 | 0.030 | 0.043 | 0.72 | 1.9 | 4/6 | 0.623 |
| std | 2 | 0.21 | 0.34 | 0.039 | 0.039 | 0.049 | 0.80 | 2.0 | 4/6 | 0.611 |
| std-cvar | 1 | 0.20 | 0.45 | 0.024 | 0.025 | 0.051 | 0.48 | 1.6 | 3/6 | 0.615 |
| std-cvar | 2 | 0.21 | 0.33 | 0.035 | 0.035 | 0.064 | 0.46 | 1.9 | 3/6 | 0.592 |

Post-selected P_opt over the standard arm on the device, paired over instances and blocks (geometric mean of ratios of (hits + 1/2) / (post-selected shots + 1); 95% shot-bootstrap interval of the geometric mean, 4000 draws):

| arm | p | ratio | 95% interval |
|---|---|---|---|
| logrank | 1 | 1.24 (5/6 above 1) | 0.80 to 1.90 |
| sqrt | 1 | 1.02 (4/6 above 1) | 0.64 to 1.64 |
| std-cvar | 1 | 0.72 (2/6 above 1) | 0.50 to 1.27 |
| penalty | 1 | 1.45 (5/6 above 1) | 1.07 to 2.42 |
| logrank | 2 | 0.85 (4/6 above 1) | 0.57 to 1.28 |
| sqrt | 2 | 0.76 (3/6 above 1) | 0.58 to 1.22 |
| std-cvar | 2 | 0.64 (2/6 above 1) | 0.42 to 0.99 |
| penalty | 2 | 0.97 (3/6 above 1) | 0.67 to 1.40 |

P_opt over all shots (what a time to solution counts) over the standard arm on the device, the same way:

| arm | p | ratio | 95% interval |
|---|---|---|---|
| logrank | 1 | 1.26 (4/6 above 1) | 0.79 to 1.92 |
| sqrt | 1 | 1.03 (2/6 above 1) | 0.64 to 1.65 |
| std-cvar | 1 | 0.70 (0/6 above 1) | 0.48 to 1.24 |
| penalty | 1 | 1.37 (3/6 above 1) | 1.01 to 2.27 |
| logrank | 2 | 0.85 (3/6 above 1) | 0.57 to 1.30 |
| sqrt | 2 | 0.74 (3/6 above 1) | 0.56 to 1.19 |
| std-cvar | 2 | 0.63 (1/6 above 1) | 0.42 to 0.98 |
| penalty | 2 | 0.97 (3/6 above 1) | 0.67 to 1.39 |

Device post-selected P_opt per instance (uniform baseline in the last column):

| instance | logrank p=1 | logrank p=2 | penalty p=1 | penalty p=2 | sqrt p=1 | sqrt p=2 | std p=1 | std p=2 | std-cvar p=1 | std-cvar p=2 | uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_010nodes_seed2_2cap | 0.097 | 0.061 | 0.102 | 0.076 | 0.104 | 0.079 | 0.085 | 0.049 | 0.077 | 0.054 | 0.0222 |
| syn_010nodes_seed4_2cap | 0.076 | 0.079 | 0.081 | 0.058 | 0.079 | 0.064 | 0.076 | 0.074 | 0.078 | 0.030 | 0.0222 |
| syn_012nodes_seed11_2cap | 0.034 | 0.059 | 0.040 | 0.022 | 0.034 | 0.063 | 0.031 | 0.058 | 0.027 | 0.053 | 0.0152 |
| syn_012nodes_seed5_2cap | 0.028 | 0.028 | 0.117 | 0.053 | 0.022 | 0.041 | 0.028 | 0.028 | 0.021 | 0.040 | 0.0152 |
| syn_012nodes_seed6_3cap | 0.002 | 0.004 | 0.014 | 0.007 | 0.001 | 0.004 | 0.001 | 0.004 | 0.001 | 0.001 | 0.0045 |
| syn_012nodes_seed8_3cap | 0.005 | 0.001 | 0.000 | 0.003 | 0.002 | 0.000 | 0.002 | 0.007 | 0.000 | 0.001 | 0.0045 |

### Slack instances (4)

Medians over instances. Post: shots with |x| = k only. Beats uniform: one-sided binomial p < 0.01 on the raw post-selected shots. Device / sim: hardware over the noisy simulation of the same circuit (fake_fez).

| arm | p | feasible fraction | sim feasible fraction | P_opt post | P_opt post (M3) | sim P_opt post | device / sim | post / uniform | beats uniform | approx. ratio post |
|---|---|---|---|---|---|---|---|---|---|---|
| logrank | 1 | 0.29 | 0.51 | 0.038 | 0.038 | 0.053 | 0.75 | 3.2 | 3/4 | 0.549 |
| logrank | 2 | 0.26 | 0.41 | 0.041 | 0.043 | 0.056 | 0.54 | 3.3 | 3/4 | 0.573 |
| penalty | 1 | 0.29 | 0.31 | 0.188 | 0.193 | 0.214 | 0.84 | 12.4 | 4/4 | 0.782 |
| penalty | 2 | 0.31 | 0.32 | 0.202 | 0.215 | 0.248 | 0.78 | 15.9 | 4/4 | 0.758 |
| sqrt | 1 | 0.29 | 0.51 | 0.046 | 0.047 | 0.055 | 0.76 | 3.6 | 3/4 | 0.550 |
| sqrt | 2 | 0.25 | 0.40 | 0.037 | 0.038 | 0.065 | 0.45 | 3.2 | 3/4 | 0.566 |
| std | 1 | 0.30 | 0.51 | 0.031 | 0.031 | 0.054 | 0.67 | 2.7 | 4/4 | 0.551 |
| std | 2 | 0.24 | 0.40 | 0.034 | 0.035 | 0.062 | 0.53 | 2.7 | 3/4 | 0.569 |
| std-cvar | 1 | 0.29 | 0.51 | 0.036 | 0.037 | 0.046 | 0.76 | 3.0 | 3/4 | 0.549 |
| std-cvar | 2 | 0.25 | 0.40 | 0.030 | 0.031 | 0.060 | 0.53 | 2.6 | 3/4 | 0.538 |

Post-selected P_opt over the standard arm on the device, paired over instances and blocks (geometric mean of ratios of (hits + 1/2) / (post-selected shots + 1); 95% shot-bootstrap interval of the geometric mean, 4000 draws):

| arm | p | ratio | 95% interval |
|---|---|---|---|
| logrank | 1 | 1.09 (3/4 above 1) | 0.85 to 1.41 |
| sqrt | 1 | 1.19 (3/4 above 1) | 0.93 to 1.52 |
| std-cvar | 1 | 0.96 (2/4 above 1) | 0.73 to 1.26 |
| penalty | 1 | 4.10 (4/4 above 1) | 3.37 to 5.09 |
| logrank | 2 | 1.15 (3/4 above 1) | 0.88 to 1.49 |
| sqrt | 2 | 1.00 (3/4 above 1) | 0.75 to 1.33 |
| std-cvar | 2 | 0.96 (1/4 above 1) | 0.73 to 1.25 |
| penalty | 2 | 5.33 (4/4 above 1) | 4.36 to 6.66 |

P_opt over all shots (what a time to solution counts) over the standard arm on the device, the same way:

| arm | p | ratio | 95% interval |
|---|---|---|---|
| logrank | 1 | 1.10 (3/4 above 1) | 0.86 to 1.43 |
| sqrt | 1 | 1.18 (3/4 above 1) | 0.92 to 1.53 |
| std-cvar | 1 | 0.97 (1/4 above 1) | 0.73 to 1.25 |
| penalty | 1 | 4.06 (4/4 above 1) | 3.32 to 5.02 |
| logrank | 2 | 1.20 (4/4 above 1) | 0.92 to 1.58 |
| sqrt | 2 | 1.03 (3/4 above 1) | 0.76 to 1.36 |
| std-cvar | 2 | 1.00 (1/4 above 1) | 0.76 to 1.33 |
| penalty | 2 | 5.92 (4/4 above 1) | 4.83 to 7.36 |

Device post-selected P_opt per instance (uniform baseline in the last column):

| instance | logrank p=1 | logrank p=2 | penalty p=1 | penalty p=2 | sqrt p=1 | sqrt p=2 | std p=1 | std p=2 | std-cvar p=1 | std-cvar p=2 | uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_010nodes_seed0_2cap | 0.075 | 0.083 | 0.164 | 0.086 | 0.075 | 0.074 | 0.072 | 0.062 | 0.071 | 0.061 | 0.0222 |
| syn_010nodes_seed1_3cap | 0.026 | 0.024 | 0.037 | 0.078 | 0.032 | 0.026 | 0.023 | 0.022 | 0.023 | 0.021 | 0.0083 |
| syn_010nodes_seed3_3cap | 0.016 | 0.012 | 0.212 | 0.317 | 0.016 | 0.009 | 0.017 | 0.013 | 0.012 | 0.014 | 0.0083 |
| wdn_fourteen_pipe_12nodes_2cap | 0.050 | 0.058 | 0.263 | 0.340 | 0.060 | 0.048 | 0.039 | 0.046 | 0.050 | 0.039 | 0.0152 |

