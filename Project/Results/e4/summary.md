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

## The same circuits on other noise models

Post-selected P_opt over the standard arm, paired over instances (geometric mean, instances above 1), and the median feasible fraction of the XY arms:

| device | regime | p | logrank | sqrt | std-cvar | penalty | XY feasible |
|---|---|---|---|---|---|---|---|
| fake_fez | binding | 1 | 1.21 (6/6 above 1) | 1.22 (6/6 above 1) | 1.15 (6/6 above 1) | 1.97 (4/6 above 1) | 0.45 to 0.46 |
| fake_fez | binding | 2 | 1.13 (4/6 above 1) | 1.00 (4/6 above 1) | 1.28 (5/6 above 1) | 2.67 (4/6 above 1) | 0.33 to 0.34 |
| fake_fez | slack | 1 | 0.96 (0/4 above 1) | 1.05 (3/4 above 1) | 0.93 (2/4 above 1) | 3.73 (4/4 above 1) | 0.51 to 0.51 |
| fake_fez | slack | 2 | 1.05 (2/4 above 1) | 1.23 (3/4 above 1) | 0.97 (1/4 above 1) | 3.99 (4/4 above 1) | 0.40 to 0.41 |
| fake_marrakesh | binding | 1 | 1.13 (6/6 above 1) | 1.14 (6/6 above 1) | 1.02 (4/6 above 1) | 1.88 (4/6 above 1) | 0.52 to 0.53 |
| fake_marrakesh | binding | 2 | 1.13 (5/6 above 1) | 0.95 (4/6 above 1) | 0.85 (2/6 above 1) | 1.99 (5/6 above 1) | 0.42 to 0.43 |
| fake_marrakesh | slack | 1 | 1.09 (2/4 above 1) | 1.25 (4/4 above 1) | 0.99 (1/4 above 1) | 3.67 (4/4 above 1) | 0.56 to 0.56 |
| fake_marrakesh | slack | 2 | 1.04 (3/4 above 1) | 1.20 (3/4 above 1) | 0.98 (2/4 above 1) | 4.07 (4/4 above 1) | 0.44 to 0.46 |

## Hardware

M3: readout-mitigated quasi-probabilities, projected to the nearest probability distribution. Every block runs the same 100 circuits (rebuilt from noisy_sim.jsonl), transpiled for its device.

| block | backend | submitted | circuits | jobs | QPU seconds |
|---|---|---|---|---|---|
| 1 | ibm_fez | 2026-12-08T15:54 | 100 | 10 | 132 (13 to 14 a job) |
| 2 | ibm_fez | 2026-12-09T05:54 | 100 | 10 | 132 (13 to 14 a job) |
| 3 | ibm_marrakesh | 2026-12-09T05:59 | 100 | 10 | 139 (13 to 14 a job) |

Device against the noisy simulation on its own device's noise model. Feasible fraction: medians over instances, range over the four XY arms and two depths. Device / sim: median over circuits of the post-selected P_opt ratio. M3: median relative change of post-selected P_opt.

| block | regime | XY feasible | XY feasible (sim) | penalty feasible | penalty feasible (sim) | XY device / sim | penalty device / sim | M3 change |
|---|---|---|---|---|---|---|---|---|
| 1 | binding | 0.20 to 0.22 | 0.33 to 0.46 | 0.23 | 0.22 | 0.64 | 0.54 | 0.025 |
| 1 | slack | 0.24 to 0.30 | 0.40 to 0.51 | 0.30 | 0.31 | 0.64 | 0.80 | 0.020 |
| 2 | binding | 0.23 to 0.26 | 0.33 to 0.46 | 0.23 | 0.22 | 0.68 | 0.39 | 0.035 |
| 2 | slack | 0.25 to 0.29 | 0.40 to 0.51 | 0.30 | 0.31 | 0.56 | 0.79 | 0.031 |
| 3 | binding | 0.28 to 0.38 | 0.42 to 0.53 | 0.22 | 0.24 | 0.70 | 0.31 | 0.059 |
| 3 | slack | 0.30 to 0.38 | 0.44 to 0.56 | 0.29 | 0.31 | 0.74 | 0.85 | 0.030 |

Instances whose post-selected samples beat uniform sampling of F_k (one-sided binomial p < 0.01 on the raw post-selected shots), by block:

| regime | arm | p | block 1 | block 2 | block 3 |
|---|---|---|---|---|---|
| binding | logrank | 1 | 4/6 | 3/6 | 4/6 |
| binding | logrank | 2 | 4/6 | 4/6 | 4/6 |
| binding | penalty | 1 | 5/6 | 3/6 | 3/6 |
| binding | penalty | 2 | 3/6 | 3/6 | 4/6 |
| binding | sqrt | 1 | 3/6 | 4/6 | 4/6 |
| binding | sqrt | 2 | 4/6 | 4/6 | 4/6 |
| binding | std | 1 | 4/6 | 4/6 | 4/6 |
| binding | std | 2 | 4/6 | 4/6 | 4/6 |
| binding | std-cvar | 1 | 3/6 | 4/6 | 4/6 |
| binding | std-cvar | 2 | 3/6 | 4/6 | 4/6 |
| slack | logrank | 1 | 3/4 | 1/4 | 4/4 |
| slack | logrank | 2 | 3/4 | 3/4 | 4/4 |
| slack | penalty | 1 | 4/4 | 4/4 | 4/4 |
| slack | penalty | 2 | 4/4 | 3/4 | 4/4 |
| slack | sqrt | 1 | 3/4 | 3/4 | 4/4 |
| slack | sqrt | 2 | 3/4 | 3/4 | 4/4 |
| slack | std | 1 | 4/4 | 2/4 | 3/4 |
| slack | std | 2 | 3/4 | 3/4 | 3/4 |
| slack | std-cvar | 1 | 3/4 | 4/4 | 3/4 |
| slack | std-cvar | 2 | 3/4 | 4/4 | 4/4 |

Block against block, the same 100 circuits (post-selected P_opt with half-count smoothing):

- block 2 (ibm_fez 2026-12-09) / block 1 (ibm_fez 2026-12-08): geometric mean 0.97, rank correlation 0.86; feasible fraction ratio median 1.09 (XY), 1.03 (penalty), rank correlation 0.64
- block 3 (ibm_marrakesh 2026-12-09) / block 2 (ibm_fez 2026-12-09): geometric mean 1.22, rank correlation 0.89; feasible fraction ratio median 1.18 (XY), 0.95 (penalty), rank correlation 0.49

### Post-selected P_opt over the standard arm

Between blocks: Cochran's Q = 61.6 on 32 df (p = 0.0013), common between-block sd tau = 0.141 on the log scale against a median shot-bootstrap sd of 0.158. The 2 ibm_fez blocks alone: Q = 54.5 on 16 df (p = 4.2e-06), tau = 0.243.

Per block: geometric mean over instances (instances above 1) [95% shot-bootstrap interval, 4000 draws]. Pooled: random-effects estimate [95% interval].

Binding instances (6):

| arm | p | block 1 (ibm_fez 2026-12-08) | block 2 (ibm_fez 2026-12-09) | block 3 (ibm_marrakesh 2026-12-09) | pooled |
|---|---|---|---|---|---|
| logrank | 1 | 1.24 (5/6) [0.80, 1.90] | 1.02 (2/6) [0.69, 1.52] | 1.09 (4/6) [0.80, 1.54] | 1.10 [0.84, 1.44] |
| penalty | 1 | 1.45 (5/6) [1.07, 2.42] | 0.85 (2/6) [0.57, 1.26] | 1.21 (4/6) [0.89, 1.67] | 1.14 [0.87, 1.48] |
| sqrt | 1 | 1.02 (4/6) [0.64, 1.64] | 1.08 (4/6) [0.75, 1.60] | 1.08 (5/6) [0.75, 1.53] | 1.06 [0.81, 1.40] |
| std-cvar | 1 | 0.72 (2/6) [0.50, 1.27] | 0.86 (1/6) [0.58, 1.31] | 1.01 (4/6) [0.70, 1.43] | 0.87 [0.66, 1.15] |
| logrank | 2 | 0.85 (4/6) [0.57, 1.28] | 1.39 (4/6) [0.84, 1.92] | 1.06 (4/6) [0.77, 1.76] | 1.07 [0.81, 1.43] |
| penalty | 2 | 0.97 (3/6) [0.67, 1.40] | 1.55 (3/6) [0.86, 1.87] | 1.16 (3/6) [0.76, 1.75] | 1.19 [0.90, 1.57] |
| sqrt | 2 | 0.76 (3/6) [0.58, 1.22] | 1.76 (3/6) [0.97, 2.19] | 1.24 (4/6) [0.80, 1.95] | 1.16 [0.87, 1.54] |
| std-cvar | 2 | 0.64 (2/6) [0.42, 0.99] | 1.74 (4/6) [0.94, 2.16] | 1.14 (3/6) [0.73, 1.76] | 1.08 [0.81, 1.45] |

Slack instances (4):

| arm | p | block 1 (ibm_fez 2026-12-08) | block 2 (ibm_fez 2026-12-09) | block 3 (ibm_marrakesh 2026-12-09) | pooled |
|---|---|---|---|---|---|
| logrank | 1 | 1.09 (3/4) [0.85, 1.41] | 0.78 (0/4) [0.57, 1.05] | 1.12 (3/4) [0.92, 1.36] | 1.00 [0.81, 1.24] |
| penalty | 1 | 4.10 (4/4) [3.38, 5.09] | 5.10 (4/4) [4.16, 6.45] | 4.16 (4/4) [3.54, 4.99] | 4.41 [3.63, 5.37] |
| sqrt | 1 | 1.19 (3/4) [0.92, 1.54] | 1.03 (2/4) [0.78, 1.36] | 1.21 (3/4) [0.99, 1.47] | 1.15 [0.93, 1.42] |
| std-cvar | 1 | 0.96 (2/4) [0.73, 1.26] | 1.16 (4/4) [0.90, 1.53] | 1.01 (2/4) [0.82, 1.26] | 1.04 [0.84, 1.29] |
| logrank | 2 | 1.15 (3/4) [0.88, 1.50] | 1.11 (3/4) [0.86, 1.43] | 1.18 (4/4) [0.93, 1.48] | 1.15 [0.92, 1.42] |
| penalty | 2 | 5.33 (4/4) [4.35, 6.68] | 2.67 (2/4) [2.02, 3.44] | 4.65 (4/4) [3.88, 5.62] | 4.16 [3.39, 5.10] |
| sqrt | 2 | 1.00 (3/4) [0.74, 1.33] | 1.07 (2/4) [0.83, 1.37] | 1.27 (4/4) [1.02, 1.57] | 1.12 [0.90, 1.39] |
| std-cvar | 2 | 0.96 (1/4) [0.73, 1.27] | 1.34 (3/4) [1.05, 1.71] | 1.11 (2/4) [0.89, 1.38] | 1.13 [0.91, 1.40] |

### P_opt over all shots (what a time to solution counts) over the standard arm

Between blocks: Cochran's Q = 79.4 on 32 df (p = 6.6e-06), common between-block sd tau = 0.180 on the log scale against a median shot-bootstrap sd of 0.159. The 2 ibm_fez blocks alone: Q = 57.4 on 16 df (p = 1.4e-06), tau = 0.254.

Per block: geometric mean over instances (instances above 1) [95% shot-bootstrap interval, 4000 draws]. Pooled: random-effects estimate [95% interval].

Binding instances (6):

| arm | p | block 1 (ibm_fez 2026-12-08) | block 2 (ibm_fez 2026-12-09) | block 3 (ibm_marrakesh 2026-12-09) | pooled |
|---|---|---|---|---|---|
| logrank | 1 | 1.26 (4/6) [0.81, 1.92] | 1.04 (3/6) [0.70, 1.52] | 1.10 (4/6) [0.81, 1.53] | 1.12 [0.84, 1.51] |
| penalty | 1 | 1.37 (3/6) [1.02, 2.25] | 0.69 (2/6) [0.47, 1.04] | 0.76 (1/6) [0.57, 1.05] | 0.88 [0.66, 1.18] |
| sqrt | 1 | 1.03 (2/6) [0.64, 1.66] | 1.13 (4/6) [0.77, 1.64] | 1.10 (5/6) [0.78, 1.55] | 1.09 [0.81, 1.48] |
| std-cvar | 1 | 0.70 (0/6) [0.49, 1.22] | 0.86 (1/6) [0.59, 1.29] | 1.01 (4/6) [0.70, 1.42] | 0.86 [0.64, 1.17] |
| logrank | 2 | 0.85 (3/6) [0.58, 1.30] | 1.39 (4/6) [0.82, 1.93] | 1.03 (4/6) [0.74, 1.74] | 1.06 [0.77, 1.46] |
| penalty | 2 | 0.97 (3/6) [0.67, 1.41] | 1.55 (3/6) [0.87, 1.90] | 0.68 (2/6) [0.44, 1.03] | 1.01 [0.75, 1.38] |
| sqrt | 2 | 0.74 (3/6) [0.56, 1.19] | 1.80 (4/6) [1.01, 2.24] | 1.24 (4/6) [0.79, 1.93] | 1.16 [0.85, 1.59] |
| std-cvar | 2 | 0.63 (1/6) [0.42, 0.99] | 1.69 (4/6) [0.90, 2.10] | 1.13 (3/6) [0.71, 1.73] | 1.06 [0.77, 1.46] |

Slack instances (4):

| arm | p | block 1 (ibm_fez 2026-12-08) | block 2 (ibm_fez 2026-12-09) | block 3 (ibm_marrakesh 2026-12-09) | pooled |
|---|---|---|---|---|---|
| logrank | 1 | 1.10 (3/4) [0.85, 1.43] | 0.75 (0/4) [0.54, 1.02] | 1.11 (3/4) [0.90, 1.37] | 0.99 [0.77, 1.28] |
| penalty | 1 | 4.06 (4/4) [3.31, 5.05] | 4.94 (4/4) [3.99, 6.25] | 2.99 (4/4) [2.53, 3.58] | 3.87 [3.06, 4.90] |
| sqrt | 1 | 1.18 (3/4) [0.92, 1.53] | 1.05 (1/4) [0.79, 1.39] | 1.19 (3/4) [0.98, 1.46] | 1.15 [0.89, 1.47] |
| std-cvar | 1 | 0.97 (1/4) [0.74, 1.27] | 1.19 (4/4) [0.91, 1.55] | 1.04 (3/4) [0.84, 1.27] | 1.06 [0.83, 1.36] |
| logrank | 2 | 1.20 (4/4) [0.91, 1.59] | 1.16 (3/4) [0.89, 1.50] | 1.22 (4/4) [0.97, 1.52] | 1.19 [0.93, 1.53] |
| penalty | 2 | 5.92 (4/4) [4.85, 7.46] | 2.95 (2/4) [2.27, 3.85] | 4.33 (4/4) [3.62, 5.29] | 4.30 [3.38, 5.47] |
| sqrt | 2 | 1.03 (3/4) [0.78, 1.36] | 1.10 (2/4) [0.85, 1.43] | 1.30 (4/4) [1.05, 1.61] | 1.15 [0.89, 1.47] |
| std-cvar | 2 | 1.00 (1/4) [0.76, 1.32] | 1.37 (4/4) [1.08, 1.77] | 1.17 (2/4) [0.94, 1.46] | 1.17 [0.92, 1.51] |

Device post-selected P_opt per instance and block, binding (uniform baseline in the last column):

| instance | block | logrank p=1 | logrank p=2 | penalty p=1 | penalty p=2 | sqrt p=1 | sqrt p=2 | std p=1 | std p=2 | std-cvar p=1 | std-cvar p=2 | uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_010nodes_seed2_2cap | 1 | 0.097 | 0.061 | 0.102 | 0.076 | 0.104 | 0.079 | 0.085 | 0.049 | 0.077 | 0.054 | 0.0222 |
| syn_010nodes_seed2_2cap | 2 | 0.108 | 0.106 | 0.111 | 0.075 | 0.112 | 0.115 | 0.082 | 0.080 | 0.096 | 0.079 | 0.0222 |
| syn_010nodes_seed2_2cap | 3 | 0.099 | 0.101 | 0.116 | 0.041 | 0.100 | 0.112 | 0.085 | 0.060 | 0.070 | 0.079 | 0.0222 |
| syn_010nodes_seed4_2cap | 1 | 0.076 | 0.079 | 0.081 | 0.058 | 0.079 | 0.064 | 0.076 | 0.074 | 0.078 | 0.030 | 0.0222 |
| syn_010nodes_seed4_2cap | 2 | 0.071 | 0.082 | 0.039 | 0.061 | 0.078 | 0.081 | 0.075 | 0.084 | 0.066 | 0.076 | 0.0222 |
| syn_010nodes_seed4_2cap | 3 | 0.100 | 0.097 | 0.080 | 0.053 | 0.120 | 0.085 | 0.084 | 0.084 | 0.101 | 0.065 | 0.0222 |
| syn_012nodes_seed11_2cap | 1 | 0.034 | 0.059 | 0.040 | 0.022 | 0.034 | 0.063 | 0.031 | 0.058 | 0.027 | 0.053 | 0.0152 |
| syn_012nodes_seed11_2cap | 2 | 0.030 | 0.061 | 0.006 | 0.013 | 0.035 | 0.052 | 0.034 | 0.053 | 0.034 | 0.057 | 0.0152 |
| syn_012nodes_seed11_2cap | 3 | 0.035 | 0.063 | 0.022 | 0.041 | 0.046 | 0.064 | 0.040 | 0.070 | 0.048 | 0.061 | 0.0152 |
| syn_012nodes_seed5_2cap | 1 | 0.028 | 0.028 | 0.117 | 0.053 | 0.022 | 0.041 | 0.028 | 0.028 | 0.021 | 0.040 | 0.0152 |
| syn_012nodes_seed5_2cap | 2 | 0.025 | 0.041 | 0.027 | 0.091 | 0.027 | 0.027 | 0.029 | 0.045 | 0.028 | 0.047 | 0.0152 |
| syn_012nodes_seed5_2cap | 3 | 0.029 | 0.037 | 0.032 | 0.036 | 0.033 | 0.037 | 0.024 | 0.031 | 0.028 | 0.032 | 0.0152 |
| syn_012nodes_seed6_3cap | 1 | 0.002 | 0.004 | 0.014 | 0.007 | 0.001 | 0.004 | 0.001 | 0.004 | 0.001 | 0.001 | 0.0045 |
| syn_012nodes_seed6_3cap | 2 | 0.005 | 0.003 | 0.011 | 0.009 | 0.004 | 0.001 | 0.003 | 0.000 | 0.001 | 0.003 | 0.0045 |
| syn_012nodes_seed6_3cap | 3 | 0.004 | 0.000 | 0.008 | 0.003 | 0.004 | 0.004 | 0.003 | 0.001 | 0.002 | 0.003 | 0.0045 |
| syn_012nodes_seed8_3cap | 1 | 0.005 | 0.001 | 0.000 | 0.003 | 0.002 | 0.000 | 0.002 | 0.007 | 0.000 | 0.001 | 0.0045 |
| syn_012nodes_seed8_3cap | 2 | 0.003 | 0.000 | 0.003 | 0.002 | 0.004 | 0.009 | 0.004 | 0.000 | 0.004 | 0.003 | 0.0045 |
| syn_012nodes_seed8_3cap | 3 | 0.006 | 0.005 | 0.009 | 0.010 | 0.003 | 0.001 | 0.008 | 0.002 | 0.009 | 0.002 | 0.0045 |

Device post-selected P_opt per instance and block, slack (uniform baseline in the last column):

| instance | block | logrank p=1 | logrank p=2 | penalty p=1 | penalty p=2 | sqrt p=1 | sqrt p=2 | std p=1 | std p=2 | std-cvar p=1 | std-cvar p=2 | uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_010nodes_seed0_2cap | 1 | 0.075 | 0.083 | 0.164 | 0.086 | 0.075 | 0.074 | 0.072 | 0.062 | 0.071 | 0.061 | 0.0222 |
| syn_010nodes_seed0_2cap | 2 | 0.071 | 0.052 | 0.162 | 0.038 | 0.073 | 0.033 | 0.082 | 0.050 | 0.090 | 0.090 | 0.0222 |
| syn_010nodes_seed0_2cap | 3 | 0.065 | 0.069 | 0.157 | 0.098 | 0.068 | 0.075 | 0.083 | 0.061 | 0.085 | 0.080 | 0.0222 |
| syn_010nodes_seed1_3cap | 1 | 0.026 | 0.024 | 0.037 | 0.078 | 0.032 | 0.026 | 0.023 | 0.022 | 0.023 | 0.021 | 0.0083 |
| syn_010nodes_seed1_3cap | 2 | 0.010 | 0.033 | 0.047 | 0.009 | 0.019 | 0.030 | 0.019 | 0.037 | 0.020 | 0.043 | 0.0083 |
| syn_010nodes_seed1_3cap | 3 | 0.035 | 0.031 | 0.052 | 0.058 | 0.044 | 0.027 | 0.033 | 0.027 | 0.032 | 0.026 | 0.0083 |
| syn_010nodes_seed3_3cap | 1 | 0.016 | 0.012 | 0.212 | 0.317 | 0.016 | 0.009 | 0.017 | 0.013 | 0.012 | 0.014 | 0.0083 |
| syn_010nodes_seed3_3cap | 2 | 0.012 | 0.013 | 0.179 | 0.320 | 0.014 | 0.019 | 0.014 | 0.010 | 0.020 | 0.017 | 0.0083 |
| syn_010nodes_seed3_3cap | 3 | 0.017 | 0.017 | 0.230 | 0.316 | 0.016 | 0.023 | 0.014 | 0.013 | 0.013 | 0.023 | 0.0083 |
| wdn_fourteen_pipe_12nodes_2cap | 1 | 0.050 | 0.058 | 0.263 | 0.340 | 0.060 | 0.048 | 0.039 | 0.046 | 0.050 | 0.039 | 0.0152 |
| wdn_fourteen_pipe_12nodes_2cap | 2 | 0.019 | 0.049 | 0.250 | 0.352 | 0.027 | 0.049 | 0.021 | 0.037 | 0.025 | 0.037 | 0.0152 |
| wdn_fourteen_pipe_12nodes_2cap | 3 | 0.064 | 0.076 | 0.268 | 0.379 | 0.074 | 0.078 | 0.042 | 0.065 | 0.046 | 0.045 | 0.0152 |

