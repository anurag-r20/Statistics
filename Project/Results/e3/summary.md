# E3: QAOA with the multicanonical cost, its surrogates and the baselines

## Surrogates (Section 2.5): q fitted to plain SAMC and to SAMC with the tail archive

14 instances, 5 SAMC seeds each (B = 1e7). Minimum gap of the complete-mixer anneal with q scaled to [0, 1] on F_k, as a ratio to the exact f_1's gap (geometric mean over instances of the median over seeds).

| pattern | estimate | gap / exact gap | R^2 median (min) | lowest-bin RMS error | argmin q optimal | worst rank of the optimum under q | pairs |
|---|---|---|---|---|---|---|---|
| pipe | plain | 0.68 (median 0.74, 0.24 to 1.12; above 1 on 1/14, p = 0.00085) | 0.929 (0.748) | 0.083 | 93% | 1 | 25 |
| pipe | K100 | 0.80 (median 0.86, 0.40 to 1.15; above 1 on 3/14, p = 0.0067) | 0.930 (0.750) | 0.077 | 93% | 1 | 25 |
| lasso | plain | 0.71 (median 0.85, 0.12 to 1.17; above 1 on 3/14, p = 0.0052) | 0.978 (0.905) | 0.044 | 100% | 0 | 49 |
| lasso | K100 | 0.95 (median 1.00, 0.41 to 1.25; above 1 on 7/14, p = 0.81) | 0.978 (0.905) | 0.041 | 100% | 0 | 48 |
| all | plain | 0.82 (median 0.93, 0.36 to 1.09; above 1 on 3/14, p = 0.025) | 0.991 (0.944) | 0.023 | 100% | 0 | 190 |
| all | K100 | 1.05 (median 1.04, 0.86 to 1.27; above 1 on 11/14, p = 0.049) | 0.991 (0.946) | 0.022 | 100% | 0 | 190 |

Tail against plain, same SAMC chain (gap of q from the tail estimate / gap of q from the plain one):

| pattern | ratio |
|---|---|
| pipe | 1.19 (median 1.06, 0.61 to 2.59; above 1 on 13/14, p = 0.0085) |
| lasso | 1.33 (median 1.12, 1.01 to 3.52; above 1 on 14/14, p = 0.00012) |
| all | 1.28 (median 1.14, 1.00 to 2.84; above 1 on 14/14, p = 0.00012) |

Tempered weights (gamma = 0.25, all pairs, seed 0): gap ratio to the untempered fit 0.96 (median 1.01, 0.26 to 1.65; above 1 on 19/28, p = 0.23).

## Trotterized annealing (complete mixer, step 0.25)

P_opt at the end of an anneal of total time T (median over instances):

| arm | T = 1 | T = 3 | T = 10 | T = 30 | T = 100 | T = 300 | T = 1000 |
|---|---|---|---|---|---|---|---|
| logrank | 0.000 | 0.000 | 0.001 | 0.017 | 0.148 | 0.557 | 0.963 |
| logrank-exact | 0.000 | 0.000 | 0.001 | 0.017 | 0.148 | 0.556 | 0.963 |
| logrank-plain | 0.000 | 0.000 | 0.001 | 0.016 | 0.135 | 0.538 | 0.960 |
| pow.25 | 0.000 | 0.000 | 0.001 | 0.011 | 0.049 | 0.153 | 0.435 |
| q-all | 0.000 | 0.000 | 0.001 | 0.019 | 0.188 | 0.686 | 0.993 |
| q-all-plain | 0.000 | 0.000 | 0.001 | 0.019 | 0.174 | 0.675 | 0.993 |
| q-lasso | 0.000 | 0.000 | 0.001 | 0.018 | 0.208 | 0.690 | 0.990 |
| q-lasso-plain | 0.000 | 0.000 | 0.001 | 0.018 | 0.192 | 0.707 | 0.993 |
| q-pipe | 0.000 | 0.000 | 0.001 | 0.021 | 0.247 | 0.780 | 0.996 |
| q-pipe-plain | 0.000 | 0.000 | 0.001 | 0.020 | 0.233 | 0.758 | 0.995 |
| sqrt | 0.000 | 0.000 | 0.001 | 0.011 | 0.089 | 0.342 | 0.805 |
| std | 0.000 | 0.000 | 0.001 | 0.005 | 0.029 | 0.148 | 0.636 |

T_0.5 is the time at which P_opt first reaches 0.5, interpolated linearly in log T between grid points (infinite if P_opt < 0.5 at T = 1000). Speed-up T_std / T_arm over instances where both reach 0.5; the next two columns count the instances where only one of them does (the speed-up there is censored: at least T_max / T_arm). P_opt ratios to the standard cost are paired over instances. The last column counts instances with P_opt < 0.1 at T = 1000 (the anneal ends away from the optimum).

| arm | reaches 0.5 | T_std / T_arm (both reach) | only the arm reaches | only std reaches | P_opt / P_opt(std) at T = 100 | at T = 1000 | fails at T = 1000 |
|---|---|---|---|---|---|---|---|
| logrank | 13/14 | 2.11 (median 2.27, 0.90 to 3.62; above 1 on 7/8, p = 0.016) | 5 (each > 2.1) | 0 | 3.62 (median 3.61, 1.60 to 12.50; above 1 on 14/14, p = 0.00012) | 1.88 (median 1.54, 0.90 to 11.49; above 1 on 13/14, p = 0.00037) | 0 |
| logrank-exact | 13/14 | 2.11 (median 2.27, 0.90 to 3.62; above 1 on 7/8, p = 0.016) | 5 (each > 2.1) | 0 | 3.62 (median 3.61, 1.60 to 12.51; above 1 on 14/14, p = 0.00012) | 1.88 (median 1.54, 0.90 to 11.49; above 1 on 13/14, p = 0.00037) | 0 |
| logrank-plain | 13/14 | 2.14 (median 2.30, 0.94 to 4.11; above 1 on 7/8, p = 0.016) | 5 (each > 2.3) | 0 | 3.58 (median 3.44, 1.58 to 12.35; above 1 on 14/14, p = 0.00012) | 1.88 (median 1.47, 0.93 to 11.64; above 1 on 13/14, p = 0.00037) | 0 |
| pow.25 | 5/14 | 0.93 (median 1.21, 0.55 to 1.23; above 1 on 2/3) | 2 (each > 2.5) | 5 | 1.32 (median 1.39, 0.32 to 8.20; above 1 on 10/14, p = 0.22) | 0.79 (median 0.71, 0.13 to 9.87; above 1 on 4/14, p = 0.14) | 0 |
| q-all | 14/14 | 2.66 (median 2.91, 1.11 to 5.30; above 1 on 8/8, p = 0.0078) | 6 (each > 2.2) | 0 | 5.00 (median 4.84, 1.93 to 15.08; above 1 on 14/14, p = 0.00012) | 2.06 (median 1.57, 1.04 to 11.72; above 1 on 14/14, p = 0.00012) | 0 |
| q-all-plain | 14/14 | 2.68 (median 2.95, 1.14 to 5.32; above 1 on 8/8, p = 0.0078) | 6 (each > 1.9) | 0 | 4.85 (median 4.57, 1.89 to 14.58; above 1 on 14/14, p = 0.00012) | 2.05 (median 1.57, 1.06 to 11.75; above 1 on 14/14, p = 0.00012) | 0 |
| q-lasso | 14/14 | 2.96 (median 3.02, 1.43 to 5.43; above 1 on 8/8, p = 0.0078) | 6 (each > 2.7) | 0 | 5.33 (median 5.20, 2.34 to 14.83; above 1 on 14/14, p = 0.00012) | 2.09 (median 1.57, 1.07 to 11.63; above 1 on 14/14, p = 0.00012) | 0 |
| q-lasso-plain | 14/14 | 2.92 (median 3.03, 1.44 to 5.24; above 1 on 8/8, p = 0.0078) | 6 (each > 1.8) | 0 | 5.15 (median 4.93, 2.33 to 14.77; above 1 on 14/14, p = 0.00012) | 2.01 (median 1.57, 1.07 to 11.65; above 1 on 14/14, p = 0.00012) | 0 |
| q-pipe | 13/14 | 3.12 (median 3.11, 1.81 to 4.85; above 1 on 8/8, p = 0.0078) | 5 (each > 1.8) | 0 | 6.06 (median 6.30, 3.00 to 13.78; above 1 on 14/14, p = 0.00012) | 1.61 (median 1.50, 0.08 to 11.78; above 1 on 13/14, p = 0.013) | 1 |
| q-pipe-plain | 12/14 | 3.05 (median 2.98, 1.79 to 4.80; above 1 on 8/8, p = 0.0078) | 4 (each > 2.4) | 0 | 5.80 (median 6.10, 2.96 to 13.33; above 1 on 14/14, p = 0.00012) | 1.45 (median 1.43, 0.05 to 11.78; above 1 on 13/14, p = 0.013) | 1 |
| sqrt | 11/14 | 1.70 (median 1.48, 1.00 to 3.01; above 1 on 5/6, p = 0.062) | 5 (each > 1.6) | 2 | 2.44 (median 2.75, 0.92 to 5.17; above 1 on 13/14, p = 0.00024) | 1.50 (median 1.21, 0.46 to 9.85; above 1 on 11/14, p = 0.042) | 0 |

The same P_opt ratios by regime (9 binding, 5 slack instances; the XY arms never leave F_k, so the regime changes only which instances are compared):

| arm | T | binding | slack |
|---|---|---|---|
| logrank | 100 | 3.80 (median 3.66, 1.60 to 12.50; above 1 on 9/9, p = 0.0039) | 3.32 (median 2.98, 2.55 to 4.60; above 1 on 5/5, p = 0.062) |
| logrank | 1000.0 | 2.10 (median 1.53, 0.90 to 11.49; above 1 on 8/9, p = 0.0078) | 1.54 (median 1.55, 1.07 to 2.42; above 1 on 5/5, p = 0.062) |
| logrank-exact | 100 | 3.80 (median 3.65, 1.60 to 12.51; above 1 on 9/9, p = 0.0039) | 3.31 (median 2.97, 2.55 to 4.59; above 1 on 5/5, p = 0.062) |
| logrank-exact | 1000.0 | 2.10 (median 1.53, 0.90 to 11.49; above 1 on 8/9, p = 0.0078) | 1.54 (median 1.55, 1.07 to 2.42; above 1 on 5/5, p = 0.062) |
| logrank-plain | 100 | 3.68 (median 3.47, 1.58 to 12.35; above 1 on 9/9, p = 0.0039) | 3.42 (median 3.32, 2.52 to 4.61; above 1 on 5/5, p = 0.062) |
| logrank-plain | 1000.0 | 2.08 (median 1.37, 0.93 to 11.64; above 1 on 8/9, p = 0.0078) | 1.55 (median 1.56, 1.07 to 2.62; above 1 on 5/5, p = 0.062) |
| pow.25 | 100 | 1.43 (median 1.41, 0.32 to 8.20; above 1 on 7/9, p = 0.36) | 1.13 (median 1.14, 0.67 to 1.77; above 1 on 3/5, p = 0.44) |
| pow.25 | 1000.0 | 0.86 (median 0.82, 0.13 to 9.87; above 1 on 3/9, p = 0.5) | 0.68 (median 0.67, 0.51 to 1.08; above 1 on 1/5, p = 0.12) |
| q-all | 100 | 4.88 (median 5.05, 1.93 to 15.08; above 1 on 9/9, p = 0.0039) | 5.24 (median 4.39, 2.88 to 10.29; above 1 on 5/5, p = 0.062) |
| q-all | 1000.0 | 2.25 (median 1.58, 1.04 to 11.72; above 1 on 9/9, p = 0.0039) | 1.75 (median 1.56, 1.07 to 3.06; above 1 on 5/5, p = 0.062) |
| q-all-plain | 100 | 4.70 (median 4.79, 1.89 to 14.58; above 1 on 9/9, p = 0.0039) | 5.15 (median 4.24, 2.83 to 9.93; above 1 on 5/5, p = 0.062) |
| q-all-plain | 1000.0 | 2.27 (median 1.58, 1.06 to 11.75; above 1 on 9/9, p = 0.0039) | 1.72 (median 1.56, 1.07 to 2.91; above 1 on 5/5, p = 0.062) |
| q-lasso | 100 | 5.31 (median 5.49, 2.34 to 14.83; above 1 on 9/9, p = 0.0039) | 5.36 (median 4.79, 3.06 to 9.66; above 1 on 5/5, p = 0.062) |
| q-lasso | 1000.0 | 2.27 (median 1.58, 1.16 to 11.63; above 1 on 9/9, p = 0.0039) | 1.81 (median 1.56, 1.07 to 3.49; above 1 on 5/5, p = 0.062) |
| q-lasso-plain | 100 | 5.11 (median 5.28, 2.33 to 14.77; above 1 on 9/9, p = 0.0039) | 5.23 (median 4.56, 2.94 to 9.89; above 1 on 5/5, p = 0.062) |
| q-lasso-plain | 1000.0 | 2.17 (median 1.58, 1.17 to 11.65; above 1 on 9/9, p = 0.0039) | 1.74 (median 1.56, 1.07 to 2.95; above 1 on 5/5, p = 0.062) |
| q-pipe | 100 | 6.47 (median 6.15, 3.00 to 13.78; above 1 on 9/9, p = 0.0039) | 5.38 (median 6.45, 3.23 to 7.52; above 1 on 5/5, p = 0.062) |
| q-pipe | 1000.0 | 2.29 (median 1.58, 1.18 to 11.78; above 1 on 9/9, p = 0.0039) | 0.85 (median 1.14, 0.08 to 2.83; above 1 on 4/5, p = 0.62) |
| q-pipe-plain | 100 | 6.21 (median 5.93, 2.96 to 13.33; above 1 on 9/9, p = 0.0039) | 5.13 (median 6.26, 3.12 to 6.83; above 1 on 5/5, p = 0.062) |
| q-pipe-plain | 1000.0 | 2.24 (median 1.58, 1.18 to 11.78; above 1 on 9/9, p = 0.0039) | 0.66 (median 1.14, 0.05 to 1.56; above 1 on 4/5, p = 0.62) |
| sqrt | 100 | 2.44 (median 2.79, 0.92 to 5.17; above 1 on 8/9, p = 0.0078) | 2.44 (median 2.72, 1.46 to 3.66; above 1 on 5/5, p = 0.062) |
| sqrt | 1000.0 | 1.65 (median 1.23, 0.46 to 9.85; above 1 on 7/9, p = 0.16) | 1.26 (median 1.04, 0.96 to 2.11; above 1 on 4/5, p = 0.19) |

## Trained QAOA (complete mixer; budget of 800 evaluations of 1000 shots each, from the TQA scan)

Median P_opt (over instances and seeds), mean loss:

| arm | trainer | p = 1 | p = 2 | p = 4 | p = 8 |
|---|---|---|---|---|---|
| logrank | cobyla | 0.004 | 0.011 | 0.028 | 0.076 |
| logrank | sgld | 0.004 | 0.011 | 0.056 | 0.336 |
| logrank | spsa | 0.004 | 0.012 | 0.066 | 0.320 |
| q-all | cobyla | 0.013 | 0.058 | 0.128 | 0.226 |
| q-all | sgld | 0.012 | 0.061 | 0.165 | 0.571 |
| q-all | spsa | 0.012 | 0.067 | 0.155 | 0.565 |
| q-pipe | cobyla | 0.026 | 0.091 | 0.193 | 0.330 |
| q-pipe | sgld | 0.027 | 0.093 | 0.265 | 0.552 |
| q-pipe | spsa | 0.027 | 0.093 | 0.270 | 0.546 |
| sqrt | cobyla | 0.007 | 0.022 | 0.020 | 0.061 |
| sqrt | sgld | 0.007 | 0.024 | 0.039 | 0.177 |
| sqrt | spsa | 0.007 | 0.022 | 0.038 | 0.166 |
| std | cobyla | 0.004 | 0.016 | 0.026 | 0.047 |
| std | sgld | 0.003 | 0.018 | 0.037 | 0.072 |
| std | spsa | 0.003 | 0.018 | 0.037 | 0.070 |

Trainers, paired over (instance, arm), P_opt ratio:

| ratio | p | value |
|---|---|---|
| sgld / spsa | 1 | 1.06 (median 1.00, 0.71 to 35.32; above 1 on 34/70, p = 0.56) |
| sgld / spsa | 2 | 0.96 (median 0.99, 0.39 to 1.36; above 1 on 28/70, p = 0.053) |
| sgld / spsa | 4 | 1.01 (median 1.04, 0.56 to 1.91; above 1 on 42/70, p = 0.14) |
| sgld / spsa | 8 | 0.95 (median 0.98, 0.34 to 1.29; above 1 on 31/70, p = 0.048) |
| cobyla / spsa | 1 | 1.14 (median 1.05, 0.89 to 31.75; above 1 on 51/70, p = 3.2e-05) |
| cobyla / spsa | 2 | 0.82 (median 0.94, 0.11 to 2.49; above 1 on 21/70, p = 6.5e-05) |
| cobyla / spsa | 4 | 0.53 (median 0.65, 0.03 to 1.46; above 1 on 4/70, p = 7.7e-12) |
| cobyla / spsa | 8 | 0.44 (median 0.48, 0.07 to 0.95; above 1 on 0/70, p = 3.6e-13) |

Arms, paired over instances (all trainers pooled), P_opt ratio:

| ratio | p | value |
|---|---|---|
| logrank / std | 1 | 1.12 (median 0.82, 0.43 to 13.19; above 1 on 5/14, p = 0.76) |
| logrank / std | 2 | 0.44 (median 0.47, 0.06 to 1.90; above 1 on 4/14, p = 0.025) |
| logrank / std | 4 | 1.02 (median 1.15, 0.12 to 3.28; above 1 on 7/14, p = 0.76) |
| logrank / std | 8 | 2.73 (median 2.79, 0.20 to 20.06; above 1 on 12/14, p = 0.0067) |
| q-all / std | 1 | 3.34 (median 2.41, 0.71 to 40.88; above 1 on 13/14, p = 0.00061) |
| q-all / std | 2 | 1.82 (median 3.29, 0.05 to 14.35; above 1 on 10/14, p = 0.22) |
| q-all / std | 4 | 4.01 (median 4.91, 0.82 to 10.34; above 1 on 13/14, p = 0.00024) |
| q-all / std | 8 | 5.11 (median 5.16, 0.49 to 25.93; above 1 on 13/14, p = 0.00024) |
| q-pipe / std | 1 | 7.39 (median 6.08, 2.28 to 44.72; above 1 on 14/14, p = 0.00012) |
| q-pipe / std | 2 | 3.58 (median 6.56, 0.18 to 14.61; above 1 on 12/14, p = 0.0023) |
| q-pipe / std | 4 | 5.93 (median 7.08, 2.03 to 10.54; above 1 on 14/14, p = 0.00012) |
| q-pipe / std | 8 | 6.19 (median 7.05, 2.22 to 21.50; above 1 on 14/14, p = 0.00012) |
| sqrt / std | 1 | 1.80 (median 1.88, 0.83 to 3.60; above 1 on 12/14, p = 0.00061) |
| sqrt / std | 2 | 0.93 (median 1.32, 0.13 to 2.16; above 1 on 8/14, p = 0.9) |
| sqrt / std | 4 | 0.76 (median 1.33, 0.06 to 3.04; above 1 on 8/14, p = 0.95) |
| sqrt / std | 8 | 1.46 (median 2.50, 0.05 to 5.13; above 1 on 11/14, p = 0.091) |

The same by regime:

| ratio | p | binding | slack |
|---|---|---|---|
| logrank / std | 1 | 1.08 (median 0.98, 0.44 to 6.97; above 1 on 3/9, p = 0.82) | 1.20 (median 0.66, 0.43 to 13.19; above 1 on 2/5, p = 0.81) |
| logrank / std | 2 | 0.38 (median 0.35, 0.06 to 1.90; above 1 on 3/9, p = 0.098) | 0.55 (median 0.58, 0.24 to 1.51; above 1 on 1/5, p = 0.19) |
| logrank / std | 4 | 0.86 (median 1.31, 0.12 to 3.28; above 1 on 5/9, p = 0.91) | 1.38 (median 0.98, 0.76 to 3.01; above 1 on 2/5, p = 0.81) |
| logrank / std | 8 | 2.60 (median 2.36, 0.20 to 20.06; above 1 on 7/9, p = 0.074) | 2.99 (median 3.22, 1.69 to 5.18; above 1 on 5/5, p = 0.062) |
| q-all / std | 1 | 2.85 (median 2.46, 0.71 to 17.45; above 1 on 8/9, p = 0.012) | 4.42 (median 2.36, 1.27 to 40.88; above 1 on 5/5, p = 0.062) |
| q-all / std | 2 | 1.08 (median 3.24, 0.05 to 5.50; above 1 on 5/9, p = 0.91) | 4.66 (median 6.32, 1.33 to 14.35; above 1 on 5/5, p = 0.062) |
| q-all / std | 4 | 3.40 (median 4.05, 0.82 to 8.90; above 1 on 8/9, p = 0.0078) | 5.42 (median 5.96, 1.84 to 10.34; above 1 on 5/5, p = 0.062) |
| q-all / std | 8 | 4.83 (median 4.72, 0.49 to 25.93; above 1 on 8/9, p = 0.0078) | 5.65 (median 5.64, 2.57 to 9.67; above 1 on 5/5, p = 0.062) |
| q-pipe / std | 1 | 7.69 (median 5.92, 4.02 to 44.72; above 1 on 9/9, p = 0.0039) | 6.86 (median 6.24, 2.28 to 21.17; above 1 on 5/5, p = 0.062) |
| q-pipe / std | 2 | 3.20 (median 6.99, 0.18 to 14.61; above 1 on 7/9, p = 0.039) | 4.40 (median 6.50, 2.02 to 7.86; above 1 on 5/5, p = 0.062) |
| q-pipe / std | 4 | 5.95 (median 6.40, 2.21 to 10.54; above 1 on 9/9, p = 0.0039) | 5.89 (median 8.52, 2.03 to 10.01; above 1 on 5/5, p = 0.062) |
| q-pipe / std | 8 | 6.61 (median 7.78, 2.34 to 21.50; above 1 on 9/9, p = 0.0039) | 5.51 (median 5.37, 2.22 to 10.03; above 1 on 5/5, p = 0.062) |
| sqrt / std | 1 | 1.94 (median 1.94, 0.90 to 3.60; above 1 on 8/9, p = 0.0078) | 1.58 (median 1.51, 0.83 to 2.43; above 1 on 4/5, p = 0.12) |
| sqrt / std | 2 | 0.82 (median 0.78, 0.13 to 2.16; above 1 on 4/9, p = 0.91) | 1.17 (median 1.52, 0.32 to 1.96; above 1 on 4/5, p = 0.62) |
| sqrt / std | 4 | 0.68 (median 1.22, 0.06 to 2.71; above 1 on 5/9, p = 1) | 0.94 (median 1.44, 0.14 to 3.04; above 1 on 3/5, p = 0.81) |
| sqrt / std | 8 | 1.46 (median 2.09, 0.05 to 5.13; above 1 on 8/9, p = 0.13) | 1.46 (median 2.91, 0.36 to 4.89; above 1 on 3/5, p = 0.31) |

SGLD temperature: T_t from 0.00076 to 0.00017; effective temperature (T_t + eps_t Var(g_t)/2) from 0.0016 to 0.00092 (medians).

Mean against CVaR training (SPSA), P_opt ratio paired over (instance, p):

| arm | ratio | value |
|---|---|---|
| std | cvar0.1 / mean | 1.17 (median 1.17, 0.42 to 28.12; above 1 on 25/44, p = 0.12) |
| logrank | cvar0.1 / mean | 1.40 (median 1.45, 0.22 to 11.79; above 1 on 30/48, p = 0.029) |
| q-pipe | cvar0.1 / mean | 0.65 (median 0.55, 0.05 to 47.53; above 1 on 15/44, p = 0.00099) |
| std | cvar0.25 / mean | 1.37 (median 1.28, 0.44 to 24.92; above 1 on 36/44, p = 1.2e-06) |
| logrank | cvar0.25 / mean | 1.70 (median 1.41, 0.41 to 12.71; above 1 on 37/48, p = 1.2e-05) |
| q-pipe | cvar0.25 / mean | 0.96 (median 1.02, 0.05 to 47.55; above 1 on 24/46, p = 0.4) |

