# E2: how much of the exact-DOS gap gain survives binning, SAMC and truncation

## SAMC estimates (two stages, 100 bins, no knowledge of the optimum)

| budget | runs | found the optimum | median / max error in log g (same bins) | median / max error in v from Monte Carlo | median / max total error in v |
|---|---|---|---|---|---|
| 1e+06 | 380 | 100.0% | 0.202 / 0.629 | 0.0095 / 0.0392 | 0.0462 / 0.0978 |
| 1e+07 | 380 | 100.0% | 0.062 / 0.188 | 0.0031 / 0.0157 | 0.0442 / 0.0917 |
| 1e+08 | 95 | 100.0% | 0.020 / 0.050 | 0.0010 / 0.0024 | 0.0464 / 0.0882 |

Census of the lowest 5 bins (stage 2 of the B = 1e7 runs): complete in 100% of 57 runs (15 states median, 100 max); the chain matches the run without a census in 100%.

Tail archive (stage 2 of the B = 1e7 runs; K fixed in advance):

| K | runs | equals the exact K lowest | holds every state below its top | median / min tail size | min entries per state (worst run) | max share entered once | chain matches the plain run |
|---|---|---|---|---|---|---|---|
| 100 | 95 | 100% | 100% | 100 / 99 | 359 | 0.00 | 100% |
| 200 | 95 | 100% | 100% | 200 / 198 | 264 | 0.00 | 100% |

## Gate comparisons, complete mixer (18 instances with at least 500 states)

Geometric mean of gap ratios across instances (paired Wilcoxon signed-rank test on log ratios).

| ratio | value |
|---|---|
| binned a=1 / exact a=1 (binning) | 0.65 (median 0.80, 0.09 to 1.08; above 1 on 3/18, p = 0.0003) |
| samc7 a=1 / exact a=1 (binning + Monte Carlo) | 0.66 (median 0.81, 0.11 to 1.07; above 1 on 3/18, p = 0.0003) |
| exact a=1 / standard | 6.05 (median 4.56, 1.57 to 39.71; above 1 on 18/18, p = 8e-06) |
| samc7 a=1 / standard | 3.99 (median 3.70, 0.52 to 21.11; above 1 on 17/18, p = 5e-05) |
| exact a=1 / best control | 1.37 (median 1.35, 1.10 to 1.72; above 1 on 18/18, p = 8e-06) |
| samc7 a=1 / best control | 0.90 (median 1.05, 0.17 to 1.80; above 1 on 11/18, p = 0.7) |
| tail5 a=1 / exact a=1 (binning with an exact tail) | 1.00 (median 1.00, 1.00 to 1.01; above 1 on 9/18, p = 0.7) |
| samc7-tail5 a=1 / exact a=1 (SAMC with a census) | 1.00 (median 1.00, 1.00 to 1.01; above 1 on 9/18, p = 0.7) |
| samc7-tail5 a=1 / standard | 6.06 (median 4.56, 1.57 to 39.62; above 1 on 18/18, p = 8e-06) |
| samc7-tail5 a=1 / best control | 1.37 (median 1.35, 1.10 to 1.72; above 1 on 18/18, p = 8e-06) |
| tailK100 a=1 / exact a=1 | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 4/18, p = 0.005) |
| tailK200 a=1 / exact a=1 | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 3/18, p = 0.03) |
| samc7-tailK100 a=1 / exact a=1 | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 3/18, p = 0.03) |
| samc7-tailK200 a=1 / exact a=1 | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 6/18, p = 0.3) |
| samc7-tailK100 a=1 / std | 6.05 (median 4.56, 1.57 to 39.74; above 1 on 18/18, p = 8e-06) |
| samc7-tailK100 a=1 / best control | 1.37 (median 1.35, 1.10 to 1.72; above 1 on 18/18, p = 8e-06) |
| samc7-tailK200 a=1 / std | 6.05 (median 4.56, 1.57 to 39.73; above 1 on 18/18, p = 8e-06) |
| samc7-tailK200 a=1 / best control | 1.37 (median 1.35, 1.10 to 1.72; above 1 on 18/18, p = 8e-06) |
| trunc-linear d=10 / exact a=1 | 0.60 (median 0.67, 0.18 to 1.03; above 1 on 2/18, p = 4e-05) |
| trunc-linear d=100 / exact a=1 | 0.58 (median 0.56, 0.16 to 1.10; above 1 on 1/17, p = 0.0001) |
| trunc-linear d=1000 / exact a=1 | 0.48 (median 0.43, 0.12 to 1.13; above 1 on 1/9, p = 0.01) |
| trunc-linear d=10 / best control | 0.83 (median 0.91, 0.27 to 1.30; above 1 on 6/18, p = 0.04) |
| trunc-linear d=100 / best control | 0.79 (median 0.86, 0.24 to 1.47; above 1 on 6/17, p = 0.06) |
| trunc-linear d=1000 / best control | 0.69 (median 0.58, 0.18 to 1.64; above 1 on 4/9, p = 0.2) |
| trunc-linear d=10 / standard | 3.66 (median 4.17, 0.64 to 12.19; above 1 on 17/18, p = 2e-05) |
| trunc-linear d=100 / standard | 3.25 (median 3.79, 0.68 to 7.62; above 1 on 16/17, p = 5e-05) |
| trunc-linear d=1000 / standard | 3.18 (median 3.73, 1.38 to 5.53; above 1 on 9/9, p = 0.004) |
| trunc-flat d=10 (gap above the band) / exact a=1 | 0.59 (median 0.76, 0.14 to 2.46; above 1 on 7/18, p = 0.08) |
| trunc-flat d=100 (gap above the band) / exact a=1 | 0.54 (median 0.33, 0.23 to 7.77; above 1 on 3/13, p = 0.04) |

Interior minimum (smallest strict local minimum of the 41-point profile; instances where both variants have one) and final gap f_(2) - f_(1), complete mixer:

| ratio | interior minimum | final gap |
|---|---|---|
| binned a=1 / exact a=1 (binning) | 0.80 (median 0.82, 0.57 to 1.07; above 1 on 3/16, p = 0.0008) | 0.44 (median 0.61, 0.05 to 0.92; above 1 on 0/18, p = 8e-06) |
| samc7 a=1 / exact a=1 (binning + Monte Carlo) | 0.66 (median 0.80, 0.12 to 1.06; above 1 on 2/18, p = 0.0001) | 0.45 (median 0.62, 0.06 to 0.92; above 1 on 0/18, p = 8e-06) |
| exact a=1 / standard | 3.77 (median 3.42, 1.67 to 10.19; above 1 on 12/12, p = 0.0005) | 11.45 (median 8.73, 2.54 to 96.12; above 1 on 18/18, p = 8e-06) |
| samc7 a=1 / standard | 2.71 (median 2.66, 0.74 to 10.26; above 1 on 11/12, p = 0.001) | 5.11 (median 5.43, 0.50 to 32.64; above 1 on 17/18, p = 4e-05) |
| exact a=1 / best control | 1.33 (median 1.31, 1.00 to 1.74; above 1 on 17/18, p = 2e-05) | 0.28 (median 0.26, 0.16 to 0.68; above 1 on 0/18, p = 8e-06) |
| samc7 a=1 / best control | 0.88 (median 1.04, 0.18 to 1.77; above 1 on 11/18, p = 0.9) | 0.12 (median 0.14, 0.02 to 0.57; above 1 on 0/18, p = 8e-06) |
| tail5 a=1 / exact a=1 (binning with an exact tail) | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 10/18, p = 0.7) | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 0/18, p = 0.3) |
| samc7-tail5 a=1 / exact a=1 (SAMC with a census) | 1.00 (median 1.00, 1.00 to 1.01; above 1 on 11/18, p = 0.6) | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 3/18, p = 0.1) |
| samc7-tail5 a=1 / standard | 3.77 (median 3.43, 1.67 to 10.14; above 1 on 12/12, p = 0.0005) | 11.45 (median 8.73, 2.54 to 96.12; above 1 on 18/18, p = 8e-06) |
| samc7-tail5 a=1 / best control | 1.33 (median 1.31, 1.00 to 1.74; above 1 on 18/18, p = 8e-06) | 0.28 (median 0.26, 0.16 to 0.68; above 1 on 0/18, p = 8e-06) |
| tailK100 a=1 / exact a=1 | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 4/18, p = 0.08) | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 0/18, p = 0.3) |
| tailK200 a=1 / exact a=1 | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 6/18, p = 0.4) | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 0/18, p = 0.3) |
| samc7-tailK100 a=1 / exact a=1 | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 4/18, p = 0.03) | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 3/18, p = 0.1) |
| samc7-tailK200 a=1 / exact a=1 | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 5/18, p = 0.2) | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 3/18, p = 0.1) |
| trunc-linear d=10 / exact a=1 | 0.66 (median 0.74, 0.17 to 1.09; above 1 on 3/18, p = 0.0001) | 0.69 (median 0.93, 0.09 to 2.72; above 1 on 9/18, p = 0.2) |
| trunc-linear d=100 / exact a=1 | 0.58 (median 0.60, 0.15 to 1.09; above 1 on 1/17, p = 0.0001) | 0.55 (median 0.72, 0.08 to 2.33; above 1 on 6/17, p = 0.04) |
| trunc-linear d=1000 / exact a=1 | 0.60 (median 0.81, 0.26 to 1.16; above 1 on 1/9, p = 0.01) | 0.37 (median 0.25, 0.06 to 1.68; above 1 on 3/9, p = 0.1) |

* binding (12 instances): samc7 / exact 0.72 (median 0.91, 0.11 to 1.07; above 1 on 3/12, p = 0.02); samc7 / standard 4.43 (median 5.06, 0.52 to 21.11; above 1 on 11/12, p = 0.001); samc7-tail5 / standard 6.19 (median 6.62, 1.57 to 21.41; above 1 on 12/12, p = 0.0005)
* slack or tied (6 instances): samc7 / exact 0.56 (median 0.76, 0.12 to 0.84; above 1 on 0/6, p = 0.03); samc7 / standard 3.22 (median 3.24, 1.55 to 8.16; above 1 on 6/6, p = 0.03); samc7-tail5 / standard 5.79 (median 3.90, 2.39 to 39.62; above 1 on 6/6, p = 0.03)

Per instance (complete mixer), minimum gap:

| instance | n | k | states | std | best control | exact a=1 | binned a=1 | samc7 a=1 | tail5 a=1 | samc7-tail5 a=1 | samc7-tailK100 a=1 | samc7-tailK200 a=1 | trunc-linear d=10 a=1 | trunc-linear d=100 a=1 | trunc-linear d=1000 a=1 | trunc-flat d=10 a=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test_18nodes_3cap | 18 | 3 | 816 | 2.34e-03 | 3.79e-02 | 5.01e-02 | 4.95e-02 | 4.93e-02 | 5.00e-02 | 5.00e-02 | 5.01e-02 | 5.01e-02 | 2.85e-02 | - | - | 4.68e-02 |
| syn_020nodes_seed0_3cap | 20 | 3 | 1140 | 1.74e-02 | 5.60e-02 | 6.20e-02 | 5.91e-02 | 5.89e-02 | 6.18e-02 | 6.18e-02 | 6.20e-02 | 6.20e-02 | 6.38e-02 | 5.01e-02 | - | 8.77e-02 |
| anytown_22nodes_3cap | 22 | 3 | 1540 | 4.83e-03 | 3.91e-02 | 4.86e-02 | 5.02e-02 | 5.02e-02 | 4.86e-02 | 4.86e-02 | 4.86e-02 | 4.86e-02 | 3.38e-02 | 2.01e-02 | - | 7.35e-02 |
| modified_nineteen_pipe_14nodes_7cap | 14 | 7 | 3432 | 2.38e-02 | 4.24e-02 | 5.65e-02 | 4.27e-02 | 4.37e-02 | 5.70e-02 | 5.70e-02 | 5.65e-02 | 5.65e-02 | 4.08e-02 | 6.23e-02 | - | 4.83e-02 |
| nineteen_pipe_14nodes_7cap | 14 | 7 | 3432 | 1.17e-02 | 4.23e-02 | 5.40e-02 | 4.43e-02 | 4.54e-02 | 5.38e-02 | 5.39e-02 | 5.40e-02 | 5.40e-02 | 5.48e-02 | 4.43e-02 | - | 2.21e-02 |
| syn_030nodes_seed4_3cap | 30 | 3 | 4060 | 3.34e-03 | 2.98e-02 | 3.88e-02 | 2.25e-02 | 2.21e-02 | 3.88e-02 | 3.88e-02 | 3.88e-02 | 3.88e-02 | 2.16e-02 | 1.67e-02 | - | 5.00e-02 |
| syn_020nodes_seed4_4cap | 20 | 4 | 4845 | 1.01e-02 | 3.08e-02 | 4.54e-02 | 3.91e-03 | 5.20e-03 | 4.56e-02 | 4.56e-02 | 4.54e-02 | 4.54e-02 | 3.41e-02 | 4.32e-02 | - | 6.24e-03 |
| syn_020nodes_seed3_4cap | 20 | 4 | 4845 | 1.33e-02 | 3.43e-02 | 4.83e-02 | 2.78e-02 | 2.71e-02 | 4.82e-02 | 4.82e-02 | 4.82e-02 | 4.82e-02 | 3.32e-02 | 4.65e-02 | - | 1.91e-02 |
| new_york_tunnel_20nodes_4cap | 20 | 4 | 4845 | 1.55e-02 | 3.59e-02 | 4.95e-02 | 4.07e-02 | 4.05e-02 | 4.96e-02 | 4.96e-02 | 4.95e-02 | 4.95e-02 | 3.74e-02 | 4.58e-02 | - | 3.32e-02 |
| syn_020nodes_seed2_5cap | 20 | 5 | 15504 | 3.90e-03 | 2.49e-02 | 3.40e-02 | 3.10e-02 | 3.08e-02 | 3.40e-02 | 3.40e-02 | 3.40e-02 | 3.40e-02 | 2.54e-02 | 2.14e-02 | 1.45e-02 | 1.16e-02 |
| test_18nodes_6cap | 18 | 6 | 18564 | 8.28e-03 | 1.48e-02 | 2.06e-02 | 1.26e-02 | 1.28e-02 | 2.06e-02 | 2.06e-02 | 2.06e-02 | 2.06e-02 | 1.43e-02 | 1.51e-02 | 2.33e-02 | 5.11e-03 |
| jilin_28nodes_4cap | 28 | 4 | 20475 | 2.99e-03 | 2.54e-02 | 3.26e-02 | 2.42e-02 | 2.44e-02 | 3.26e-02 | 3.26e-02 | 3.26e-02 | 3.26e-02 | 1.98e-02 | 1.68e-02 | 1.13e-02 | 4.58e-02 |
| hanoi_32nodes_4cap | 32 | 4 | 35960 | 2.03e-02 | 1.95e-02 | 3.19e-02 | 2.83e-02 | 2.92e-02 | 3.21e-02 | 3.20e-02 | 3.19e-02 | 3.19e-02 | 1.31e-02 | 1.39e-02 | 2.80e-02 | 5.19e-03 |
| apulia_24nodes_5cap | 24 | 5 | 42504 | 1.34e-02 | 2.11e-02 | 3.62e-02 | 3.72e-02 | 3.62e-02 | 3.62e-02 | 3.63e-02 | 3.62e-02 | 3.62e-02 | 2.39e-02 | 2.04e-02 | 3.46e-02 | 5.12e-03 |
| syn_030nodes_seed0_5cap | 30 | 5 | 142506 | 7.99e-03 | 1.57e-02 | 2.62e-02 | 2.83e-02 | 2.82e-02 | 2.63e-02 | 2.64e-02 | 2.62e-02 | 2.63e-02 | 1.31e-02 | 1.09e-02 | 1.80e-02 | 4.46e-03 |
| syn_030nodes_seed1_5cap | 30 | 5 | 142506 | 9.30e-04 | 1.54e-02 | 1.69e-02 | 1.25e-02 | 1.24e-02 | 1.69e-02 | 1.69e-02 | 1.69e-02 | 1.69e-02 | 7.83e-03 | 7.09e-03 | 5.14e-03 | 2.44e-02 |
| va1_31nodes_5cap | 31 | 5 | 169911 | 2.88e-03 | 2.16e-02 | 2.83e-02 | 2.23e-02 | 2.25e-02 | 2.83e-02 | 2.83e-02 | 2.83e-02 | 2.83e-02 | 1.46e-02 | 1.45e-02 | 1.13e-02 | 6.97e-02 |
| anytown_22nodes_7cap | 22 | 7 | 170544 | 7.22e-04 | 1.88e-02 | 2.87e-02 | 3.39e-03 | 3.45e-03 | 2.87e-02 | 2.86e-02 | 2.87e-02 | 2.87e-02 | 5.06e-03 | 4.53e-03 | 3.46e-03 | 3.75e-02 |

## Gate comparisons, pipe mixer (17 instances with at least 500 states)

Left out: wdn_test_18nodes_3cap, wdn_test_18nodes_6cap, whose pipe graph is disconnected, so the pipe mixer conserves the sensors in each component and the levels of different sectors cross exactly (gaps of 1e-9 to 1e-7, the search's resolution, for every cost).

Geometric mean of gap ratios across instances (paired Wilcoxon signed-rank test on log ratios).

| ratio | value |
|---|---|
| binned a=1 / exact a=1 (binning) | 0.79 (median 0.99, 0.08 to 1.08; above 1 on 6/17, p = 0.1) |
| samc7 a=1 / exact a=1 (binning + Monte Carlo) | 0.80 (median 0.99, 0.07 to 1.09; above 1 on 6/17, p = 0.3) |
| exact a=1 / standard | 5.17 (median 4.23, 0.75 to 1367.01; above 1 on 16/17, p = 3e-05) |
| samc7 a=1 / standard | 4.13 (median 4.34, 0.80 to 102.18; above 1 on 16/17, p = 3e-05) |
| exact a=1 / best control | 0.77 (median 0.93, 0.13 to 1.81; above 1 on 6/17, p = 0.1) |
| samc7 a=1 / best control | 0.62 (median 0.90, 0.01 to 1.93; above 1 on 6/17, p = 0.1) |
| tail5 a=1 / exact a=1 (binning with an exact tail) | 1.00 (median 1.00, 0.94 to 1.06; above 1 on 11/17, p = 0.9) |
| samc7-tail5 a=1 / exact a=1 (SAMC with a census) | 1.00 (median 1.00, 0.94 to 1.06; above 1 on 10/17, p = 0.8) |
| samc7-tail5 a=1 / standard | 5.17 (median 4.33, 0.80 to 1286.42; above 1 on 16/17, p = 3e-05) |
| samc7-tail5 a=1 / best control | 0.77 (median 0.92, 0.12 to 1.93; above 1 on 6/17, p = 0.1) |
| tailK100 a=1 / exact a=1 | 1.00 (median 1.00, 0.99 to 1.00; above 1 on 8/17, p = 0.4) |
| tailK200 a=1 / exact a=1 | 1.00 (median 1.00, 0.99 to 1.00; above 1 on 6/17, p = 0.1) |
| samc7-tailK100 a=1 / exact a=1 | 1.00 (median 1.00, 0.99 to 1.01; above 1 on 7/17, p = 0.3) |
| samc7-tailK200 a=1 / exact a=1 | 1.00 (median 1.00, 0.99 to 1.01; above 1 on 6/17, p = 0.2) |
| samc7-tailK100 a=1 / std | 5.17 (median 4.23, 0.74 to 1368.89; above 1 on 16/17, p = 3e-05) |
| samc7-tailK100 a=1 / best control | 0.77 (median 0.92, 0.13 to 1.80; above 1 on 6/17, p = 0.1) |
| samc7-tailK200 a=1 / std | 5.17 (median 4.23, 0.74 to 1365.97; above 1 on 16/17, p = 3e-05) |
| samc7-tailK200 a=1 / best control | 0.77 (median 0.92, 0.13 to 1.80; above 1 on 6/17, p = 0.1) |
| trunc-linear d=10 / exact a=1 | 0.77 (median 0.95, 0.06 to 4.44; above 1 on 7/17, p = 0.3) |
| trunc-linear d=100 / exact a=1 | 0.59 (median 0.81, 0.01 to 2.71; above 1 on 6/17, p = 0.06) |
| trunc-linear d=1000 / exact a=1 | 0.61 (median 0.58, 0.31 to 1.14; above 1 on 1/9, p = 0.02) |
| trunc-linear d=10 / best control | 0.59 (median 0.82, 0.01 to 1.21; above 1 on 5/17, p = 0.02) |
| trunc-linear d=100 / best control | 0.45 (median 0.60, 0.00 to 1.53; above 1 on 4/17, p = 0.006) |
| trunc-linear d=1000 / best control | 0.49 (median 0.48, 0.18 to 1.07; above 1 on 1/9, p = 0.008) |
| trunc-linear d=10 / standard | 3.97 (median 4.31, 0.19 to 84.34; above 1 on 16/17, p = 0.0008) |
| trunc-linear d=100 / standard | 3.04 (median 3.44, 0.05 to 13.34; above 1 on 16/17, p = 0.003) |
| trunc-linear d=1000 / standard | 2.35 (median 2.65, 0.36 to 4.75; above 1 on 8/9, p = 0.05) |
| trunc-flat d=10 (gap above the band) / exact a=1 | 2.47 (median 1.55, 0.29 to 43.57; above 1 on 11/17, p = 0.04) |
| trunc-flat d=100 (gap above the band) / exact a=1 | 1.80 (median 1.37, 0.39 to 25.12; above 1 on 8/12, p = 0.2) |

Interior minimum (smallest strict local minimum of the 41-point profile; instances where both variants have one) and final gap f_(2) - f_(1), pipe mixer:

| ratio | interior minimum | final gap |
|---|---|---|
| binned a=1 / exact a=1 (binning) | 0.89 (median 0.99, 0.34 to 1.55; above 1 on 7/17, p = 0.2) | 0.45 (median 0.62, 0.05 to 0.92; above 1 on 0/17, p = 2e-05) |
| samc7 a=1 / exact a=1 (binning + Monte Carlo) | 0.87 (median 0.99, 0.22 to 1.48; above 1 on 7/17, p = 0.2) | 0.46 (median 0.63, 0.06 to 0.92; above 1 on 0/17, p = 2e-05) |
| exact a=1 / standard | 2.79 (median 2.35, 0.63 to 9.12; above 1 on 14/16, p = 0.0004) | 9.49 (median 7.79, 0.51 to 96.12; above 1 on 16/17, p = 3e-05) |
| samc7 a=1 / standard | 2.39 (median 2.32, 0.49 to 9.45; above 1 on 13/16, p = 0.002) | 4.32 (median 5.01, 0.38 to 26.79; above 1 on 15/17, p = 0.0003) |
| exact a=1 / best control | 0.74 (median 0.79, 0.19 to 1.27; above 1 on 5/17, p = 0.01) | 0.26 (median 0.26, 0.10 to 0.68; above 1 on 0/17, p = 2e-05) |
| samc7 a=1 / best control | 0.64 (median 0.82, 0.04 to 1.29; above 1 on 5/17, p = 0.02) | 0.12 (median 0.14, 0.02 to 0.57; above 1 on 0/17, p = 2e-05) |
| tail5 a=1 / exact a=1 (binning with an exact tail) | 0.99 (median 1.00, 0.76 to 1.16; above 1 on 12/17, p = 0.6) | 0.98 (median 1.00, 0.72 to 1.00; above 1 on 0/17, p = 0.2) |
| samc7-tail5 a=1 / exact a=1 (SAMC with a census) | 1.00 (median 1.00, 0.76 to 1.21; above 1 on 11/17, p = 0.5) | 0.98 (median 1.00, 0.73 to 1.00; above 1 on 2/17, p = 1) |
| samc7-tail5 a=1 / standard | 2.78 (median 2.33, 0.64 to 9.06; above 1 on 14/16, p = 0.0004) | 9.31 (median 7.79, 0.37 to 96.12; above 1 on 16/17, p = 5e-05) |
| samc7-tail5 a=1 / best control | 0.74 (median 0.79, 0.14 to 1.27; above 1 on 5/17, p = 0.01) | 0.25 (median 0.26, 0.07 to 0.68; above 1 on 0/17, p = 2e-05) |
| tailK100 a=1 / exact a=1 | 1.00 (median 1.00, 0.99 to 1.00; above 1 on 8/17, p = 0.6) | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 0/17, p = 0.3) |
| tailK200 a=1 / exact a=1 | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 8/17, p = 0.3) | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 0/17, p = 0.3) |
| samc7-tailK100 a=1 / exact a=1 | 1.00 (median 1.00, 0.99 to 1.01; above 1 on 7/17, p = 0.2) | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 3/17, p = 0.1) |
| samc7-tailK200 a=1 / exact a=1 | 1.00 (median 1.00, 0.98 to 1.01; above 1 on 6/17, p = 0.1) | 1.00 (median 1.00, 1.00 to 1.00; above 1 on 3/17, p = 0.1) |
| trunc-linear d=10 / exact a=1 | 0.93 (median 1.00, 0.33 to 2.29; above 1 on 8/17, p = 0.8) | 0.75 (median 1.05, 0.09 to 4.83; above 1 on 9/17, p = 0.4) |
| trunc-linear d=100 / exact a=1 | 0.90 (median 0.95, 0.36 to 2.49; above 1 on 8/17, p = 0.3) | 0.57 (median 0.72, 0.08 to 4.33; above 1 on 6/17, p = 0.07) |
| trunc-linear d=1000 / exact a=1 | 0.75 (median 0.80, 0.30 to 2.07; above 1 on 1/9, p = 0.1) | 0.40 (median 0.25, 0.06 to 3.34; above 1 on 3/9, p = 0.1) |

* binding (12 instances): samc7 / exact 0.78 (median 1.00, 0.07 to 1.09; above 1 on 5/12, p = 0.8); samc7 / standard 4.60 (median 4.47, 0.80 to 102.18; above 1 on 11/12, p = 0.001); samc7-tail5 / standard 5.92 (median 4.48, 0.80 to 1286.42; above 1 on 11/12, p = 0.001)
* slack or tied (5 instances): samc7 / exact 0.85 (median 0.95, 0.64 to 1.02; above 1 on 1/5); samc7 / standard 3.20 (median 2.23, 1.73 to 6.82; above 1 on 5/5); samc7-tail5 / standard 3.75 (median 3.02, 1.72 to 9.02; above 1 on 5/5)

Per instance (pipe mixer), minimum gap:

| instance | n | k | states | std | best control | exact a=1 | binned a=1 | samc7 a=1 | tail5 a=1 | samc7-tail5 a=1 | samc7-tailK100 a=1 | samc7-tailK200 a=1 | trunc-linear d=10 a=1 | trunc-linear d=100 a=1 | trunc-linear d=1000 a=1 | trunc-flat d=10 a=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_020nodes_seed0_3cap | 20 | 3 | 1140 | 8.65e-03 | 2.51e-02 | 2.04e-02 | 2.04e-02 | 2.04e-02 | 2.01e-02 | 2.01e-02 | 2.04e-02 | 2.04e-02 | 2.35e-02 | 1.95e-02 | - | 8.89e-02 |
| anytown_22nodes_3cap | 22 | 3 | 1540 | 5.16e-03 | 3.24e-02 | 3.37e-02 | 3.36e-02 | 3.35e-02 | 3.37e-02 | 3.37e-02 | 3.37e-02 | 3.37e-02 | 2.66e-02 | 1.77e-02 | - | 7.33e-02 |
| modified_nineteen_pipe_14nodes_7cap | 14 | 7 | 3432 | 2.53e-02 | 4.05e-02 | 4.45e-02 | 4.39e-02 | 4.39e-02 | 4.36e-02 | 4.36e-02 | 4.45e-02 | 4.44e-02 | 4.60e-02 | 4.49e-02 | - | 4.91e-02 |
| nineteen_pipe_14nodes_7cap | 14 | 7 | 3432 | 2.59e-03 | 3.28e-02 | 2.35e-02 | 1.67e-02 | 1.71e-02 | 2.34e-02 | 2.34e-02 | 2.35e-02 | 2.35e-02 | 2.56e-02 | 1.53e-02 | - | 2.24e-02 |
| syn_030nodes_seed4_3cap | 30 | 3 | 4060 | 8.83e-07 | 9.56e-03 | 1.21e-03 | 9.68e-05 | 9.02e-05 | 1.14e-03 | 1.14e-03 | 1.21e-03 | 1.21e-03 | 7.45e-05 | 1.18e-05 | - | 5.26e-02 |
| new_york_tunnel_20nodes_4cap | 20 | 4 | 4845 | 1.70e-02 | 2.94e-02 | 3.74e-02 | 3.80e-02 | 3.80e-02 | 3.74e-02 | 3.74e-02 | 3.73e-02 | 3.73e-02 | 3.55e-02 | 3.80e-02 | - | 3.61e-02 |
| syn_020nodes_seed4_4cap | 20 | 4 | 4845 | 1.34e-03 | 9.80e-03 | 6.17e-03 | 5.62e-03 | 6.59e-03 | 6.16e-03 | 6.20e-03 | 6.15e-03 | 6.17e-03 | 7.72e-03 | 5.93e-03 | - | 9.58e-03 |
| syn_020nodes_seed3_4cap | 20 | 4 | 4845 | 1.44e-02 | 2.45e-02 | 2.90e-02 | 3.01e-02 | 3.00e-02 | 2.93e-02 | 2.93e-02 | 2.90e-02 | 2.90e-02 | 2.93e-02 | 3.15e-02 | - | 2.13e-02 |
| syn_020nodes_seed2_5cap | 20 | 5 | 15504 | 4.08e-03 | 2.66e-02 | 3.09e-02 | 3.07e-02 | 3.06e-02 | 3.09e-02 | 3.09e-02 | 3.09e-02 | 3.09e-02 | 2.94e-02 | 2.50e-02 | 1.60e-02 | 1.35e-02 |
| jilin_28nodes_4cap | 28 | 4 | 20475 | 4.87e-03 | 3.59e-02 | 3.51e-02 | 3.29e-02 | 3.32e-02 | 3.51e-02 | 3.51e-02 | 3.51e-02 | 3.51e-02 | 2.61e-02 | 2.08e-02 | 1.29e-02 | 4.85e-02 |
| hanoi_32nodes_4cap | 32 | 4 | 35960 | 1.72e-04 | 3.84e-03 | 7.28e-04 | 7.83e-04 | 7.91e-04 | 7.39e-04 | 7.44e-04 | 7.27e-04 | 7.28e-04 | 3.23e-03 | 1.97e-03 | 6.96e-04 | 7.48e-03 |
| apulia_24nodes_5cap | 24 | 5 | 42504 | 2.45e-03 | 1.51e-02 | 1.14e-02 | 8.35e-03 | 8.07e-03 | 1.14e-02 | 1.14e-02 | 1.13e-02 | 1.14e-02 | 1.06e-02 | 9.13e-03 | 6.56e-03 | 7.15e-03 |
| balerma_447nodes_2cap | 447 | 2 | 99681 | 1.11e-03 | 4.58e-04 | 8.31e-04 | 8.83e-04 | 8.83e-04 | 8.83e-04 | 8.83e-04 | 8.23e-04 | 8.24e-04 | 2.10e-04 | 5.72e-05 | 3.95e-04 | 1.83e-02 |
| syn_030nodes_seed1_5cap | 30 | 5 | 142506 | 4.24e-04 | 1.88e-03 | 1.76e-03 | 1.84e-03 | 1.84e-03 | 1.76e-03 | 1.76e-03 | 1.76e-03 | 1.76e-03 | 2.14e-03 | 2.87e-03 | 2.02e-03 | 2.57e-02 |
| syn_030nodes_seed0_5cap | 30 | 5 | 142506 | 8.63e-03 | 2.19e-02 | 2.03e-02 | 1.96e-02 | 1.96e-02 | 2.01e-02 | 2.01e-02 | 2.02e-02 | 2.02e-02 | 2.02e-02 | 2.05e-02 | 1.99e-02 | 5.96e-03 |
| va1_31nodes_5cap | 31 | 5 | 169911 | 1.68e-03 | 1.83e-02 | 1.43e-02 | 1.03e-02 | 1.04e-02 | 1.43e-02 | 1.43e-02 | 1.43e-02 | 1.42e-02 | 6.71e-03 | 5.17e-03 | 4.36e-03 | 6.28e-02 |
| anytown_22nodes_7cap | 22 | 7 | 170544 | 2.07e-03 | 8.21e-03 | 6.21e-03 | 3.91e-03 | 3.95e-03 | 6.22e-03 | 6.24e-03 | 6.25e-03 | 6.25e-03 | 2.16e-03 | 4.97e-03 | 3.97e-03 | 3.79e-02 |

## Where the minimum gap sits

| variant | mixer | median s of the minimum | share with the minimum at s > 0.9 | share with no interior local minimum |
|---|---|---|---|---|
| std | complete | 0.910 | 53% | 27% |
| std | pipe | 0.806 | 32% | 10% |
| exact a=1 | complete | 0.561 | 0% | 0% |
| exact a=1 | pipe | 0.477 | 0% | 0% |
| binned a=1 | complete | 0.645 | 11% | 11% |
| binned a=1 | pipe | 0.481 | 16% | 0% |
| samc7 a=1 | complete | 0.649 | 11% | 8% |
| samc7 a=1 | pipe | 0.481 | 14% | 0% |
| tail5 a=1 | complete | 0.551 | 0% | 0% |
| tail5 a=1 | pipe | 0.461 | 0% | 0% |
| samc7-tail5 a=1 | complete | 0.551 | 0% | 0% |
| samc7-tail5 a=1 | pipe | 0.461 | 0% | 0% |
| samc7-tailK100 a=1 | complete | 0.551 | 0% | 0% |
| samc7-tailK100 a=1 | pipe | 0.461 | 0% | 0% |
| samc7-tailK200 a=1 | complete | 0.551 | 0% | 0% |
| samc7-tailK200 a=1 | pipe | 0.461 | 0% | 0% |
| trunc-linear d=10 a=1 | complete | 0.521 | 6% | 0% |
| trunc-linear d=10 a=1 | pipe | 0.457 | 5% | 0% |
| trunc-linear d=100 a=1 | complete | 0.684 | 6% | 0% |
| trunc-linear d=100 a=1 | pipe | 0.462 | 11% | 0% |
| trunc-linear d=1000 a=1 | complete | 0.786 | 22% | 0% |
| trunc-linear d=1000 a=1 | pipe | 0.502 | 30% | 0% |

## The robustness bound of Section 2.6 (Weyl)

|gap(estimate) - gap(exact)| <= 2 ||f-hat - f||_inf holds on 100.0% of 814 binned, SAMC and exact-tail searches (alpha = 1); the median deviation is 0.2% of the bound.

## Held-out instances (593,775 states; not used to choose TAIL_BINS or K)

Plain SAMC (B = 1e7, 40 runs): found the optimum in 100%; Monte Carlo error in v median 0.0043, total 0.0318.

Tail archive (stage 2 of the B = 1e7 runs; K fixed in advance):

| K | runs | equals the exact K lowest | holds every state below its top | median / min tail size | min entries per state (worst run) | max share entered once | chain matches the plain run |
|---|---|---|---|---|---|---|---|
| 100 | 10 | 100% | 100% | 100 / 100 | 181 | 0.00 | 100% |
| 200 | 10 | 100% | 100% | 200 / 200 | 115 | 0.00 | 100% |

Ratio to exact a=1, minimum gap (SAMC: median over seeds):

| instance | mixer | exact a=1 | std | best control | binned a=1 | samc7 a=1 | tail5 a=1 | tailK100 a=1 | tailK200 a=1 | samc7-tailK100 a=1 | samc7-tailK200 a=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_030nodes_seed2_6cap (binding) | complete | 1.799e-02 | 0.29 | 0.57 | 1.03 | 1.03 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| syn_030nodes_seed2_6cap (binding) | pipe | 7.119e-03 | 0.67 | 0.85 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |
| syn_030nodes_seed4_6cap (slack) | complete | 1.430e-02 | 0.17 | 0.59 | 0.61 | 0.63 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| syn_030nodes_seed4_6cap (slack) | pipe | 1.038e-02 | 0.24 | 0.76 | 1.05 | 1.05 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Ratio to exact a=1, interior minimum (SAMC: median over seeds):

| instance | mixer | exact a=1 | std | best control | binned a=1 | samc7 a=1 | tail5 a=1 | tailK100 a=1 | tailK200 a=1 | samc7-tailK100 a=1 | samc7-tailK200 a=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_030nodes_seed2_6cap (binding) | complete | 1.800e-02 | 0.29 | 0.60 | 1.03 | 1.03 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| syn_030nodes_seed2_6cap (binding) | pipe | 7.355e-03 | 0.65 | 0.98 | 1.02 | 1.02 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |
| syn_030nodes_seed4_6cap (slack) | complete | 1.451e-02 | 0.16 | 1.19 | 0.61 | 0.63 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| syn_030nodes_seed4_6cap (slack) | pipe | 1.040e-02 | 0.42 | 0.79 | 1.07 | 1.07 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Ratio to exact a=1, final gap (SAMC: median over seeds):

| instance | mixer | exact a=1 | std | best control | binned a=1 | samc7 a=1 | tail5 a=1 | tailK100 a=1 | tailK200 a=1 | samc7-tailK100 a=1 | samc7-tailK200 a=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_030nodes_seed2_6cap (binding) | complete | 5.214e-02 | 0.11 | 5.24 | 0.56 | 0.56 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| syn_030nodes_seed2_6cap (binding) | pipe | 5.214e-02 | 0.11 | 5.24 | 0.56 | 0.56 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| syn_030nodes_seed4_6cap (slack) | complete | 5.214e-02 | 0.05 | 4.32 | 0.26 | 0.27 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| syn_030nodes_seed4_6cap (slack) | pipe | 5.214e-02 | 0.05 | 4.32 | 0.26 | 0.27 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Seed spread of SAMC with the tail archive (ratio to exact a=1, minimum gap):

* syn_030nodes_seed2_6cap, complete, K = 100: 0.997 to 1.005 over 5 seeds
* syn_030nodes_seed2_6cap, complete, K = 200: 0.998 to 1.003 over 5 seeds
* syn_030nodes_seed2_6cap, pipe, K = 100: 0.999 to 1.000 over 5 seeds
* syn_030nodes_seed2_6cap, pipe, K = 200: 0.999 to 1.001 over 5 seeds
* syn_030nodes_seed4_6cap, complete, K = 100: 0.996 to 1.006 over 5 seeds
* syn_030nodes_seed4_6cap, complete, K = 200: 0.997 to 1.005 over 5 seeds
* syn_030nodes_seed4_6cap, pipe, K = 100: 0.999 to 1.001 over 5 seeds
* syn_030nodes_seed4_6cap, pipe, K = 200: 0.999 to 1.002 over 5 seeds

