# E1: the mechanism on mean-field models (experimental normalization, w = 1)

Minimum gap of H(s) = (1 - s) H_M + s f, with f in [0, 1] and mixer ground energy -1. Entries below 1e-7 are ceilings at the search's resolution in s (marked <=1e-7).

## pspin

| size | std | a=1 | a=0.5 | a=0.3 |
|---|---|---|---|---|
| 32 | 4.23e-03 | 2.07e-02 | 3.61e-02 | 3.24e-02 |
| 64 | 2.46e-04 | 8.59e-03 | 1.85e-02 | 1.65e-02 |
| 128 | 7.52e-07 | 3.58e-03 | 9.40e-03 | 8.37e-03 |
| 256 | <=1e-7 | 1.49e-03 | 4.75e-03 | 4.23e-03 |
| 512 | <=1e-7 | 6.24e-04 | 2.39e-03 | 2.12e-03 |
| 1024 | <=1e-7 | 2.61e-04 | 1.20e-03 | 1.07e-03 |
| 2048 | <=1e-7 | 1.10e-04 | 6.02e-04 | 5.34e-04 |
| 4096 | <=1e-7 | 4.60e-05 | 3.01e-04 | 2.67e-04 |

## planted-n/4

| size | std | a=1 | a=0.5 | a=0.3 |
|---|---|---|---|---|
| 32 | 1.00e-02 | 1.17e-02 | 2.82e-02 | 2.55e-02 |
| 64 | 5.40e-04 | 3.99e-04 | 8.95e-03 | 8.96e-03 |
| 128 | 1.30e-06 | 1.54e-07 | 1.80e-03 | 2.51e-03 |
| 256 | <=1e-7 | <=1e-7 | 5.66e-05 | 3.11e-04 |
| 512 | <=1e-7 | <=1e-7 | <=1e-7 | 1.93e-06 |
| 1024 | <=1e-7 | <=1e-7 | <=1e-7 | <=1e-7 |
| 2048 | <=1e-7 | <=1e-7 | <=1e-7 | <=1e-7 |
| 4096 | <=1e-7 | <=1e-7 | <=1e-7 | <=1e-7 |

## planted-n/2

| size | std | a=1 | a=0.5 | a=0.3 |
|---|---|---|---|---|
| 32 | 1.89e-02 | 6.46e-03 | 2.10e-02 | 1.93e-02 |
| 64 | 6.73e-03 | 9.50e-05 | 6.17e-03 | 6.49e-03 |
| 128 | 2.40e-03 | <=1e-7 | 9.23e-04 | 1.59e-03 |
| 256 | 8.52e-04 | <=1e-7 | 1.04e-05 | 1.10e-04 |
| 512 | 3.03e-04 | <=1e-7 | <=1e-7 | 1.61e-07 |
| 1024 | 1.08e-04 | <=1e-7 | <=1e-7 | <=1e-7 |
| 2048 | 3.82e-05 | <=1e-7 | <=1e-7 | <=1e-7 |
| 4096 | 1.35e-05 | <=1e-7 | <=1e-7 | <=1e-7 |

## alpha = 1 on the p-spin model: where the minimum gap sits

| N | s_min | s* |
|---|---|---|
| 32 | 0.4166 | 0.4094 |
| 64 | 0.4152 | 0.4094 |
| 128 | 0.4137 | 0.4094 |
| 256 | 0.4125 | 0.4094 |
| 512 | 0.4115 | 0.4094 |
| 1024 | 0.4108 | 0.4094 |
| 2048 | 0.4103 | 0.4094 |
| 4096 | 0.4099 | 0.4094 |

## Design rule, classical path and the quantum gap

| model | transform | s_loc | s_cross | rule says continuous | classical jump (barrier) | gap scaling (largest sizes) |
|---|---|---|---|---|---|---|
| pspin | std | 1.000 | 0.667 | False | yes at s = 0.606 (1.5e-02) | exponential (exp rate 0.09, power 6.23) |
| pspin | a=1 | 0.409 | 0.500 | True | no | power law (exp rate 0.000679, power 1.25) |
| pspin | a=0.5 | 0.000 | 0.500 | True | no | power law (exp rate 0.00054, power 0.996) |
| pspin | a=0.3 | 0.000 | 0.500 | True | no | power law (exp rate 0.00054, power 0.997) |
| planted-n/4 | std | 0.760 | 0.504 | False | yes at s = 0.506 (3.0e-02) | exponential (exp rate 0.0934, power 6.45) |
| planted-n/4 | a=1 | 0.600 | 0.500 | False | yes at s = 0.500 (5.6e-02) | exponential (exp rate 0.118, power 8.11) |
| planted-n/4 | a=0.5 | 0.000 | 0.500 | True | yes at s = 0.574 (9.6e-03) | exponential (exp rate 0.0273, power 2.92) |
| planted-n/4 | a=0.3 | 0.000 | 0.500 | True | yes at s = 0.674 (4.7e-03) | exponential (exp rate 0.0187, power 3.96) |
| planted-n/2 | std | 0.727 | 0.533 | False | no | power law (exp rate 0.00081, power 1.5) |
| planted-n/2 | a=1 | 0.581 | 0.500 | False | yes at s = 0.500 (5.4e-02) | unresolved (exp rate nan, power nan) |
| planted-n/2 | a=0.5 | 0.000 | 0.500 | True | yes at s = 0.576 (9.7e-03) | exponential (exp rate 0.0337, power 3.57) |
| planted-n/2 | a=0.3 | 0.000 | 0.500 | True | yes at s = 0.676 (4.8e-03) | exponential (exp rate 0.0237, power 4.97) |
