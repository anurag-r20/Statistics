# Holm-adjusted p-values (one family per experiment)

Raw p: Wilcoxon signed-rank test on log ratios paired over instances, from the experiment's summary. Holm: step-down adjustment within the family.

## E2 (22 comparisons; 9 below 0.05 after adjustment)

| comparison | raw p | Holm p |
|---|---|---|
| complete: exact a=1 / standard | 8e-06 | 0.00018 |
| complete: exact a=1 / best control | 8e-06 | 0.00018 |
| complete: samc7 a=1 / exact a=1 (binning + Monte Carlo) | 0.0003 | 0.0042 |
| complete: samc7 a=1 / best control | 0.7 | 1 |
| complete: samc7-tailK100 a=1 / exact a=1 | 0.03 | 0.3 |
| complete: samc7-tailK100 a=1 / best control | 8e-06 | 0.00018 |
| complete: trunc-linear d=10 / exact a=1 | 4e-05 | 0.00064 |
| complete: trunc-linear d=100 / exact a=1 | 0.0001 | 0.0015 |
| complete: trunc-linear d=1000 / exact a=1 | 0.01 | 0.12 |
| complete: trunc-linear d=1000 / standard | 0.004 | 0.052 |
| complete: final gap, samc7 / exact | 8e-06 | 0.00018 |
| pipe: exact a=1 / standard | 3e-05 | 0.00051 |
| pipe: exact a=1 / best control | 0.1 | 0.7 |
| pipe: samc7 a=1 / exact a=1 (binning + Monte Carlo) | 0.3 | 1 |
| pipe: samc7 a=1 / best control | 0.1 | 0.7 |
| pipe: samc7-tailK100 a=1 / exact a=1 | 0.3 | 1 |
| pipe: samc7-tailK100 a=1 / best control | 0.1 | 0.7 |
| pipe: trunc-linear d=10 / exact a=1 | 0.3 | 1 |
| pipe: trunc-linear d=100 / exact a=1 | 0.06 | 0.48 |
| pipe: trunc-linear d=1000 / exact a=1 | 0.02 | 0.22 |
| pipe: trunc-linear d=1000 / standard | 0.05 | 0.45 |
| pipe: final gap, samc7 / exact | 2e-05 | 0.00036 |

## E3 (49 comparisons; 25 below 0.05 after adjustment)

| comparison | raw p | Holm p |
|---|---|---|
| surrogate pipe plain / exact gap | 0.00085 | 0.021 |
| surrogate pipe K100 / exact gap | 0.0067 | 0.14 |
| surrogate lasso plain / exact gap | 0.0052 | 0.11 |
| surrogate lasso K100 / exact gap | 0.81 | 1 |
| surrogate all plain / exact gap | 0.025 | 0.4 |
| surrogate all K100 / exact gap | 0.049 | 0.62 |
| surrogate pipe, tail / plain | 0.0085 | 0.16 |
| surrogate lasso, tail / plain | 0.00012 | 0.0052 |
| surrogate all, tail / plain | 0.00012 | 0.0052 |
| anneal logrank / std, T = 100 | 0.00012 | 0.0052 |
| anneal logrank / std, T = 1000 | 0.00037 | 0.01 |
| anneal sqrt / std, T = 100 | 0.00024 | 0.0074 |
| anneal sqrt / std, T = 1000 | 0.042 | 0.59 |
| anneal q-all / std, T = 100 | 0.00012 | 0.0052 |
| anneal q-all / std, T = 1000 | 0.00012 | 0.0052 |
| anneal q-pipe / std, T = 100 | 0.00012 | 0.0052 |
| anneal q-pipe / std, T = 1000 | 0.013 | 0.23 |
| anneal q-lasso / std, T = 100 | 0.00012 | 0.0052 |
| anneal q-lasso / std, T = 1000 | 0.00012 | 0.0052 |
| sgld / spsa, p = 1 | 0.56 | 1 |
| sgld / spsa, p = 2 | 0.053 | 0.62 |
| sgld / spsa, p = 4 | 0.14 | 1 |
| sgld / spsa, p = 8 | 0.048 | 0.62 |
| cobyla / spsa, p = 1 | 3.2e-05 | 0.0014 |
| cobyla / spsa, p = 2 | 6.5e-05 | 0.0029 |
| cobyla / spsa, p = 4 | 7.7e-12 | 3.7e-10 |
| cobyla / spsa, p = 8 | 3.6e-13 | 1.8e-11 |
| trained logrank / std, p = 1 | 0.76 | 1 |
| trained logrank / std, p = 2 | 0.025 | 0.4 |
| trained logrank / std, p = 4 | 0.76 | 1 |
| trained logrank / std, p = 8 | 0.0067 | 0.14 |
| trained q-all / std, p = 1 | 0.00061 | 0.016 |
| trained q-all / std, p = 2 | 0.22 | 1 |
| trained q-all / std, p = 4 | 0.00024 | 0.0074 |
| trained q-all / std, p = 8 | 0.00024 | 0.0074 |
| trained q-pipe / std, p = 1 | 0.00012 | 0.0052 |
| trained q-pipe / std, p = 2 | 0.0023 | 0.055 |
| trained q-pipe / std, p = 4 | 0.00012 | 0.0052 |
| trained q-pipe / std, p = 8 | 0.00012 | 0.0052 |
| trained sqrt / std, p = 1 | 0.00061 | 0.016 |
| trained sqrt / std, p = 2 | 0.9 | 1 |
| trained sqrt / std, p = 4 | 0.95 | 1 |
| trained sqrt / std, p = 8 | 0.091 | 0.91 |
| std, cvar0.1 / mean | 0.0029 | 0.067 |
| std, cvar0.25 / mean | 8.4e-08 | 3.9e-06 |
| logrank, cvar0.1 / mean | 0.013 | 0.23 |
| logrank, cvar0.25 / mean | 4.2e-06 | 0.00019 |
| q-pipe, cvar0.1 / mean | 0.0002 | 0.0064 |
| q-pipe, cvar0.25 / mean | 0.37 | 1 |

