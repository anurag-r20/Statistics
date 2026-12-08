# Was log-rank held back by its training? (E3)

Both arms train on the same loss, the mean of f_1, so they differ only in the phase layer. Two checks:

1. The trained rows (Results/e3/train.jsonl, SPSA, mean loss): the TQA step dt the scan chose (and how often it sat
   at the top of the grid), the trained angle sizes sum |gamma_l| and sum |beta_l|, and how far training moved the
   angles from the TQA start.
2. A ceiling free of shot noise and of the 800-evaluation budget: L-BFGS-B on the exact loss from several starts
   (the best TQA step, the three best trained angles of each arm over seeds and trainers, and the other arm's best
   trained angles), on the smallest E3 instances. If log-rank's best exact loss and P_opt stay below the
   surrogate's, the gap is in the phase layer, not in the training.

## 1. Trained angles (SPSA, mean loss, all 14 instances, medians)

| arm | p | TQA dt (median) | dt at the grid top (50) | sum |gamma| (median) | sum |beta| | move from TQA start (relative) | P_opt at the TQA start | P_opt trained |
|---|---|---|---|---|---|---|---|---|
| logrank | 1 | 9.2 | 0% | 11.6 | 5.7 | 0.54 | 0.006 | 0.004 |
| logrank | 2 | 16.2 | 0% | 16.5 | 11.7 | 0.43 | 0.002 | 0.012 |
| logrank | 4 | 9.2 | 0% | 21.0 | 21.8 | 0.34 | 0.015 | 0.066 |
| logrank | 8 | 9.2 | 0% | 35.7 | 40.0 | 0.30 | 0.036 | 0.320 |
| q-all | 1 | 16.2 | 0% | 10.2 | 5.7 | 0.41 | 0.015 | 0.012 |
| q-all | 2 | 9.2 | 0% | 17.5 | 13.0 | 0.50 | 0.007 | 0.067 |
| q-all | 4 | 9.2 | 0% | 25.9 | 23.6 | 0.32 | 0.029 | 0.155 |
| q-all | 8 | 9.2 | 0% | 41.8 | 46.8 | 0.27 | 0.093 | 0.565 |
| q-pipe | 1 | 16.2 | 4% | 10.5 | 6.9 | 0.32 | 0.021 | 0.027 |
| q-pipe | 2 | 9.2 | 14% | 18.0 | 12.0 | 0.57 | 0.010 | 0.093 |
| q-pipe | 4 | 9.2 | 0% | 25.6 | 21.8 | 0.32 | 0.037 | 0.270 |
| q-pipe | 8 | 9.2 | 0% | 43.2 | 41.5 | 0.23 | 0.134 | 0.546 |
| sqrt | 1 | 9.2 | 0% | 8.7 | 4.9 | 0.41 | 0.004 | 0.007 |
| sqrt | 2 | 9.2 | 0% | 20.2 | 11.0 | 0.52 | 0.005 | 0.022 |
| sqrt | 4 | 16.2 | 0% | 27.9 | 24.5 | 0.31 | 0.009 | 0.038 |
| sqrt | 8 | 9.2 | 0% | 42.9 | 42.0 | 0.27 | 0.034 | 0.166 |
| std | 1 | 9.2 | 0% | 6.3 | 4.7 | 0.20 | 0.003 | 0.003 |
| std | 2 | 9.2 | 0% | 16.8 | 8.8 | 0.62 | 0.003 | 0.018 |
| std | 4 | 9.2 | 0% | 28.1 | 19.3 | 0.28 | 0.011 | 0.037 |
| std | 8 | 9.2 | 0% | 44.2 | 39.4 | 0.23 | 0.028 | 0.070 |

## 2. Exact-loss ceiling (L-BFGS-B, no shot noise, best of the starts)

Loss is the mean of the arm's training loss (f_1 for log-rank and the surrogate, the scaled cost for std, so std's loss is not comparable to the others'). Trained: the best of the 15 trained runs (5 seeds, 3 trainers).

| instance | p | arm | loss trained | loss ceiling | P_opt trained (best) | P_opt at the ceiling | best start |
|---|---|---|---|---|---|---|---|
| syn_020nodes_seed0_3cap | 4 | logrank | 0.2141 | 0.2046 | 0.370 | 0.399 | from_q-pipe |
| syn_020nodes_seed0_3cap | 8 | logrank | 0.0507 | 0.0429 | 0.740 | 0.770 | trained0 |
| syn_020nodes_seed0_3cap | 4 | q-pipe | 0.1880 | 0.1717 | 0.494 | 0.559 | from_logrank |
| syn_020nodes_seed0_3cap | 8 | q-pipe | 0.0467 | 0.0302 | 0.845 | 0.890 | trained0 |
| syn_020nodes_seed0_3cap | 4 | std | 0.0701 | 0.0633 | 0.240 | 0.273 | trained0 |
| syn_020nodes_seed0_3cap | 8 | std | 0.0469 | 0.0383 | 0.286 | 0.282 | from_q-pipe |
| wdn_anytown_22nodes_3cap | 4 | logrank | 0.3195 | 0.2919 | 0.149 | 0.189 | from_std |
| wdn_anytown_22nodes_3cap | 8 | logrank | 0.1751 | 0.1512 | 0.449 | 0.602 | trained1 |
| wdn_anytown_22nodes_3cap | 4 | q-pipe | 0.3219 | 0.3024 | 0.188 | 0.218 | from_std |
| wdn_anytown_22nodes_3cap | 8 | q-pipe | 0.1629 | 0.1191 | 0.446 | 0.739 | trained1 |
| wdn_anytown_22nodes_3cap | 4 | std | 0.0584 | 0.0577 | 0.040 | 0.041 | trained0 |
| wdn_anytown_22nodes_3cap | 8 | std | 0.0368 | 0.0294 | 0.066 | 0.071 | from_q-pipe |
| wdn_test_18nodes_3cap | 4 | logrank | 0.3457 | 0.3348 | 0.082 | 0.101 | from_q-pipe |
| wdn_test_18nodes_3cap | 8 | logrank | 0.1422 | 0.1345 | 0.563 | 0.628 | trained1 |
| wdn_test_18nodes_3cap | 4 | q-pipe | 0.2344 | 0.2140 | 0.256 | 0.323 | from_logrank |
| wdn_test_18nodes_3cap | 8 | q-pipe | 0.0991 | 0.0679 | 0.605 | 0.742 | trained0 |
| wdn_test_18nodes_3cap | 4 | std | 0.0438 | 0.0334 | 0.021 | 0.028 | from_q-pipe |
| wdn_test_18nodes_3cap | 8 | std | 0.0342 | 0.0242 | 0.040 | 0.039 | from_q-pipe |

