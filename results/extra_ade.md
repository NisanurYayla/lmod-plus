# Extra checks (exploratory)
Source: ../res/results_ade_part01/results_ade.pkl; test scenes: 1500; number of seeds: {'q1': 5, 'q2': 5, 'd1': 5, 'd2': 5, 'ds': 5, 'seq': 5, 'q2c': 5}

## A. Spread between seeds (percentage points; scene-weighted mean of each seed)
| model | metric | mean | SD | min | max |
|---|---|---|---|---|---|
| DeepSets | cls5 | 67.30 | 0.22 | 67.08 | 67.57 |
| DeepSets | hit3 | 44.12 | 0.52 | 43.53 | 44.91 |
| DeepSets | j5 | 25.26 | 0.43 | 24.89 | 25.80 |
| Class-then-position Transformer | cls5 | 70.34 | 0.24 | 69.94 | 70.57 |
| Class-then-position Transformer | hit3 | 46.24 | 0.59 | 45.22 | 46.64 |
| Class-then-position Transformer | j5 | 27.34 | 0.29 | 27.07 | 27.82 |
| Queryless Transformer (single-task) | cls5 | 69.80 | 0.31 | 69.48 | 70.19 |
| Queryless Transformer (single-task) | hit3 | 46.50 | 0.50 | 45.88 | 47.03 |
| Queryless Transformer (single-task) | j5 | 26.86 | 0.18 | 26.59 | 27.04 |
| Queryless Transformer (two-task) | cls5 | 70.02 | 0.31 | 69.68 | 70.33 |
| Queryless Transformer (two-task) | hit3 | 45.45 | 0.38 | 45.22 | 46.11 |
| Queryless Transformer (two-task) | j5 | 27.17 | 0.23 | 26.97 | 27.44 |
| LMOD+ single-task | cls5 | 72.16 | 0.17 | 71.95 | 72.31 |
| LMOD+ single-task | hit3 | 56.03 | 0.63 | 54.97 | 56.65 |
| LMOD+ single-task | j5 | 33.53 | 0.31 | 33.24 | 34.06 |
| LMOD+ two-task | cls5 | 72.47 | 0.26 | 72.10 | 72.73 |
| LMOD+ two-task | hit3 | 56.62 | 0.49 | 55.96 | 57.32 |
| LMOD+ two-task | j5 | 33.61 | 0.32 | 33.27 | 33.95 |
| Class-only (two-task) | cls5 | 72.04 | 0.23 | 71.80 | 72.34 |
| Class-only (two-task) | hit3 | 36.56 | 0.09 | 36.46 | 36.69 |
| Class-only (two-task) | j5 | 20.87 | 0.20 | 20.67 | 21.14 |

## B. Sensitivity to the equivalence margin (six main tests, 99.17% Bonferroni intervals)
Rule for margin m: interval above 0 = better, inside ±m = practically equal, otherwise no difference detected. '(<m)' marks a difference smaller than m.
| test | metric | difference | interval | m=0.5 | m=1 | m=2 |
|---|---|---|---|---|---|---|
| what: q2 - Logistic regression | cls5 | +4.6 | [+3.5, +5.7] | better | better | better |
| where: q2 - Scene-aware position prior | hit3 | +11.5 | [+9.8, +13.1] | better | better | better |
| both: q2 - Best simple combination | j5 | +9.0 | [+7.7, +10.5] | better | better | better |
| queries: q1 - d1 | hit3 | +9.5 | [+8.0, +11.0] | better | better | better |
| what/where: q2 - q2c | cls5 | +0.4 | [-0.3, +1.2] | no difference detected | no difference detected | practically equal |
| what/where: q2 - q2c | hit3 | +20.1 | [+18.2, +21.9] | better | better | better |

## C. Further comparisons (95% intervals, no correction for multiple comparisons)
| a | b | metric | difference | interval | result (m=1) |
|---|---|---|---|---|---|
| q2 | seq | j5 | +6.3 | [+5.5, +7.0] | better |
| q2 | seq | hit3 | +10.4 | [+9.3, +11.5] | better |
| q2 | seq | cls5 | +2.1 | [+1.6, +2.7] | better |
| q2 | ds | j5 | +8.3 | [+7.4, +9.3] | better |
| q1 | d1 | cls5 | +2.4 | [+1.8, +2.9] | better |
| d2 | d1 | hit3 | -1.1 | [-1.9, -0.2] | worse |
| q2 | q1 | j5 | +0.1 | [-0.5, +0.6] | practically equal |