# Extra checks (exploratory)
Source: ../res/results_coco_part02/results_coco.pkl; test scenes: 5000; number of seeds: {'q1': 5, 'q2': 5, 'd1': 5, 'd2': 5, 'ds': 5, 'seq': 5, 'q2c': 5}

## A. Spread between seeds (percentage points; scene-weighted mean of each seed)
| model | metric | mean | SD | min | max |
|---|---|---|---|---|---|
| DeepSets | cls5 | 81.47 | 0.08 | 81.37 | 81.57 |
| DeepSets | hit3 | 53.70 | 0.22 | 53.45 | 54.00 |
| DeepSets | j5 | 40.04 | 0.26 | 39.84 | 40.48 |
| Class-then-position Transformer | cls5 | 82.51 | 0.13 | 82.34 | 82.69 |
| Class-then-position Transformer | hit3 | 54.76 | 0.12 | 54.63 | 54.90 |
| Class-then-position Transformer | j5 | 41.61 | 0.16 | 41.39 | 41.81 |
| Queryless Transformer (single-task) | cls5 | 81.98 | 0.09 | 81.88 | 82.09 |
| Queryless Transformer (single-task) | hit3 | 54.75 | 0.26 | 54.38 | 55.00 |
| Queryless Transformer (single-task) | j5 | 41.21 | 0.15 | 40.97 | 41.36 |
| Queryless Transformer (two-task) | cls5 | 81.73 | 0.07 | 81.66 | 81.82 |
| Queryless Transformer (two-task) | hit3 | 52.75 | 0.29 | 52.46 | 53.13 |
| Queryless Transformer (two-task) | j5 | 39.72 | 0.07 | 39.62 | 39.78 |
| LMOD+ single-task | cls5 | 82.45 | 0.08 | 82.38 | 82.57 |
| LMOD+ single-task | hit3 | 58.22 | 0.24 | 57.85 | 58.41 |
| LMOD+ single-task | j5 | 42.95 | 0.24 | 42.73 | 43.33 |
| LMOD+ two-task | cls5 | 82.39 | 0.12 | 82.24 | 82.56 |
| LMOD+ two-task | hit3 | 57.77 | 0.09 | 57.62 | 57.84 |
| LMOD+ two-task | j5 | 42.59 | 0.13 | 42.42 | 42.76 |
| Class-only (two-task) | cls5 | 80.40 | 0.05 | 80.32 | 80.46 |
| Class-only (two-task) | hit3 | 40.48 | 0.09 | 40.38 | 40.58 |
| Class-only (two-task) | j5 | 28.89 | 0.14 | 28.69 | 29.03 |

## B. Sensitivity to the equivalence margin (six main tests, 99.17% Bonferroni intervals)
Rule for margin m: interval above 0 = better, inside ±m = practically equal, otherwise no difference detected. '(<m)' marks a difference smaller than m.
| test | metric | difference | interval | m=0.5 | m=1 | m=2 |
|---|---|---|---|---|---|---|
| what: q2 - Logistic regression | cls5 | +4.7 | [+4.1, +5.3] | better | better | better |
| where: q2 - Scene-aware position prior | hit3 | +10.7 | [+9.7, +11.7] | better | better | better |
| both: q2 - Best simple combination | j5 | +11.7 | [+10.8, +12.6] | better | better | better |
| queries: q1 - d1 | hit3 | +3.5 | [+2.7, +4.2] | better | better | better |
| what/where: q2 - q2c | cls5 | +2.0 | [+1.5, +2.5] | better | better | better |
| what/where: q2 - q2c | hit3 | +17.3 | [+16.2, +18.3] | better | better | better |

## C. Further comparisons (95% intervals, no correction for multiple comparisons)
| a | b | metric | difference | interval | result (m=1) |
|---|---|---|---|---|---|
| q2 | seq | j5 | +1.0 | [+0.6, +1.4] | better |
| q2 | seq | hit3 | +3.0 | [+2.5, +3.5] | better |
| q2 | seq | cls5 | -0.1 | [-0.4, +0.1] | practically equal |
| q2 | ds | j5 | +2.6 | [+2.1, +3.0] | better |
| q1 | d1 | cls5 | +0.5 | [+0.2, +0.7] | better (<m) |
| d2 | d1 | hit3 | -2.0 | [-2.5, -1.5] | worse |
| q2 | q1 | j5 | -0.4 | [-0.7, -0.0] | worse (<m) |