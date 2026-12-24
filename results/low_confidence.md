# Low-confidence detections (COCO val2017, YOLOv8m, exploratory)

Images and seeds are drawn together. Decision rule (q2 against another method, in this order): interval above 0 = better ('by less than 1 point' if the upper bound is below 1 point); below 0 = worse; contains 0 and lies within ±1 point = practically equal; otherwise no difference detected. 95% intervals without correction.

## 0. Counts

| Item | Value |
|---|---|
| images | 2748 |
| missed objects | 10031 |
| candidates (repeated ones dropped) | 32389 |
| dropped repetitions | 5492 |
| candidates per image, mean / median | 11.8 / 7 |
| images without a candidate | 132 |
| candidate of the right class | 7937 (79.1%) |
| candidate of the right class in the right cell | 5997 (59.8%) |
| candidate of the right class, IoU >= 0.5 | 4061 (40.5%) |
| no candidate of the right class | 2094 (20.9%) |
| candidate with IoU >= 0.5 among misses without a trace | 2066 (38.6%) |

## All misses (10031 objects)

| Method | Class Top-5 | Hit@3 | Joint Top-5 |
|---|---|---|---|
| Low-confidence detections | 69.7 [68.3, 71.1] | 54.6 [53.4, 55.9] | 44.5 [43.1, 45.9] |
|   same, repeated detections kept | 72.0 [70.6, 73.4] | 56.5 [55.3, 57.7] | 45.9 [44.4, 47.3] |
|   same, no credit for ties | 68.8 [67.3, 70.2] | 49.1 [47.7, 50.5] | 44.5 [43.0, 45.9] |
| LMOD+ | 72.0 [70.6, 73.3] | 48.3 [47.0, 49.7] | 27.1 [25.8, 28.4] |
| Best simple combination | 69.4 [67.9, 70.7] | 40.8 [39.4, 42.2] | 21.2 [19.9, 22.5] |
| Detections + LMOD+ (reordered) | 80.3 [79.0, 81.4] | 66.5 [65.2, 67.8] | 48.4 [47.0, 49.8] |
| Detections + best simple (reordered) | 79.8 [78.6, 81.0] | 64.7 [63.3, 66.0] | 47.4 [45.9, 48.8] |
| Detections, rest filled by LMOD+ | 79.9 [78.6, 81.0] | 66.5 [65.2, 67.8] | 48.8 [47.3, 50.2] |
| Detections, rest filled by best simple | 79.6 [78.3, 80.8] | 64.5 [63.2, 65.8] | 47.9 [46.5, 49.4] |

## No trace left (threshold 0.25) (5350 objects)

| Method | Class Top-5 | Hit@3 | Joint Top-5 |
|---|---|---|---|
| Low-confidence detections | 68.5 [66.8, 70.2] | 53.9 [52.3, 55.6] | 41.1 [39.3, 42.9] |
|   same, repeated detections kept | 69.1 [67.3, 70.8] | 53.3 [51.6, 54.9] | 39.1 [37.2, 40.9] |
|   same, no credit for ties | 67.7 [65.9, 69.5] | 48.4 [46.5, 50.2] | 41.1 [39.3, 42.9] |
| LMOD+ | 62.6 [60.7, 64.4] | 33.4 [31.9, 35.1] | 10.3 [9.1, 11.5] |
| Best simple combination | 59.0 [57.1, 60.8] | 30.6 [28.9, 32.3] | 8.8 [7.7, 10.0] |
| Detections + LMOD+ (reordered) | 75.4 [73.7, 77.0] | 59.7 [58.0, 61.4] | 37.8 [36.0, 39.6] |
| Detections + best simple (reordered) | 74.8 [73.2, 76.5] | 59.5 [57.7, 61.3] | 38.2 [36.5, 40.1] |
| Detections, rest filled by LMOD+ | 75.7 [74.0, 77.3] | 61.7 [59.9, 63.3] | 42.4 [40.6, 44.2] |
| Detections, rest filled by best simple | 75.6 [74.0, 77.2] | 60.3 [58.5, 62.0] | 42.0 [40.2, 43.8] |

## Small (4625 objects)

| Method | Class Top-5 | Hit@3 | Joint Top-5 |
|---|---|---|---|
| Low-confidence detections | 75.5 [73.7, 77.3] | 59.3 [57.5, 61.2] | 47.3 [45.2, 49.3] |
|   same, repeated detections kept | 77.3 [75.5, 79.1] | 60.7 [58.9, 62.5] | 48.1 [46.0, 50.1] |
|   same, no credit for ties | 74.9 [72.9, 76.7] | 54.9 [52.8, 56.9] | 47.2 [45.2, 49.3] |
| LMOD+ | 76.2 [74.3, 77.9] | 55.3 [53.4, 57.3] | 33.8 [31.9, 35.7] |
| Best simple combination | 73.6 [71.6, 75.4] | 44.0 [41.9, 46.1] | 24.8 [22.9, 26.7] |
| Detections + LMOD+ (reordered) | 83.7 [82.1, 85.2] | 71.5 [69.7, 73.3] | 52.3 [50.3, 54.4] |
| Detections + best simple (reordered) | 83.2 [81.6, 84.7] | 68.5 [66.6, 70.3] | 50.6 [48.6, 52.7] |
| Detections, rest filled by LMOD+ | 83.4 [81.8, 84.9] | 71.2 [69.4, 73.0] | 51.1 [49.0, 53.1] |
| Detections, rest filled by best simple | 83.1 [81.5, 84.7] | 67.8 [65.9, 69.7] | 50.2 [48.1, 52.2] |

## Medium (4229 objects)

| Method | Class Top-5 | Hit@3 | Joint Top-5 |
|---|---|---|---|
| Low-confidence detections | 69.7 [67.9, 71.5] | 54.6 [52.9, 56.3] | 43.2 [41.3, 45.1] |
|   same, repeated detections kept | 71.6 [69.8, 73.4] | 56.5 [54.8, 58.1] | 43.7 [41.7, 45.6] |
|   same, no credit for ties | 69.0 [67.0, 70.8] | 49.2 [47.3, 51.2] | 43.2 [41.2, 45.1] |
| LMOD+ | 70.8 [68.9, 72.7] | 45.9 [44.0, 47.6] | 24.1 [22.5, 25.7] |
| Best simple combination | 67.3 [65.4, 69.2] | 36.3 [34.5, 38.2] | 17.3 [15.8, 18.9] |
| Detections + LMOD+ (reordered) | 78.7 [77.0, 80.3] | 65.2 [63.5, 67.0] | 44.9 [43.0, 46.8] |
| Detections + best simple (reordered) | 77.9 [76.2, 79.5] | 62.6 [60.7, 64.4] | 43.4 [41.5, 45.3] |
| Detections, rest filled by LMOD+ | 77.8 [76.1, 79.4] | 65.1 [63.3, 66.8] | 46.0 [44.1, 47.9] |
| Detections, rest filled by best simple | 77.2 [75.5, 78.9] | 62.4 [60.6, 64.2] | 44.8 [42.9, 46.7] |

## Large (1177 objects)

| Method | Class Top-5 | Hit@3 | Joint Top-5 |
|---|---|---|---|
| Low-confidence detections | 60.4 [57.3, 63.4] | 43.1 [40.5, 45.8] | 31.0 [28.2, 33.9] |
|   same, repeated detections kept | 62.8 [59.8, 65.8] | 45.3 [42.6, 47.9] | 33.1 [30.2, 36.0] |
|   same, no credit for ties | 59.2 [56.1, 62.4] | 35.7 [32.8, 38.7] | 31.0 [28.1, 33.9] |
| LMOD+ | 61.6 [58.5, 64.4] | 35.8 [33.1, 38.5] | 13.3 [11.3, 15.3] |
| Best simple combination | 60.4 [57.2, 63.5] | 41.8 [38.7, 44.9] | 17.2 [15.0, 19.6] |
| Detections + LMOD+ (reordered) | 71.1 [68.2, 73.9] | 53.5 [50.6, 56.5] | 32.9 [30.1, 35.9] |
| Detections + best simple (reordered) | 71.2 [68.3, 74.1] | 57.0 [54.0, 60.1] | 34.6 [31.7, 37.7] |
| Detections, rest filled by LMOD+ | 70.6 [67.8, 73.4] | 54.3 [51.3, 57.2] | 34.2 [31.3, 37.1] |
| Detections, rest filled by best simple | 70.4 [67.5, 73.3] | 57.2 [54.2, 60.2] | 35.3 [32.3, 38.3] |

## WITH an overlapping low-confidence candidate of the right class (4061 objects)

| Method | Class Top-5 | Hit@3 | Joint Top-5 |
|---|---|---|---|
| Low-confidence detections | 96.7 [96.1, 97.3] | 90.1 [89.0, 91.1] | 80.5 [79.0, 81.9] |
|   same, repeated detections kept | 96.4 [95.7, 97.1] | 89.0 [87.9, 90.1] | 77.9 [76.4, 79.4] |
|   same, no credit for ties | 96.7 [96.1, 97.3] | 89.8 [88.7, 90.9] | 80.5 [79.0, 81.9] |
| LMOD+ | 79.0 [77.4, 80.6] | 50.2 [48.4, 52.0] | 32.5 [30.6, 34.2] |
| Best simple combination | 76.3 [74.6, 78.0] | 41.3 [39.4, 43.3] | 25.2 [23.4, 27.0] |
| Detections + LMOD+ (reordered) | 96.6 [96.0, 97.2] | 90.4 [89.4, 91.4] | 78.6 [77.0, 80.0] |
| Detections + best simple (reordered) | 96.3 [95.6, 97.0] | 90.8 [89.7, 91.8] | 78.1 [76.5, 79.6] |
| Detections, rest filled by LMOD+ | 96.7 [96.1, 97.3] | 90.9 [89.8, 91.9] | 80.7 [79.2, 82.1] |
| Detections, rest filled by best simple | 96.7 [96.1, 97.3] | 90.9 [89.8, 91.9] | 80.8 [79.3, 82.3] |

## WITHOUT a low-confidence candidate of the right class (det gets only the credit for ties) (2094 objects)

| Method | Class Top-5 | Hit@3 | Joint Top-5 |
|---|---|---|---|
| Low-confidence detections | 2.6 [2.5, 2.8] | 15.0 [15.0, 15.0] | 0.1 [0.1, 0.1] |
|   same, repeated detections kept | 9.7 [8.4, 11.1] | 18.1 [17.3, 18.9] | 3.1 [2.3, 4.0] |
|   same, no credit for ties | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| LMOD+ | 45.7 [43.3, 48.2] | 44.2 [41.7, 46.5] | 8.7 [7.3, 10.1] |
| Best simple combination | 42.1 [39.6, 44.7] | 38.1 [35.6, 40.5] | 6.0 [4.8, 7.3] |
| Detections + LMOD+ (reordered) | 31.4 [29.0, 33.8] | 44.2 [41.7, 46.5] | 5.7 [4.6, 6.9] |
| Detections + best simple (reordered) | 30.1 [27.6, 32.4] | 38.1 [35.6, 40.5] | 4.1 [3.1, 5.2] |
| Detections, rest filled by LMOD+ | 31.4 [29.0, 33.8] | 44.2 [41.7, 46.5] | 5.7 [4.6, 6.9] |
| Detections, rest filled by best simple | 30.1 [27.6, 32.4] | 38.1 [35.6, 40.5] | 4.1 [3.1, 5.2] |

## Differences (points)

Difference = first - second; 'q2' in the decision rule stands for the first one. In each group, the first two rows are the main comparisons and the third is the control; the rest is descriptive.

| Difference | Group | Class Top-5 | Hit@3 | Joint Top-5 |
|---|---|---|---|---|
| LMOD+ - Low-confidence detections | all | +2.2 [+0.7, +3.7] better | -6.3 [-8.0, -4.5] worse | -17.4 [-19.1, -15.7] worse |
| Detections + LMOD+ (reordered) - Low-confidence detections | all | +10.5 [+9.5, +11.5] better | +11.9 [+10.9, +13.0] better | +3.9 [+3.0, +4.8] better |
| Detections + LMOD+ (reordered) - Detections + best simple (reordered) | all | +0.4 [-0.1, +1.0] practically equal | +1.9 [+0.9, +2.9] better | +1.0 [+0.4, +1.7] better |
| Detections + LMOD+ (reordered) - LMOD+ | all | +8.3 [+7.2, +9.3] better | +18.2 [+17.0, +19.4] better | +21.3 [+20.0, +22.6] better |
| Detections, rest filled by LMOD+ - Low-confidence detections | all | +10.1 [+9.1, +11.1] better | +11.9 [+10.9, +12.9] better | +4.2 [+3.6, +4.9] better |
| Detections, rest filled by LMOD+ - Detections, rest filled by best simple | all | +0.3 [-0.2, +0.8] practically equal | +2.0 [+1.1, +3.0] better | +0.8 [+0.3, +1.4] better |
| LMOD+ - Best simple combination | all | +2.6 [+1.7, +3.5] better | +7.5 [+6.0, +8.9] better | +5.9 [+4.7, +7.1] better |
| LMOD+ - same, repeated detections kept | all | -0.0 [-1.6, +1.4] no difference detected | -8.2 [-9.9, -6.4] worse | -18.8 [-20.4, -17.1] worse |
| LMOD+ - Low-confidence detections | strict | -5.9 [-7.9, -3.9] worse | -20.5 [-22.7, -18.3] worse | -30.8 [-32.8, -28.9] worse |
| Detections + LMOD+ (reordered) - Low-confidence detections | strict | +6.8 [+5.7, +8.0] better | +5.8 [+4.6, +7.0] better | -3.3 [-4.4, -2.2] worse |
| Detections + LMOD+ (reordered) - Detections + best simple (reordered) | strict | +0.6 [-0.2, +1.3] no difference detected | +0.2 [-1.0, +1.5] no difference detected | -0.4 [-1.3, +0.4] no difference detected |
| Detections + LMOD+ (reordered) - LMOD+ | strict | +12.8 [+11.2, +14.3] better | +26.3 [+24.7, +28.0] better | +27.5 [+25.8, +29.3] better |
| Detections, rest filled by LMOD+ - Low-confidence detections | strict | +7.1 [+6.1, +8.2] better | +7.7 [+6.7, +8.8] better | +1.3 [+0.9, +1.8] better |
| Detections, rest filled by LMOD+ - Detections, rest filled by best simple | strict | +0.1 [-0.6, +0.8] practically equal | +1.4 [+0.2, +2.5] better | +0.4 [+0.0, +0.8] better, by less than 1 point |
| LMOD+ - Best simple combination | strict | +3.6 [+2.5, +4.8] better | +2.9 [+1.1, +4.7] better | +1.4 [+0.4, +2.6] better |
| LMOD+ - same, repeated detections kept | strict | -6.5 [-8.4, -4.5] worse | -19.8 [-22.0, -17.7] worse | -28.8 [-30.7, -26.8] worse |
| LMOD+ - Low-confidence detections | large | +1.2 [-2.3, +4.7] no difference detected | -7.3 [-10.9, -3.7] worse | -17.7 [-21.0, -14.5] worse |
| Detections + LMOD+ (reordered) - Low-confidence detections | large | +10.7 [+8.7, +12.9] better | +10.4 [+8.2, +12.7] better | +1.9 [+0.1, +3.7] better |
| Detections + LMOD+ (reordered) - Detections + best simple (reordered) | large | -0.1 [-1.4, +1.2] no difference detected | -3.5 [-5.9, -1.2] worse | -1.7 [-3.1, -0.3] worse |
| Detections + LMOD+ (reordered) - LMOD+ | large | +9.5 [+6.9, +12.2] better | +17.7 [+15.2, +20.2] better | +19.6 [+16.8, +22.5] better |
| Detections, rest filled by LMOD+ - Low-confidence detections | large | +10.3 [+8.4, +12.2] better | +11.2 [+9.1, +13.3] better | +3.2 [+2.2, +4.4] better |
| Detections, rest filled by LMOD+ - Detections, rest filled by best simple | large | +0.3 [-0.8, +1.3] no difference detected | -2.9 [-5.1, -0.7] worse | -1.1 [-2.2, +0.0] no difference detected |
| LMOD+ - Best simple combination | large | +1.2 [-0.8, +3.2] no difference detected | -6.0 [-9.0, -3.1] worse | -3.9 [-6.0, -1.8] worse |
| LMOD+ - same, repeated detections kept | large | -1.2 [-4.5, +2.2] no difference detected | -9.5 [-13.2, -5.9] worse | -19.8 [-23.0, -16.6] worse |

## Large missed objects: the 12 most frequent classes (every object has equal weight, no intervals, descriptive)

| Class | Objects | Share % | Class Top-5 LMOD+ | simple | Hit@3 LMOD+ | simple | Joint LMOD+ | simple |
|---|---|---|---|---|---|---|---|---|
| dining table | 127 | 10.8 | 58.3 | 59.8 | 54.0 | 55.9 | 20.8 | 18.9 |
| person | 124 | 10.5 | 94.7 | 96.0 | 25.0 | 35.5 | 19.5 | 41.9 |
| chair | 103 | 8.8 | 66.0 | 61.2 | 28.3 | 36.6 | 7.8 | 6.8 |
| couch | 54 | 4.6 | 49.3 | 57.4 | 37.0 | 44.4 | 7.8 | 7.4 |
| bench | 42 | 3.6 | 34.3 | 38.1 | 24.3 | 21.4 | 2.9 | 4.8 |
| bed | 40 | 3.4 | 24.0 | 47.5 | 52.0 | 35.0 | 6.0 | 7.5 |
| bowl | 38 | 3.2 | 67.4 | 50.0 | 22.1 | 52.6 | 5.8 | 10.5 |
| truck | 31 | 2.6 | 54.2 | 58.1 | 31.6 | 41.9 | 0.0 | 0.0 |
| potted plant | 23 | 2.0 | 27.0 | 21.7 | 22.6 | 17.4 | 4.3 | 0.0 |
| cake | 22 | 1.9 | 50.0 | 50.0 | 30.0 | 36.4 | 7.3 | 4.5 |
| oven | 21 | 1.8 | 34.3 | 23.8 | 26.7 | 38.1 | 1.9 | 4.8 |
| car | 20 | 1.7 | 84.0 | 85.0 | 29.0 | 25.0 | 11.0 | 15.0 |
