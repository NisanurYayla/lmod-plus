# Real misses (COCO val2017, exploratory)

EXPLORATORY: not part of the six main tests; secondary set, 95% intervals without correction. The results are means over 5 training seeds.

Decision rule (q2 against another method, in this order): interval above 0 = better ('by less than 1 point' if the upper bound is below 1 point); below 0 = worse; contains 0 and lies within ±1 point = practically equal; otherwise no difference detected. 95% intervals without correction.

Main configuration, fixed in advance: detector yolov8m, confidence threshold 0.25, condition 'det'. Primary comparison: q2 - best simple method, j5 (section 3). The other detector and thresholds are sensitivity checks. Matching: same class, IoU >= 0.5; repetitions of the simulation 5. Bootstrap B = 5000.

## 1. Detector and case counts

| Detector | Threshold | Scenes | Objects | Found % | Found % (small/medium/large) | Precision (against the filtered annotations) % | Eligible images | Excluded: none missed / all missed / no detection | Missed objects | Misses with a trace % |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8m | 0.25 | 4345 | 32838 | 69.0 | 47.2 / 72.5 / 85.4 | 67.7 | 2748 | 1559 / 38 / 0 | 10031 | 46.7 |
| yolov8m | 0.5 | 4345 | 32838 | 56.0 | 29.0 / 58.6 / 79.2 | 84.1 | 3101 | 1168 / 76 / 0 | 14133 | 31.0 |
| yolov8n | 0.25 | 4345 | 32838 | 53.4 | 26.6 / 55.7 / 77.4 | 67.6 | 3253 | 975 / 117 / 0 | 14771 | 35.6 |
| yolov8n | 0.5 | 4345 | 32838 | 39.2 | 12.0 / 39.5 / 67.0 | 86.4 | 3404 | 635 / 306 / 0 | 18400 | 20.9 |

Eligible images have at least one missed object, one found object and one detection. Images in which everything was missed are left out. An object is missed if no detection of the same class has IoU >= 0.5 with it, so objects found with a wrong class or a poor box count as missed. The last column gives the share of misses with a trace: a detection of any class with IoU >= 0.3, or one of the same class centered in the same cell. Precision is specific to this protocol, because crowd regions and very small objects are not in the annotations used here.

## 2. Main configuration (yolov8m, threshold 0.25): models and conditions (%, mean [95% interval])

### Simulation (as many random objects)

| Model | j5 | hit3 | cls5 | mrr |
|---|---|---|---|---|
| q2 | 36.2 [35.1, 37.2] | 53.4 [52.4, 54.4] | 79.2 [78.3, 80.1] | 59.6 [58.6, 60.5] |
| q1 | 36.1 [35.1, 37.2] | 53.3 [52.3, 54.3] | 79.2 [78.3, 80.1] | 59.5 [58.6, 60.4] |
| seq | 33.2 [32.2, 34.2] | 48.7 [47.7, 49.6] | 78.6 [77.7, 79.5] | 58.7 [57.8, 59.6] |
| ds | 32.5 [31.5, 33.6] | 48.3 [47.4, 49.3] | 77.4 [76.5, 78.4] | 58.3 [57.3, 59.2] |
| d1 | 33.0 [31.9, 34.0] | 48.7 [47.8, 49.7] | 78.1 [77.1, 79.0] | 58.6 [57.6, 59.5] |
| d2 | 32.2 [31.2, 33.1] | 47.3 [46.4, 48.3] | 78.1 [77.2, 79.0] | 58.8 [57.9, 59.7] |
| Best simple combination | 28.3 [27.3, 29.3] | 44.4 [43.3, 45.4] | 75.9 [74.8, 76.9] | 56.5 [55.5, 57.5] |
| Frequency | 12.5 [11.8, 13.2] | 31.1 [30.2, 32.1] | 41.8 [40.6, 43.0] | 35.1 [34.1, 36.1] |
| Random | 0.3 [0.3, 0.3] | 15.0 [15.0, 15.0] | 6.2 [6.2, 6.2] | 2.5 [2.5, 2.5] |

### Simulation, similar size

| Model | j5 | hit3 | cls5 | mrr |
|---|---|---|---|---|
| q2 | 29.6 [28.4, 30.9] | 48.8 [47.6, 50.0] | 73.7 [72.4, 74.9] | 53.9 [52.7, 54.9] |
| q1 | 29.7 [28.5, 31.0] | 48.6 [47.3, 49.8] | 73.7 [72.4, 74.9] | 53.9 [52.7, 55.0] |
| seq | 27.1 [25.9, 28.3] | 44.5 [43.2, 45.8] | 73.3 [72.0, 74.5] | 53.3 [52.2, 54.4] |
| ds | 26.6 [25.4, 27.9] | 43.7 [42.5, 44.9] | 72.1 [70.8, 73.4] | 52.7 [51.6, 53.8] |
| d1 | 27.0 [25.8, 28.3] | 44.6 [43.4, 45.7] | 72.7 [71.4, 74.0] | 53.1 [51.9, 54.2] |
| d2 | 26.1 [24.9, 27.3] | 43.0 [41.8, 44.2] | 72.4 [71.1, 73.7] | 53.2 [52.0, 54.3] |
| Best simple combination | 21.3 [20.1, 22.4] | 39.4 [38.1, 40.6] | 69.9 [68.5, 71.2] | 50.2 [49.0, 51.3] |
| Frequency | 7.7 [7.0, 8.4] | 26.7 [25.5, 27.8] | 38.9 [37.5, 40.3] | 30.2 [29.1, 31.4] |
| Random | 0.3 [0.3, 0.3] | 15.0 [15.0, 15.0] | 6.2 [6.2, 6.2] | 2.5 [2.5, 2.5] |

### Real misses, clean context

| Model | j5 | hit3 | cls5 | mrr |
|---|---|---|---|---|
| q2 | 25.4 [24.1, 26.7] | 46.1 [44.7, 47.4] | 70.0 [68.6, 71.4] | 50.2 [49.0, 51.4] |
| q1 | 25.5 [24.2, 26.8] | 45.9 [44.5, 47.2] | 70.0 [68.6, 71.3] | 50.4 [49.2, 51.5] |
| seq | 23.6 [22.4, 24.9] | 42.9 [41.5, 44.3] | 69.8 [68.3, 71.2] | 49.9 [48.7, 51.1] |
| ds | 23.3 [22.0, 24.6] | 41.8 [40.5, 43.2] | 68.4 [67.0, 69.8] | 49.3 [48.1, 50.5] |
| d1 | 23.6 [22.3, 24.9] | 42.6 [41.3, 43.9] | 69.1 [67.7, 70.6] | 49.6 [48.4, 50.8] |
| d2 | 22.8 [21.6, 24.0] | 40.9 [39.6, 42.2] | 69.0 [67.5, 70.3] | 49.8 [48.6, 51.0] |
| Best simple combination | 18.7 [17.5, 19.9] | 38.2 [36.9, 39.6] | 66.0 [64.5, 67.4] | 46.8 [45.5, 48.0] |
| Frequency | 6.3 [5.6, 7.0] | 26.6 [25.3, 27.9] | 36.2 [34.7, 37.7] | 27.5 [26.4, 28.7] |
| Random | 0.3 [0.3, 0.3] | 15.0 [15.0, 15.0] | 6.2 [6.2, 6.2] | 2.5 [2.5, 2.5] |

### Real misses, detector output as context

| Model | j5 | hit3 | cls5 | mrr |
|---|---|---|---|---|
| q2 | 27.1 [25.8, 28.4] | 48.3 [47.0, 49.7] | 72.0 [70.6, 73.3] | 51.8 [50.5, 53.0] |
| q1 | 27.3 [26.0, 28.6] | 47.9 [46.4, 49.3] | 71.9 [70.5, 73.3] | 51.8 [50.6, 53.0] |
| seq | 25.6 [24.3, 26.9] | 45.3 [43.9, 46.7] | 72.0 [70.6, 73.3] | 51.5 [50.3, 52.6] |
| ds | 24.5 [23.2, 25.8] | 42.8 [41.5, 44.1] | 71.0 [69.6, 72.4] | 50.8 [49.5, 51.9] |
| d1 | 25.3 [24.0, 26.5] | 43.9 [42.6, 45.2] | 71.4 [69.9, 72.8] | 51.3 [50.1, 52.4] |
| d2 | 24.4 [23.1, 25.6] | 42.5 [41.2, 43.9] | 71.4 [70.0, 72.8] | 51.5 [50.2, 52.6] |
| Best simple combination | 21.2 [19.9, 22.5] | 40.8 [39.4, 42.2] | 69.4 [67.9, 70.7] | 49.4 [48.1, 50.6] |
| Frequency | 6.3 [5.6, 7.0] | 26.6 [25.3, 27.9] | 36.2 [34.7, 37.7] | 27.5 [26.4, 28.7] |
| Random | 0.3 [0.3, 0.3] | 15.0 [15.0, 15.0] | 6.2 [6.2, 6.2] | 2.5 [2.5, 2.5] |

## 3. Primary comparison and the advantage in each condition (q2 - best simple method; points [95% interval], decision)

Primary: j5, condition det. The other rows and metrics are descriptive.

| Metric | Simulation (as many random objects) | Simulation, similar size | Real misses, clean context | Real misses, detector output as context |
|---|---|---|---|---|
| j5 | +7.9 [+7.0, +8.8] better | +8.3 [+7.3, +9.4] better | +6.7 [+5.6, +7.9] better | +5.9 [+4.7, +7.1] better |
| hit3 | +9.1 [+8.1, +10.0] better | +9.4 [+8.2, +10.6] better | +7.9 [+6.4, +9.3] better | +7.5 [+6.0, +8.9] better |
| cls5 | +3.3 [+2.8, +3.9] better | +3.8 [+3.0, +4.6] better | +4.0 [+3.1, +4.9] better | +2.6 [+1.7, +3.5] better |

Change in the advantage: (q2 - best simple) on real misses (det) minus the same difference in the simulation with similar size. Below zero, the advantage is smaller on real misses.

| Metric | Change (det - sim_sm) [95% interval] | Interval |
|---|---|---|
| j5 | -2.5 [-3.5, -1.4] | excludes 0 |
| hit3 | -1.9 [-3.2, -0.6] | excludes 0 |
| cls5 | -1.2 [-2.1, -0.3] | excludes 0 |

## 4. Differences between conditions for the same model (points [95% interval]; against the simulation with similar size, descriptive)

| Model | Metric | Clean context - sim_sm | Detector output - sim_sm | Detector output - clean context |
|---|---|---|---|---|
| q2 | j5 | -4.2 [-4.9, -3.6] excludes 0 | -2.5 [-3.5, -1.5] excludes 0 | +1.7 [+0.9, +2.5] excludes 0 |
| q2 | hit3 | -2.7 [-3.4, -2.0] excludes 0 | -0.4 [-1.5, +0.6] contains 0 | +2.2 [+1.4, +3.1] excludes 0 |
| q2 | cls5 | -3.7 [-4.3, -3.0] excludes 0 | -1.7 [-2.6, -0.8] excludes 0 | +2.0 [+1.1, +2.8] excludes 0 |
| Best simple combination | j5 | -2.6 [-3.2, -2.0] excludes 0 | -0.1 [-1.0, +0.8] contains 0 | +2.5 [+1.8, +3.2] excludes 0 |
| Best simple combination | hit3 | -1.1 [-1.9, -0.4] excludes 0 | +1.5 [+0.4, +2.6] excludes 0 | +2.6 [+1.7, +3.5] excludes 0 |
| Best simple combination | cls5 | -3.9 [-4.5, -3.2] excludes 0 | -0.5 [-1.5, +0.5] contains 0 | +3.3 [+2.5, +4.2] excludes 0 |
| seq | j5 | -3.5 [-4.1, -2.8] excludes 0 | -1.5 [-2.4, -0.5] excludes 0 | +2.0 [+1.2, +2.8] excludes 0 |
| seq | hit3 | -1.6 [-2.3, -0.9] excludes 0 | +0.8 [-0.2, +1.9] contains 0 | +2.4 [+1.5, +3.4] excludes 0 |
| seq | cls5 | -3.5 [-4.2, -2.9] excludes 0 | -1.3 [-2.2, -0.3] excludes 0 | +2.2 [+1.4, +3.0] excludes 0 |
| d1 | j5 | -3.4 [-4.1, -2.8] excludes 0 | -1.8 [-2.7, -0.9] excludes 0 | +1.6 [+0.9, +2.4] excludes 0 |
| d1 | hit3 | -2.0 [-2.6, -1.3] excludes 0 | -0.6 [-1.7, +0.4] contains 0 | +1.3 [+0.4, +2.2] excludes 0 |
| d1 | cls5 | -3.6 [-4.3, -2.9] excludes 0 | -1.4 [-2.3, -0.5] excludes 0 | +2.2 [+1.4, +3.0] excludes 0 |

These differences are descriptive. The missed and the simulated objects are matched by size only, and the visible context changes as well: found objects only in the clean condition, false alarms and shifted boxes in the detector condition. With the detector output, a miss with a trace can leave the target or a close copy visible, so see also the strict row in section 6.

## 5. q2 against the other methods, real misses (detector output as context)

| q2 against | Metric | Difference [95% interval], decision |
|---|---|---|
| Best simple combination | j5 | +5.9 [+4.7, +7.1] better |
| Best simple combination | hit3 | +7.5 [+6.0, +8.9] better |
| Best simple combination | cls5 | +2.6 [+1.7, +3.5] better |
| seq | j5 | +1.5 [+0.7, +2.3] better |
| seq | hit3 | +3.0 [+1.8, +4.2] better |
| seq | cls5 | -0.0 [-0.5, +0.5] practically equal |
| ds | j5 | +2.6 [+1.7, +3.5] better |
| ds | hit3 | +5.6 [+4.4, +6.8] better |
| ds | cls5 | +1.0 [+0.3, +1.6] better |
| d1 | j5 | +1.8 [+1.0, +2.7] better |
| d1 | hit3 | +4.4 [+3.3, +5.6] better |
| d1 | cls5 | +0.6 [+0.0, +1.2] better |
| q1 | j5 | -0.2 [-0.8, +0.4] practically equal |
| q1 | hit3 | +0.5 [-0.4, +1.4] no difference detected |
| q1 | cls5 | +0.0 [-0.4, +0.5] practically equal |

## 6. Subsets (condition det; q2 and the best simple method; %)

strict: real misses without a trace (no box with IoU >= 0.3 and no box of the same class in the same cell). m1 / m2p: one, or at least two, misses in the image. The size groups follow the share of the image area (small < 0.4%, medium 0.4% to 6.3%, large > 6.3%) and are not the COCO definitions. Groups with fewer than 30 images get no interval. The simulation with similar size (sim_sm) is given for comparison.

| Subset | Condition | q2 j5 | q2 hit3 | Best simple j5 | Best simple hit3 | q2 - best simple (j5) |
|---|---|---|---|---|---|---|
| strict | Real misses, detector output as context | 10.3 [9.1, 11.5] | 33.4 [31.9, 35.1] | 8.8 [7.7, 10.0] | 30.6 [28.9, 32.3] | +1.4 [+0.4, +2.6] better |
| m1 | Real misses, detector output as context | 28.6 [25.7, 31.5] | 49.1 [46.1, 52.2] | 22.3 [19.5, 25.1] | 42.8 [39.6, 46.1] | +6.3 [+3.6, +9.0] better |
| m2p | Real misses, detector output as context | 26.4 [25.1, 27.8] | 48.0 [46.6, 49.4] | 20.7 [19.4, 22.0] | 39.9 [38.5, 41.3] | +5.7 [+4.7, +6.8] better |
| small | Real misses, detector output as context | 33.8 [31.9, 35.7] | 55.3 [53.4, 57.3] | 24.8 [22.9, 26.7] | 44.0 [41.9, 46.1] | +9.0 [+7.3, +10.7] better |
| small | Simulation, similar size | 34.2 [32.4, 36.0] | 53.4 [51.6, 55.2] | 23.8 [22.1, 25.5] | 42.5 [40.5, 44.3] | +10.4 [+8.8, +11.9] better |
| medium | Real misses, detector output as context | 24.1 [22.5, 25.7] | 45.9 [44.0, 47.6] | 17.3 [15.8, 18.9] | 36.3 [34.5, 38.2] | +6.8 [+5.4, +8.2] better |
| medium | Simulation, similar size | 26.6 [25.2, 28.1] | 44.9 [43.3, 46.5] | 19.1 [17.7, 20.4] | 35.3 [33.8, 36.9] | +7.6 [+6.4, +8.8] better |
| large | Real misses, detector output as context | 13.3 [11.3, 15.3] | 35.8 [33.1, 38.5] | 17.2 [15.0, 19.6] | 41.8 [38.7, 44.9] | -3.9 [-6.0, -1.8] worse |
| large | Simulation, similar size | 20.2 [18.2, 22.3] | 43.4 [40.9, 45.9] | 17.4 [15.4, 19.4] | 39.3 [36.6, 41.9] | +2.9 [+0.9, +4.8] better |

## 7. Sensitivity to detector and threshold (condition det)

| Detector | Threshold | Eligible images | q2 j5 (real) | Best simple j5 (real) | q2 - best simple | q2 j5 (simulation, similar size) |
|---|---|---|---|---|---|---|
| yolov8m | 0.25 | 2748 | 27.1 [25.8, 28.4] | 21.2 [19.9, 22.5] | +5.9 [+4.7, +7.1] better | 29.6 [28.4, 30.9] |
| yolov8m | 0.5 | 3101 | 26.3 [25.1, 27.4] | 19.2 [18.2, 20.3] | +7.0 [+6.0, +8.1] better | 27.7 [26.6, 28.8] |
| yolov8n | 0.25 | 3253 | 24.1 [23.0, 25.3] | 18.6 [17.5, 19.6] | +5.6 [+4.7, +6.5] better | 26.4 [25.3, 27.5] |
| yolov8n | 0.5 | 3404 | 21.5 [20.4, 22.6] | 16.2 [15.3, 17.2] | +5.3 [+4.4, +6.2] better | 23.2 [22.1, 24.2] |
