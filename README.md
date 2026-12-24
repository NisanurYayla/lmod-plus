# LMOD+

Code for the paper *LMOD+: Predicting Removed Objects and Their Locations from Scene Context Without Images*.

One object is removed from an annotated scene. LMOD+ predicts its class and its cell in a 4 x 5 grid from the classes, positions and sizes of the objects that remain. It never sees the image.

## Contents

| Folder | Contents |
|---|---|
| `src/` | models, training, evaluation and tables |
| `tests/` | tests on synthetic data (CPU, no downloads needed) |
| `splits/` | image lists of the training, validation, test and secondary sets |
| `results/` | tables written by the scripts |

The model names in the code and the tables:

| Name | Model |
|---|---|
| `q2` | LMOD+, two-task (main model) |
| `q1` | LMOD+, single-task |
| `q2c` | class-only: `q2` without the positions and sizes of the visible objects |
| `d1`, `d2` | queryless Transformer, single-task and two-task |
| `seq` | class-then-position Transformer |
| `ds` | DeepSets |
| `lmod` | LMOD, label prediction only |

Main metrics: `cls5` = Class Top-5, `hit3` = Hit@3, `j5` = Joint Top-5, `lab1` = Label Top-1.

## Setup

```
pip install -r requirements.txt
python -m pytest tests
```

The models were trained on NVIDIA T4 GPUs. The evaluation also runs on a CPU, but slowly.

## Data

- COCO 2017: `instances_train2017.json` and `instances_val2017.json`. The photographs of val2017 are needed only for `detect_val2017.py` and `make_examples.py`.
- ADE20K: the instance labels of the scene parsing benchmark (100 classes, folder `annotations_instance`).

```
python src/prep_data.py coco --ann COCO_ANNOTATIONS --out data
python src/prep_data.py ade --ade ADE20K_DIR --out data
```

This writes the scenes and a manifest for each dataset. The manifest should be identical to the one in `splits/`. The scripts also zip their new files into folders that end in `_zips`; these are only backups.

## Checkpoints

The final checkpoints (8 models, 5 seeds) are attached to the release of this repository as `lmod-coco-final.zip` and `lmod-ade-final.zip`. Unpack them into one folder:

```
unzip -j lmod-coco-final.zip -d ckpt
unzip -j lmod-ade-final.zip -d ckpt
```

## Training

COCO, 20 epochs:

```
python src/run_train.py --data data --ds coco --kinds lmod q1 q2 d1 d2 ds seq q2c --seeds 66 67 68 69 70 --epochs 20 --out ckpt
```

For ADE20K, use `--ds ade --epochs 100`.

The choice between `q1` and `q2` was made on the COCO validation set, before the test set was opened:

```
python src/run_train.py --data data --ds coco --kinds q1 q2 --seeds 101 102 103 --epochs 20 --tag trial --out ckpt
python src/choose_main.py ckpt coco
```

The class score of the query models (noisy-OR or sum over the cells) was compared on the validation set with the final checkpoints. We kept noisy-OR, which is the default of `--query-score`:

```
python src/score_check.py ckpt data coco q2
```

## Main test (Tables 3 to 5)

```
python src/final_eval.py --data data --ds coco --ckpt ckpt --out out --kinds lmod q1 q2 d1 d2 ds seq q2c --seeds 66 67 68 69 70 --epochs 20
python src/tables.py out/results_coco.pkl q2 results/main_coco.md
```

For ADE20K, use `--ds ade --epochs 100 --logreg-max-epochs 100`; the result file is then `out/results_ade.pkl`.

`final_eval.py` puts a lock file next to the data and refuses a second run. After a crash, use `--rerun-crashed`. With `--dry-run` it uses the validation scenes instead of the test set.

Further comparisons (Table 6), the spread between seeds and other equivalence margins:

```
python src/analysis_extra.py out/results_coco.pkl q2 results/extra_coco.md
```

## Objects missed by a detector (Section 5.5)

```
python src/detect_val2017.py --images VAL2017_DIR --ann COCO_ANNOTATIONS/instances_val2017.json --weights yolov8m.pt --name yolov8m --out det
python src/detect_val2017.py --images VAL2017_DIR --ann COCO_ANNOTATIONS/instances_val2017.json --weights yolov8n.pt --name yolov8n --out det
python src/run_real.py --data data --ckpt ckpt --gt det/gt_val2017.pkl --det yolov8m=det/det_yolov8m.pkl yolov8n=det/det_yolov8n.pkl --out out_real --kinds q1 q2 d1 d2 ds seq q2c --seeds 66 67 68 69 70 --epochs 20 --main-results out/results_coco.pkl
python src/tables_real.py out_real/real_coco.pkl results/real_misses.md
```

`--main-results` checks that the simple method is the same as in the main test. It is fitted again here, so use the same kind of device (GPU or CPU) as for `final_eval.py`, or leave the option out.

Low-confidence detections (Table 7). Run this after `run_real.py`. The script looks for its input files under `--roots`:

```
python src/recheck_lowconf.py --out out_lowconf --roots . COCO_ANNOTATIONS
```

The tables are in `out_lowconf/tables_lowconf.md` (here `results/low_confidence.md`).

Candidate photographs for Fig. 5:

```
python src/make_examples.py --out examples --roots . VAL2017_DIR COCO_ANNOTATIONS
```

## Secondary sets (supplement)

COCO val2017 and the official ADE20K validation images were used in an earlier version of the study, so results on them are exploratory.

```
python src/secondary_single.py --data data --ds coco --ckpt ckpt --out out_secondary --kinds lmod q1 q2 d1 d2 ds seq q2c --seeds 66 67 68 69 70 --epochs 20
python src/tables.py out_secondary/results_coco_secondary.pkl q2 results/secondary_coco.md
```

One, two or three removed objects at once:

```
python src/run_multi.py --data data --ds coco --ckpt ckpt --out out_multi --kinds q1 q2 d1 d2 ds seq q2c --seeds 66 67 68 69 70 --epochs 20
python src/tables_multi.py out_multi/multi_coco_secondary.pkl results/several_objects_coco.md
```

For ADE20K, use `--ds ade --epochs 100 --logreg-max-epochs 100` in both.

## License

The code is released under the MIT license. COCO and ADE20K have their own terms, and Ultralytics YOLO, which is needed only for the detector step, is under AGPL-3.0.
