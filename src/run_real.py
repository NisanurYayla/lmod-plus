"""Real misses (exploratory), step 2: detections and final checkpoints -> result file. No training, the test set is not touched.
Usage:
  python run_real.py --data DATA --ckpt CKPT --gt DET/gt_val2017.pkl --det yolov8m=DET/det_yolov8m.pkl yolov8n=DET/det_yolov8n.pkl --out OUT_REAL \\
      --kinds q1 q2 d1 d2 ds seq q2c --seeds 66 67 68 69 70 --epochs 20 --query-score noisyor --main-results OUT/results_coco.pkl
Main configuration, fixed in advance: first detector in --det, confidence 0.25, condition det (see real_miss.py). The rest are sensitivity checks.
Output: {out}/real_coco.pkl  ->  results[(detector, threshold)][condition][group][model] = {metric: (scene means [S,N], indicator [N])}
"""
import argparse, json, os, pickle
import numpy as np, torch
import core, metrics, baselines, snapshot, final_eval
import splits as S, real_miss as R


def check_gt_matches_secondary(gt, P):
    """Rebuilds the val2017 scenes from the annotation file; they must equal the secondary set."""
    ids = []
    for i in sorted(gt):
        if R.gt_objects(gt[i]) is not None: ids.append(i)
    assert sorted(ids) == sorted(P["ids"]), f"scene ids from the annotations do not match the secondary set ({len(ids)} / {len(P['ids'])})"
    pos = {i: k for k, i in enumerate(P["ids"])}
    for i in ids:
        a = np.array([r[:3] for r in R.gt_objects(gt[i])], dtype=np.int16)
        assert np.array_equal(a, P["scenes"][pos[i]][:len(a)]) and len(a) == len(P["scenes"][pos[i]]), f"image {i}: scene differs from the secondary set"
    return len(ids)


def run(a):
    assert a.tag == "final" and len(a.seeds) >= 5, "needs the final checkpoints and at least 5 seeds"
    assert {"q2", "d1", "seq"} <= set(a.kinds), "q2, d1 and seq are required"
    assert all(c >= 0.05 for c in a.confs), "the confidence threshold cannot be below 0.05, the lowest saved value"
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    man = json.load(open(f"{a.data}/coco_manifest.json")); assert man["protocol"] == S.PROTOCOL
    D = pickle.load(open(f"{a.data}/coco_trainval.pkl", "rb")); nc = len(D["names"])
    assert S._digest(D["train_ids"]) == man["sha256"]["train"] and S._digest(D["val_ids"]) == man["sha256"]["val"], "training/validation ids do not match the manifest"
    P = pickle.load(open(f"{a.data}/coco_secondary.pkl", "rb"))
    assert S._digest(P["ids"]) == man["sha256"]["secondary_test"], "ids of the secondary set do not match the manifest"
    G = pickle.load(open(a.gt, "rb")); gt = G["gt"]
    assert [D["names"][i] for i in range(nc)] == list(G["names"]), "class names do not match the training data"
    n_scene = check_gt_matches_secondary(gt, P)
    print(f"scenes from the annotations equal the secondary set ({n_scene} scenes)", flush=True)
    dets = {}
    for spec in a.det:
        name, path = spec.split("=", 1); d = pickle.load(open(path, "rb"))
        assert set(d["dets"]) >= set(gt), f"{name}: detections do not cover all val2017 images"
        dets[name] = d
    tr, va = core.pad_scenes(D["train"], dev), core.pad_scenes(D["val"], dev)
    named, combos, lr_ep = baselines.all_baselines(D["train"], tr, va, nc, dev, max_epochs=a.logreg_max_epochs)
    sc_val = {n: metrics.means(metrics.evaluate(b, va[0], va[1], nc, dev))["j5"] for n, b in combos.items()}
    best_combo = max(sc_val, key=sc_val.get)
    if a.main_results:
        mm = pickle.load(open(a.main_results, "rb"))["meta"]
        assert mm.get("query_score", a.query_score) == a.query_score, f"main analysis used query_score={mm.get('query_score')}, this run {a.query_score}"
        assert (mm["best_combo"], mm["logreg_epoch"]) == (best_combo, lr_ep), "different choice of the simple method than in the main analysis"
    models = final_eval.load_models(a.ckpt, "coco", a.tag, a.kinds, a.seeds, nc, dev, a.epochs, man)
    for m_ in models.values():
        for mm_ in m_.values():
            if isinstance(mm_, core.QueryNet): mm_.class_score = a.query_score
    assert 0.25 in a.confs, "--confs must include the main threshold 0.25"
    results, meta = {}, dict(exploratory=True, split="coco_val2017_real_miss", primary=(list(dets)[0], 0.25), confs=a.confs, reps=a.reps, sim_seed=a.sim_seed, iou_thr=R.IOU_THR,
                             best_combo=best_combo, logreg_epoch=lr_ep, query_score=a.query_score, seeds=a.seeds, det_meta={n: d["meta"] for n, d in dets.items()}, stats={})
    allm = {**{k: [m for _, m in sorted(v.items())] for k, v in models.items()}, **{n: [b] for n, b in named.items()}, "Best simple combination": [combos[best_combo]]}
    for name, d in dets.items():
        for conf in a.confs:
            B = R.build(gt, d["dets"], conf, a.sim_seed, a.reps); N = len(B["ids"]); meta["stats"][(name, conf)] = B["stats"]
            print(f"{name} confidence {conf}: eligible images {N}", {k: v for k, v in B["stats"].items() if k != "found_by_group"}, flush=True)
            assert N > 0, "no eligible image"
            res = {}
            for cond in ("sim", "sim_sm", "matched", "det"):
                I = R.make_instances(B, cond)
                res[cond] = {}
                for model_name, ms in allm.items():
                    per = [R.aggregate_groups(R.evaluate_instances(m, I, nc, dev), N) for m in ms]
                    res[cond].setdefault("all", {})[model_name] = final_eval.stack([p["all"] for p in per])
                    for g in per[0]:
                        if g != "all" and per[0][g] is not None: res[cond].setdefault(g, {})[model_name] = final_eval.stack([p[g] for p in per])
                meta["stats"][(name, conf)][f"cases_{cond}"] = len(I["img"])
            results[(name, conf)] = res
    pickle.dump(dict(results=results, meta=meta), open(f"{a.out}/real_coco.pkl", "wb"))
    snapshot.zip_new(a.out, a.out.rstrip("/") + "_zips", "real_coco")
    print("done.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--gt", required=True)
    ap.add_argument("--det", nargs="+", required=True, help="name=file.pkl; the first one is the main detector"); ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="final"); ap.add_argument("--kinds", nargs="+", required=True); ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True); ap.add_argument("--confs", nargs="+", type=float, default=[0.25, 0.5])
    ap.add_argument("--reps", type=int, default=5); ap.add_argument("--sim-seed", type=int, default=2029)
    ap.add_argument("--logreg-max-epochs", type=int, default=50); ap.add_argument("--query-score", choices=["noisyor", "sum"], default="noisyor"); ap.add_argument("--main-results", default=None)
    run(ap.parse_args())
