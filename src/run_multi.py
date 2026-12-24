"""Several removed objects (extra analysis): loads the checkpoints and evaluates them on the secondary set (default) or the test set.
The test set needs --split test --allow-test, and only after final_eval.py has opened it.
The simple methods are built as in final_eval.py, from the training scenes, with the best combination chosen on validation.
Usage: python run_multi.py --data DATA --ds coco --ckpt CKPT --out OUT --kinds q1 q2 d1 d2 ds seq q2c --seeds 66 67 68 69 70 --epochs 20
Output: {out}/multi_{ds}_{split}.pkl  ->  results[k][name] = {metric: (scene means [S,N], indicator [N])}
"""
import argparse, json, os, pickle
import numpy as np, torch
import core, metrics, baselines, snapshot, final_eval, extras_multi as E
import splits as S


def run(a):
    assert a.ds != "ade" or a.logreg_max_epochs >= 100, "ADE20K needs --logreg-max-epochs 100, as in the main test"
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    man = json.load(open(f"{a.data}/{a.ds}_manifest.json")); assert man["protocol"] == S.PROTOCOL
    D = pickle.load(open(f"{a.data}/{a.ds}_trainval.pkl", "rb")); nc = len(D["names"])
    assert S._digest(D["train_ids"]) == man["sha256"]["train"] and S._digest(D["val_ids"]) == man["sha256"]["val"], "training/validation ids do not match the manifest"
    if a.split == "secondary":
        P = pickle.load(open(f"{a.data}/{a.ds}_secondary.pkl", "rb")); scenes, ids, key = P["scenes"], P["ids"], "secondary_test"
    else:
        assert a.allow_test, "the test set needs --allow-test"
        assert os.path.exists(f"{a.data}/test_opened_{a.ds}.lock") and open(f"{a.data}/test_opened_{a.ds}.lock").read().startswith("finished"), "the test set has not been opened yet; run final_eval.py first"
        P = pickle.load(open(f"{a.data}/{a.ds}_test.pkl", "rb")); scenes, ids, key = P["test"], P["test_ids"], "test"
    assert S._digest(ids) == man["sha256"][key], f"{key} ids do not match the manifest"
    tr, va = core.pad_scenes(D["train"], dev), core.pad_scenes(D["val"], dev)
    named, combos, lr_ep = baselines.all_baselines(D["train"], tr, va, nc, dev, max_epochs=a.logreg_max_epochs)
    sc_val = {n: metrics.means(metrics.evaluate(b, va[0], va[1], nc, dev))["j5"] for n, b in combos.items()}
    best_combo = max(sc_val, key=sc_val.get)
    if a.main_results:                                       # same simple method as in the main analysis?
        mm = pickle.load(open(a.main_results, "rb"))["meta"]
        assert mm.get("query_score", a.query_score) == a.query_score, f"main analysis used query_score={mm.get('query_score')}, this run {a.query_score}"
        assert (mm["best_combo"], mm["logreg_epoch"]) == (best_combo, lr_ep), f"main analysis: {mm['best_combo']}/{mm['logreg_epoch']}, now {best_combo}/{lr_ep}: different choice of the simple method"
    assert a.tag == "final" and len(a.seeds) >= 5, "needs the final checkpoints and at least 5 seeds"
    assert {"q2", "d1", "seq"} <= set(a.kinds), "q2, d1 and seq are required"
    models = final_eval.load_models(a.ckpt, a.ds, a.tag, a.kinds, a.seeds, nc, dev, a.epochs, man)
    for m_ in models.values():
        for mm_ in m_.values():
            if isinstance(mm_, core.QueryNet): mm_.class_score = a.query_score
    X, V = core.pad_scenes(scenes, dev); Nn = len(X)
    results, meta = {}, dict(split=a.split, n_scenes=Nn, ks=a.ks, reps=a.reps, min_objects=a.min_objects, subset_seed=a.subset_seed, exploratory=True,
                             best_combo=best_combo, logreg_epoch=lr_ep, query_score=a.query_score, seeds=a.seeds, subsets={})
    for k in a.ks:
        sc, subs = E.make_subsets(V, k, a.reps, a.subset_seed, a.min_objects)
        E.ensure_nonempty(sc, k)
        meta["subsets"][k] = dict(n_subsets=len(sc), n_scenes=int(sc.unique().numel()), dup_fraction=E.dup_fraction(X, V, sc, subs, nc))
        print(f"k={k}: eligible scenes {meta['subsets'][k]['n_scenes']}, subsets {len(sc)}, with a repeated pair {100*meta['subsets'][k]['dup_fraction']:.1f}%", flush=True)
        res = {}
        def one(model): return E.aggregate_multi(*E.evaluate_multi(model, X, V, nc, dev, sc, subs), Nn)
        for kind, by_seed in models.items():
            res[kind] = final_eval.stack([one(m) for _, m in sorted(by_seed.items())])
        for n, b in named.items(): res[n] = final_eval.stack([one(b)])
        res["Best simple combination"] = final_eval.stack([one(combos[best_combo])])
        results[k] = res
    pickle.dump(dict(results=results, meta=meta), open(f"{a.out}/multi_{a.ds}_{a.split}.pkl", "wb"))
    snapshot.zip_new(a.out, a.out.rstrip("/") + "_zips", f"multi_{a.ds}_{a.split}")
    print("done.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--ds", required=True, choices=["coco", "ade"]); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--tag", default="final"); ap.add_argument("--kinds", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True); ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--split", choices=["secondary", "test"], default="secondary"); ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 2, 3]); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--min-objects", type=int, default=4); ap.add_argument("--subset-seed", type=int, default=2028)
    ap.add_argument("--logreg-max-epochs", type=int, default=50); ap.add_argument("--query-score", choices=["noisyor", "sum"], default="noisyor"); ap.add_argument("--main-results", default=None)
    run(ap.parse_args())
