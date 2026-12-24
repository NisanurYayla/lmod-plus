"""Removal of one object on the secondary set (COCO val2017 or the official ADE20K validation images). Exploratory; the test set stays closed.
Same evaluation as in final_eval.py, with the simple methods built from the training scenes only.
Usage: python secondary_single.py --data DATA --ds coco --ckpt CKPT --out OUT --kinds lmod q1 q2 d1 d2 ds seq q2c --seeds 66 67 68 69 70 --epochs 20 --query-score noisyor
Output: {out}/results_{ds}_secondary.pkl, same format as the output of final_eval.py (use tables.py for the tables).
"""
import argparse, json, os, pickle
import core, metrics, baselines, snapshot, final_eval
import splits as S
import torch


def run(a):
    assert a.tag == "final" and len(a.seeds) >= 5, "needs the final checkpoints and at least 5 seeds"
    assert final_eval.REQUIRED <= set(a.kinds) and ({"q1c", "q2c"} & set(a.kinds)), "incomplete model list"
    assert a.ds != "ade" or a.logreg_max_epochs >= 100, "ADE20K needs --logreg-max-epochs 100, as in the main test"
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    man = json.load(open(f"{a.data}/{a.ds}_manifest.json")); assert man["protocol"] == S.PROTOCOL
    D = pickle.load(open(f"{a.data}/{a.ds}_trainval.pkl", "rb")); nc = len(D["names"])
    assert S._digest(D["train_ids"]) == man["sha256"]["train"] and S._digest(D["val_ids"]) == man["sha256"]["val"], "training/validation ids do not match the manifest"
    P = pickle.load(open(f"{a.data}/{a.ds}_secondary.pkl", "rb"))
    assert S._digest(P["ids"]) == man["sha256"]["secondary_test"], "ids of the secondary set do not match the manifest"
    tr, va = core.pad_scenes(D["train"], dev), core.pad_scenes(D["val"], dev)
    named, combos, lr_ep = baselines.all_baselines(D["train"], tr, va, nc, dev, max_epochs=a.logreg_max_epochs)
    sc = {n: metrics.means(metrics.evaluate(b, va[0], va[1], nc, dev))["j5"] for n, b in combos.items()}
    best_combo = max(sc, key=sc.get)
    if a.main_results:
        mm = pickle.load(open(a.main_results, "rb"))["meta"]
        assert mm.get("query_score", a.query_score) == a.query_score, f"main analysis used query_score={mm.get('query_score')}, this run {a.query_score}"
        assert (mm["best_combo"], mm["logreg_epoch"]) == (best_combo, lr_ep), "different choice of the simple method than in the main analysis"
    models = final_eval.load_models(a.ckpt, a.ds, a.tag, a.kinds, a.seeds, nc, dev, a.epochs, man)
    for m_ in models.values():
        for mm_ in m_.values():
            if isinstance(mm_, core.QueryNet): mm_.class_score = a.query_score
    Xt, Vt = core.pad_scenes(P["scenes"], dev); N = len(Xt)
    case, meta = {}, dict(query_score=a.query_score, best_combo=best_combo, combo_val_j5=sc, logreg_epoch=lr_ep, n_test=N, seeds={}, split="secondary", exploratory=True)
    for kind, by_seed in models.items():
        task = core.KIND_TASK[kind]
        case[kind] = [metrics.evaluate_cases(m, Xt, Vt, nc, dev, removal=task != "label", label_task=task != "removal") for _, m in sorted(by_seed.items())]
        meta["seeds"][kind] = sorted(by_seed)
    for n, b in named.items(): case[n] = [metrics.evaluate_cases(b, Xt, Vt, nc, dev)]
    case["Best simple combination"] = [metrics.evaluate_cases(combos[best_combo], Xt, Vt, nc, dev)]
    res = {n: final_eval.stack([metrics.aggregate(c, N, "scene") for c in cs]) for n, cs in case.items()}
    res_c = {n: final_eval.stack([metrics.aggregate(c, N, "case") for c in cs]) for n, cs in case.items()}
    pickle.dump(dict(results=res, results_case_weighted=res_c, percase=case, meta=meta), open(f"{a.out}/results_{a.ds}_secondary.pkl", "wb"))
    snapshot.zip_new(a.out, a.out.rstrip("/") + "_zips", f"secondary_{a.ds}")
    print("done. best simple combination:", best_combo, "| scenes:", N)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--ds", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--tag", default="final"); ap.add_argument("--kinds", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True); ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--logreg-max-epochs", type=int, default=50); ap.add_argument("--query-score", choices=["noisyor", "sum"], default="noisyor"); ap.add_argument("--main-results", default=None)
    run(ap.parse_args())
