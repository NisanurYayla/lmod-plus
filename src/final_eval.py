"""Final evaluation. The test file is opened here only, and only once.
The lock file is {data}/test_opened_{ds}.lock: 'finished' refuses a second run, 'started' (a crash) needs --rerun-crashed.
The simple methods use the training scenes only; the best simple combination is chosen on validation j5.
Output: {out}/results_{ds}.pkl  ->  {name: {metric: (sums [S,N], counts [N])}}
"""
import argparse, glob, json, os, pickle, time
import numpy as np, torch
import core, metrics, baselines, snapshot
import splits as S


def load_models(ckpt, ds, tag, kinds, seeds, nc, dev, epochs, man):
    """Loads every (model, seed) pair. A missing file, or a different protocol, dataset, seed, epoch count, split or code version, is an error."""
    out = {}
    for kind in kinds:
        for seed in seeds:
            base = f"{ckpt}/{S.PROTOCOL}_{ds}_{tag}_{kind}_s{seed}"
            assert os.path.exists(base + ".pt") and os.path.exists(base + ".json"), f"missing checkpoint: {base}"
            info = json.load(open(base + ".json"))["info"]
            assert (info["protocol"], info["ds"], info["tag"], info["kind"], info["seed"], info["epochs"]) == (S.PROTOCOL, ds, tag, kind, seed, epochs), f"{base}: saved settings do not match"
            assert info["manifest"] == man["sha256"], f"{base}: trained on a different data split"
            assert S.same_code(info.get("code_sha")), f"{base}: trained with a different version of the code"
            m = core.build_model(kind, nc).to(dev); m.load_state_dict(torch.load(base + ".pt", map_location=dev)); m.eval()
            out.setdefault(kind, {})[seed] = m
    return out


def stack(results):
    """Stacks the seeds of one model into [S,N] arrays."""
    keys = results[0].keys()
    return {k: (np.stack([r[k][0] for r in results]), results[0][k][1]) for k in keys}


REQUIRED = {"lmod", "q1", "q2", "d1", "d2", "ds", "seq"}


def run(a):
    if not a.dry_run:
        assert a.tag == "final", "the test set is opened only for checkpoints with tag=final"
        assert len(a.seeds) >= 5, "the final test needs at least five seeds"
        assert REQUIRED <= set(a.kinds) and ({"q1c", "q2c"} & set(a.kinds)), f"incomplete model list: {sorted(REQUIRED)} and q1c or q2c are required"
    os.makedirs(a.out, exist_ok=True); lock = f"{a.data}/test_opened_{a.ds}.lock"      # the lock sits next to the data, so another --out cannot bypass it
    if not a.dry_run and os.path.exists(lock):
        st = open(lock).read().split()[0]
        if st == "finished": raise SystemExit("The test set has already been opened once under this protocol.")
        if not a.rerun_crashed: raise SystemExit("The previous run did not finish. If the cause is known, continue with --rerun-crashed.")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    man = json.load(open(f"{a.data}/{a.ds}_manifest.json")); assert man["protocol"] == S.PROTOCOL
    D = pickle.load(open(f"{a.data}/{a.ds}_trainval.pkl", "rb")); nc = len(D["names"])
    assert S._digest(D["train_ids"]) == man["sha256"]["train"] and S._digest(D["val_ids"]) == man["sha256"]["val"], "training/validation ids do not match the manifest"
    tr, va = core.pad_scenes(D["train"], dev), core.pad_scenes(D["val"], dev)
    named, combos, lr_ep = baselines.all_baselines(D["train"], tr, va, nc, dev, max_epochs=a.logreg_max_epochs)
    sc = {n: metrics.means(metrics.evaluate(b, va[0], va[1], nc, dev))["j5"] for n, b in combos.items()}     # chosen on validation
    best_combo = max(sc, key=sc.get)
    models = load_models(a.ckpt, a.ds, a.tag, a.kinds, a.seeds, nc, dev, a.epochs, man)      # all checkpoints are checked before the test set is opened
    if a.dry_run:                       # dry run: same steps on the validation scenes, the test set stays closed
        Xt, Vt = va
    else:
        open(lock, "w").write(f"started {time.ctime()} {S.PROTOCOL} {man['sha256']['test']}\n")
        T = pickle.load(open(f"{a.data}/{a.ds}_test.pkl", "rb")); Xt, Vt = core.pad_scenes(T["test"], dev)
        assert len(set(T["test_ids"])) == len(T["test_ids"]) and S._digest(T["test_ids"]) == man["sha256"]["test"], "test ids do not match the manifest"
    for m_ in models.values():
        for mm in m_.values():
            if mm.class_score in ("noisyor", "sum") and hasattr(mm, "nc") and isinstance(mm, core.QueryNet): mm.class_score = a.query_score
    case, meta = {}, dict(query_score=a.query_score, best_combo=best_combo, combo_val_j5=sc, logreg_epoch=lr_ep, n_test=len(Xt), seeds={})
    for kind, by_seed in models.items():
        task = core.KIND_TASK[kind]
        case[kind] = [metrics.evaluate_cases(m, Xt, Vt, nc, dev, removal=task != "label", label_task=task != "removal") for _, m in sorted(by_seed.items())]
        meta["seeds"][kind] = sorted(by_seed)
    for n, b in named.items(): case[n] = [metrics.evaluate_cases(b, Xt, Vt, nc, dev)]
    case["Best simple combination"] = [metrics.evaluate_cases(combos[best_combo], Xt, Vt, nc, dev)]
    for n, b in combos.items(): case["combo:" + n] = [metrics.evaluate_cases(b, Xt, Vt, nc, dev)]       # all eight combinations are saved
    N = len(Xt)
    res = {w: {n: stack([metrics.aggregate(c, N, w) for c in cs]) for n, cs in case.items()} for w in ("scene", "case")}
    pickle.dump(dict(results=res["scene"], results_case_weighted=res["case"], percase=case, meta=meta), open(f"{a.out}/results_{a.ds}{'_DRYRUN_val' if a.dry_run else ''}.pkl", "wb"))
    if not a.dry_run: open(lock, "w").write(f"finished {time.ctime()} {S.PROTOCOL} {man['sha256']['test']} query_score={a.query_score}\n")
    snapshot.zip_new(a.out, a.out.rstrip("/") + "_zips", f"results_{a.ds}")
    print("done. best simple combination (on validation):", best_combo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--ds", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--tag", default="final"); ap.add_argument("--kinds", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True); ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--logreg-max-epochs", type=int, default=50, help="maximum number of epochs of the logistic regression (COCO 50, ADE20K 100)"); ap.add_argument("--query-score", choices=["noisyor", "sum"], default="noisyor"); ap.add_argument("--rerun-crashed", action="store_true"); ap.add_argument("--dry-run", action="store_true", help="run all steps on the validation scenes without opening the test set")
    run(ap.parse_args())
