"""recheck_lowconf.py: unit tests and a full run (synthetic data, CPU)."""
import sys, os, json, pickle, tempfile, types
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, torch
import core, splits as S, real_miss as R, recheck_lowconf as L, metrics, baselines, detect_val2017


def test_candidates():
    det = np.array([[0, 0, 100, 100, .9, 3], [2, 2, 100, 100, .2, 3], [2, 2, 100, 100, .2, 4], [300, 200, 400, 300, .1, 3], [300, 200, 400, 300, .04, 5], [0, 0, 3, 3, .2, 5], [310, 200, 400, 300, .25, 6]], np.float32)
    c = L.candidates(det, 640, 480); assert [(x[0], round(x[2], 2), x[4]) for x in c] == [(3, .2, True), (4, .2, False), (3, .1, False)]     # repeated detection is marked; low confidence, small and visible boxes are left out
    D = L.det_matrix([c], 8); assert (D > 0).sum() == 2 and abs(float(D[0, c[2][1], 3]) - .1) < 1e-6 and (L.det_matrix([c], 8, False) > 0).sum() == 3


def test_scores_and_merge():
    nc = 6; D = torch.zeros(1, 20, nc); D[0, 4, 2] = .2; D[0, 7, 2] = .1; D[0, 4, 1] = .15; P = torch.rand(1, 20, nc) * .01; P[0, 7, 2] = .9; P[0, 11, 5] = .8
    y = lambda c, h: (torch.tensor([c]), torch.tensor([h]))
    m = L.score(D, D.amax(1), *y(2, 7)); assert m["j5"] == 1 and m["cls5"] == 1 and m["hit3"] == 1
    m = L.score(D, D.amax(1), *y(5, 0)); assert abs(float(m["j5"]) - 2 / 117) < 1e-6 and abs(float(m["cls5"]) - 3 / 4) < 1e-6 and abs(float(m["hit3"]) - .15) < 1e-6
    assert all(float(v) == 0 for v in L.score(D, D.amax(1), *y(5, 0), strict=True).values())
    a = L.merge(D, P, True).reshape(-1).argsort(descending=True).tolist(); b = L.merge(D, P, False).reshape(-1).argsort(descending=True).tolist()
    assert a[0] == 7 * nc + 2 and set(a[:3]) == {7 * nc + 2, 4 * nc + 2, 4 * nc + 1} and a[3] == 11 * nc + 5      # reordered, then the model
    assert b[:4] == [4 * nc + 2, 4 * nc + 1, 7 * nc + 2, 11 * nc + 5]
    assert torch.equal(L.merge(D, P, True).argsort(-1), L.merge(D, P * 7, True).argsort(-1))                         # independent of the scale
    q = torch.zeros(1, 20, nc); q[0, 0, 0], q[0, 1, 0], q[0, 2, 0] = 1, 1e-8, 2e-8; e = torch.zeros(1, 20, nc); e[0, 1, 0] = e[0, 2, 0] = .1; u = L.merge(e, q, True); assert u[0, 2, 0] > u[0, 1, 0] > 2
    assert torch.equal(L.merge(torch.zeros_like(D), P, True).reshape(-1).argsort(), P.reshape(-1).argsort())          # without a candidate, the model


def test_end_to_end():
    d = tempfile.mkdtemp(); r = np.random.default_rng(3); nc = 12; names = [f"c{i}" for i in range(nc)]
    def ann(path, lo, hi):
        im, an = [], []
        for i in range(lo, hi):
            w, h = 200, 160; im.append(dict(id=i, width=w, height=h, file_name=f"{i}.jpg"))
            for _ in range(int(r.integers(3, 9))): bw, bh = r.uniform(15, 120), r.uniform(15, 100); an.append(dict(image_id=i, category_id=int(r.integers(1, nc + 1)), bbox=[r.uniform(0, w - bw), r.uniform(0, h - bh), bw, bh], iscrowd=0))
        json.dump(dict(images=im, annotations=an, categories=[dict(id=k + 1, name=n) for k, n in enumerate(names)]), open(path, "w")); return S.load_coco_scenes(path)
    sc, ids, nm = ann(f"{d}/instances_val2017.json", 1, 161); tr, tid, _ = ann(f"{d}/tr.json", 1000, 1200); va, vid, _ = ann(f"{d}/va.json", 2000, 2060)
    pickle.dump(dict(scenes=sc, ids=ids, names=nm), open(f"{d}/coco_secondary.pkl", "wb")); pickle.dump(dict(train=tr, val=va, train_ids=tid, val_ids=vid, names=nm), open(f"{d}/coco_trainval.pkl", "wb"))
    man = dict(protocol=S.PROTOCOL, sha256=dict(secondary_test=S._digest(ids), train=S._digest(tid), val=S._digest(vid))); json.dump(man, open(f"{d}/coco_manifest.json", "w"))
    gt, _, _ = detect_val2017.load_gt(f"{d}/instances_val2017.json"); dets = {}
    for i, (w, h, an) in gt.items():
        x = [[x, y, x + bw, y + bh, r.uniform(.3, .9) if r.random() > .4 else r.uniform(.05, .24), c] for c, x, y, bw, bh, _ in an if r.random() > .2]; x += [[5, 5, 60, 70, r.uniform(.05, .24), int(r.integers(0, nc))] for _ in range(3)]
        dets[i] = np.array(x, np.float32).reshape(-1, 6)
    pickle.dump(dict(dets=dets, meta=dict(name="yolov8m", conf_floor=.05)), open(f"{d}/det_yolov8m.pkl", "wb")); ms = {}
    for s in L.SEEDS:
        torch.manual_seed(s); m = core.build_model("q2", nc).eval(); ms[s] = m; b = f"{d}/{S.PROTOCOL}_coco_final_q2_s{s}"; torch.save(m.state_dict(), b + ".pt")
        json.dump(dict(info=dict(protocol=S.PROTOCOL, ds="coco", tag="final", kind="q2", seed=s, epochs=20, manifest=man["sha256"], code_sha=S.code_hash())), open(b + ".json", "w"))
    import final_eval; t, v = core.pad_scenes(tr), core.pad_scenes(va); _, combos, ep = baselines.all_baselines(tr, t, v, nc, "cpu", max_epochs=50); sv = {n: metrics.means(metrics.evaluate(b, v[0], v[1], nc, "cpu"))["j5"] for n, b in combos.items()}; best = max(sv, key=sv.get)
    B = R.build(gt, dets, .25, 2029, 1); I = R.make_instances(B, "det"); N = len(B["ids"]); per = {n: [R.aggregate_groups(R.evaluate_instances(m, I, nc, "cpu", class_score=cs), N) for m in x] for n, x, cs in (("q2", ms.values(), "noisyor"), ("Best simple combination", [combos[best]], None))}
    pickle.dump(dict(meta=dict(seeds=L.SEEDS, best_combo=best, logreg_epoch=ep, query_score="noisyor", det_meta={"yolov8m": dict(name="yolov8m", conf_floor=.05)}, stats={("yolov8m", .25): B["stats"]}), results={("yolov8m", .25): {"det": {g: {n: final_eval.stack([p[g] for p in v]) for n, v in per.items()} for g in ("all", "strict", "large")}}}), open(f"{d}/real_coco.pkl", "wb"))
    L.run(types.SimpleNamespace(out=f"{d}/out/", roots=[d], boot=200)); O = pickle.load(open(f"{d}/out/lowconf_coco.pkl", "rb")); A = O["results"]["all"]; pt = lambda n, k="j5", g="all": L.T.point(O["results"][g][n][k])
    assert os.path.exists(f"{d}/out.zip") and pt("det") > pt("q2") and pt("det_strict") <= pt("det") and pt("det", g="has_cand") > pt("det", g="no_cand") and all(pt("det_strict", k, "no_cand") == 0 for k in L.KEYS)
    assert abs(pt("det", "hit3", "no_cand") - .15) < 1e-6
    # recompute the j5 of det_strict from the raw list (no equal confidences)
    k = 0
    for n, i in enumerate(B["ids"]):
        best_ = {}
        for c, g, s, _, dup in L.candidates(dets[i], *gt[i][:2]):
            if not dup: best_[(g, c)] = max(best_.get((g, c), 0), s)
        top = sorted(best_, key=best_.get, reverse=True)[:5]
        for j, f in enumerate(B["found"][n]):
            if f: continue
            assert float((B["gt"][n][j][1], B["gt"][n][j][0]) in top) == O["cases"][("det_strict", 0)]["j5"][k]; k += 1
    assert k == len(I["img"])


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok:", n)
