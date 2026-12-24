"""Tests for the real misses (synthetic data, CPU)."""
import sys, os, json, tempfile, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, torch
import core, metrics, real_miss as R, splits as S

NC = 12


def fake_gt(n=40, seed=0):
    r = np.random.default_rng(seed); gt = {}
    for i in range(n):
        w, h = 640, 480; anns = []
        for _ in range(int(r.integers(1, 9))):
            bw, bh = r.uniform(10, 300), r.uniform(10, 300); x, y = r.uniform(0, w - bw), r.uniform(0, h - bh)
            anns.append((int(r.integers(0, NC)), float(x), float(y), float(bw), float(bh), int(r.random() < 0.05)))
        gt[1000 + i] = (w, h, anns)
    return gt


def fake_dets(gt, seed=1, drop=0.35, noise=3.0):
    r = np.random.default_rng(seed); out = {}
    for i, (w, h, anns) in gt.items():
        d = []
        for c, x, y, bw, bh, cr in anns:
            if r.random() < drop: continue
            j = r.normal(0, noise, 4)
            d.append([x + j[0], y + j[1], x + bw + j[2], y + bh + j[3], r.uniform(0.05, 0.99), c])
        for _ in range(int(r.integers(0, 3))):                      # false alarms
            d.append([10, 10, 80, 90, r.uniform(0.05, 0.6), int(r.integers(0, NC))])
        out[i] = np.array(d, np.float32).reshape(-1, 6)
    return out


def test_1_match_rules():
    g = [(3, 0, 0, 0, (0, 0, 100, 100)), (3, 0, 0, 0, (0, 0, 100, 100)), (5, 0, 0, 0, (200, 200, 300, 300))]
    det = np.array([[0, 0, 100, 100, 0.9, 3], [0, 0, 100, 100, 0.8, 3], [0, 0, 100, 100, 0.7, 3], [200, 200, 300, 300, 0.9, 4], [0, 0, 50, 100, 0.95, 5]], np.float32)
    f, nd, nm = R.match(g, det, 0.5)
    assert f == [True, True, False]                  # two objects with equal boxes and two detections; the third detection is extra; class 4 and class 5 (low IoU) do not match
    assert nd == 5 and nm == 2
    f2, nd2, _ = R.match(g, det, 0.85)               # threshold: only 0.9 and above
    assert nd2 == 3 and f2 == [True, False, False]
    assert abs(R.iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9


def test_2_gt_objects_equal_scene_builder():
    gt = fake_gt()
    cats = list(range(1, NC + 1))
    d = dict(categories=[dict(id=c, name=f"c{c}") for c in cats], images=[dict(id=i, width=v[0], height=v[1]) for i, v in gt.items()],
             annotations=[dict(image_id=i, category_id=c + 1, bbox=[x, y, bw, bh], iscrowd=cr) for i, v in gt.items() for c, x, y, bw, bh, cr in v[2]])
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f: json.dump(d, f)
    scenes, ids, _ = S.load_coco_scenes(f.name)
    os.unlink(f.name)
    mine = {i: R.gt_objects(gt[i]) for i in gt if R.gt_objects(gt[i]) is not None}
    assert sorted(mine) == sorted(ids)
    for s, i in zip(scenes, ids): assert np.array_equal(np.array([r[:3] for r in mine[i]], dtype=np.int16), s)


def test_3_det_objects_rules():
    det = np.array([[0, 0, 100, 100, 0.9, 1], [0, 0, 100, 100, 0.2, 2], [0, 0, 2, 2, 0.99, 3]], np.float32)
    rows = R.det_objects(det, 640, 480, 0.25)
    assert len(rows) == 1 and rows[0][0] == 1                      # low confidence and a small box are dropped
    assert R.det_objects(det, 640, 480, 0.05).__len__() == 2


def test_4_instances_equal_single_removal_path():
    r = np.random.default_rng(0)
    sc = [np.stack([r.integers(0, NC, k), r.integers(0, 20, k), r.integers(0, 10, k)], 1).astype(np.int16) for k in r.integers(2, 9, 25)]
    X, V = core.pad_scenes(sc); m = core.build_model("q2", NC).eval()
    s, o = core.all_cases(V)
    vis = V[s].clone(); vis[torch.arange(len(s)), o] = False
    I = dict(X=X, img=s, vis=vis, yc=X[s, o, 0], yh=X[s, o, 1], ysz=X[s, o, 2], scene=s, leak=torch.zeros(len(s), dtype=torch.long), m=torch.ones(len(s), dtype=torch.long))
    a = R.evaluate_instances(m, I, NC, "cpu", chunk=13); b = metrics.evaluate_cases(m, X, V, NC, "cpu", chunk=29)
    for k in ("cls1", "cls5", "mrr", "sub5_excl", "hit1", "hit3", "dist", "j1", "j3", "j5", "j10", "notvis"):
        assert np.allclose(a[k], b[k], atol=1e-6), k
    assert np.array_equal(a["scene"], b["scene"]) and np.array_equal(a["ysz"], b["ysz"])


def build_fake(conf=0.25):
    gt = fake_gt(); dets = fake_dets(gt)
    return gt, dets, R.build(gt, dets, conf, 7, 3)


def test_5_build_and_instances():
    gt, dets, B = build_fake()
    st = B["stats"]; N = len(B["ids"])
    assert N == st["n_eligible"] and N > 5
    assert st["n_images"] == 40 and st["n_no_scene"] + st["n_no_miss"] + st["n_all_missed"] + st["n_no_det_rows"] + N == 40
    for cond in ("sim", "sim_sm", "matched", "det"):
        I = R.make_instances(B, cond)
        for k in range(len(I["img"])):
            n = int(I["img"][k]); L = len(B["gt"][n]); miss = sum(1 for f in B["found"][n] if not f)
            v = I["vis"][k]
            if cond == "det": assert torch.equal(v, B["Vd"][n]) and I["X"] is B["Xd"]
            if cond == "matched": assert v.sum() == L - miss and v[:L].tolist() == list(B["found"][n])
            if cond in ("sim", "sim_sm"): assert v.sum() == L - miss and not v[L:].any()
            assert v.sum() >= 1
        if cond in ("matched", "det"):
            assert len(I["img"]) == sum(1 for n in range(N) for f in B["found"][n] if not f)
            # targets are the objects that were really missed
            tg = set(zip(I["scene"].tolist(), I["yc"].tolist(), I["yh"].tolist(), I["ysz"].tolist()))
            for n in range(N):
                for j, f in enumerate(B["found"][n]):
                    if not f: assert (n, B["gt"][n][j][0], B["gt"][n][j][1], B["gt"][n][j][2]) in tg
        else:
            assert len(I["img"]) == B["reps"] * sum(1 for n in range(N) for f in B["found"][n] if not f)
    Is = R.make_instances(B, "sim_sm")                                       # similar size: as many cases as misses, with the same target sizes
    Ir = R.make_instances(B, "det")
    assert len(Is["img"]) == B["reps"] * len(Ir["img"])
    for n in range(N):
        real = sorted(B["gt"][n][j][2] for j, f in enumerate(B["found"][n]) if not f)
        for rep in range(B["reps"]):
            got = sorted(Is["ysz"][(Is["scene"] == n)].tolist())
            assert len(got) == B["reps"] * len(real)
    exact = 0; tot = 0
    for n in range(N):                                                         # if the size bin has a free object, it must be used
        rows = B["gt"][n]; miss = [j for j, f in enumerate(B["found"][n]) if not f]
        picks = R._pick_size_matched(rows, miss, np.random.default_rng(0))
        assert len(set(picks)) == len(miss)
        for j, k in zip(miss, picks):
            same = [x for x in range(len(rows)) if rows[x][2] == rows[j][2]]
            if len(same) >= len(miss): tot += 1; exact += rows[k][2] == rows[j][2]
    assert exact == tot
    assert B["stats"]["n_miss"] == len(Ir["img"]) and 0 <= B["stats"]["n_miss_leak"] <= B["stats"]["n_miss"] and int(Ir["leak"].sum()) == B["stats"]["n_miss_leak"]
    I1, I2 = R.make_instances(B, "sim"), R.make_instances(B, "sim")        # same seed, same hidden objects
    assert torch.equal(I1["vis"], I2["vis"]) and torch.equal(I1["yc"], I2["yc"])


def test_6_gt_found_objects_never_targets_and_matched_hides_all_misses():
    gt, dets, B = build_fake(0.5)
    I = R.make_instances(B, "matched")
    for k in range(len(I["img"])):
        n = int(I["img"][k]); v = I["vis"][k][:len(B["gt"][n])].tolist()
        assert v == list(B["found"][n])                               # found objects are visible, missed ones (the target included) are not


def test_7_groups_and_pipeline_tables(tmp_path=None):
    gt, dets, B = build_fake(); N = len(B["ids"])
    kinds = {"q2": "q2", "q1": "q1", "seq": "seq", "ds": "ds", "d1": "d1", "d2": "d2"}
    models = {n: core.build_model(k, NC).eval() for n, k in kinds.items()}
    models["Best simple combination"] = core.build_model("d1", NC).eval(); models["Frequency"] = core.build_model("ds", NC).eval(); models["Random"] = core.build_model("seq", NC).eval()
    for m in models.values():
        if isinstance(m, core.QueryNet): m.class_score = "noisyor"
    res = {"sim": {}, "sim_sm": {}, "matched": {}, "det": {}}
    for cond in res:
        I = R.make_instances(B, cond)
        for name, m in models.items():
            c = R.evaluate_instances(m, I, NC, "cpu")
            grp = R.aggregate_groups(c, N)
            ref = metrics.aggregate(c, N, "scene")
            for k in ref: assert np.allclose(grp["all"][k][0], ref[k][0]) and np.allclose(grp["all"][k][1], ref[k][1])
            tot = sum(int(((c["ysz"] >= lo) & (c["ysz"] <= hi)).sum()) for lo, hi in R.SIZE_GROUPS.values())
            assert tot == len(c["ysz"]) - int(((c["ysz"] < 1) | (c["ysz"] > 9)).sum())
            assert int(R.group_masks(c)["m1"].sum() + R.group_masks(c)["m2p"].sum()) == len(c["ysz"])
            for g in grp:
                if grp[g] is None: continue
                for k in grp[g]: res[cond].setdefault(g, {}).setdefault(name, {})[k] = (np.stack([grp[g][k][0]] * 2), grp[g][k][1])
    meta = dict(primary=("fake", 0.25), iou_thr=0.5, reps=3, stats={("fake", 0.25): dict(B["stats"], cases_det=10, cases_sim=10, cases_matched=10)})
    import tables_real
    tables_real.MIN_SCENES = 5              # small synthetic data, run the formatting path
    d = tempfile.mkdtemp(); p = os.path.join(d, "r.pkl"); pickle.dump(dict(results={("fake", 0.25): res}, meta=meta), open(p, "wb"))
    tables_real.main(p, os.path.join(d, "t.md"), 50)
    txt = open(os.path.join(d, "t.md")).read()
    assert "EXPLORATORY" in txt and "Differences between conditions for the same model" in txt and "q2 against the other methods" in txt and "Change in the advantage" in txt


if __name__ == "__main__":
    for n, f in sorted((k, v) for k, v in globals().items() if k.startswith("test_")):
        f(); print(n, "ok")
