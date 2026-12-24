"""make_examples.py from start to end (synthetic images, annotations, detections and checkpoint; CPU)."""
import sys, os, json, pickle, tempfile, types
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, torch
from PIL import Image
import core, splits as S, real_miss as R, make_examples as M, final_eval, metrics


def test_end_to_end():
    d = tempfile.mkdtemp(); r = np.random.default_rng(3); nc = 80; names = ["person"] + [f"c{i}" for i in range(1, nc)]
    os.makedirs(f"{d}/val2017"); imgs, anns = [], []
    for i in range(139, 299):
        w, h = 200, 160; Image.new("RGB", (w, h), (90, 120, 90)).save(f"{d}/val2017/{i:012d}.jpg"); imgs.append(dict(id=i, width=w, height=h, file_name=f"{i:012d}.jpg", license=int(r.integers(1, 9)), flickr_url="u", coco_url="v"))
        for _ in range(int(r.integers(4, 10))):
            bw, bh = r.uniform(20, 120), r.uniform(20, 100); anns.append(dict(image_id=i, category_id=int(r.integers(1 if r.random() < .05 else 2, 9)), bbox=[r.uniform(0, w - bw), r.uniform(0, h - bh), bw, bh], iscrowd=0))
    json.dump(dict(images=imgs, annotations=anns, licenses=[dict(id=k, name=f"L{k}") for k in range(1, 9)], categories=[dict(id=k + 1, name=n) for k, n in enumerate(names)]), open(f"{d}/instances_val2017.json", "w"))
    sc, ids, nm = S.load_coco_scenes(f"{d}/instances_val2017.json"); pickle.dump(dict(scenes=sc, ids=ids, names=nm), open(f"{d}/coco_secondary.pkl", "wb"))
    man = dict(protocol=S.PROTOCOL, sha256=dict(secondary_test=S._digest(ids))); json.dump(man, open(f"{d}/coco_manifest.json", "w"))
    gt, _, _ = M.detect_val2017.load_gt(f"{d}/instances_val2017.json"); dets = {}
    for i, (w, h, an) in gt.items(): dets[i] = np.array([[x, y, x + bw, y + bh, r.uniform(.3, .9), c] for c, x, y, bw, bh, _ in an if r.random() > .35], np.float32).reshape(-1, 6)
    pickle.dump(dict(dets=dets, meta=dict(name="yolov8m")), open(f"{d}/det_yolov8m.pkl", "wb"))
    torch.manual_seed(0); m = core.build_model("q2", nc); X, V = core.pad_scenes(sc); opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(60):                                             # short training, so that types A and B occur as well
        vis, tgt, _, _ = core.hide_one_random(X, V, nc); q = m(X, vis, torch.zeros_like(vis), torch.ones(len(X), dtype=torch.bool))[1]
        loss = torch.nn.functional.cross_entropy(q.reshape(-1, nc + 1), tgt.reshape(-1)); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); base = f"{d}/{S.PROTOCOL}_coco_final_q2_s66"; torch.save(m.state_dict(), base + ".pt")
    json.dump(dict(info=dict(protocol=S.PROTOCOL, ds="coco", tag="final", kind="q2", seed=66, epochs=20, manifest=man["sha256"], code_sha=S.code_hash())), open(base + ".json", "w"))
    B = R.build(gt, dets, .25, 2029, 1); I = R.make_instances(B, "det"); c = R.evaluate_instances(m, I, nc, "cpu"); a = metrics.aggregate(c, len(B["ids"]), "scene")["j5"]
    pickle.dump(dict(meta=dict(query_score="noisyor", seeds=[66]), results={("yolov8m", .25): {"det": {"all": {"q2": {"j5": (a[0][None], a[1])}}}}}), open(f"{d}/real_coco.pkl", "wb"))
    M.run(types.SimpleNamespace(out=f"{d}/out", roots=[d], n=4))
    J = json.load(open(f"{d}/out/candidates.json")); assert os.path.exists(f"{d}/out.zip") and all(len(v) >= 1 for v in J["items"].values())
    al = [e["image_id"] for v in J["items"].values() for e in v]; assert len(set(al)) == len(al)
    for t, v in J["items"].items():
        assert len({e["image_id"] for e in v}) == len(v)
        for e in v:
            i = e["image_id"]; tg = e["target"]; assert e["license"]["id"] in M.OK_LICENSES and 3 <= len(e["visible"]) <= J["counts"][t]["max_vis"] and all(x[0] != "person" for x in e["visible"])
            pair = [tg["class"], tg["cell"]]; inp = pair in [x[:2] for x in e["pairs"]]; inc = tg["class"] in [x[0] for x in e["classes"]]; incell = tg["cell"] in [x[0] for x in e["cells"]]
            assert (t == "A") == (inp and inc and incell)
            if t == "B": assert inc and not incell
            if t == "C": assert not inc and not incell and tg["size_bin"] >= 8
            assert not any(R.iou(x[1], tg["box"]) >= .3 for x in e["visible"])
    assert os.path.exists(f"{d}/out/preview.png"); print(J["counts"])


if __name__ == "__main__": test_end_to_end(); print("ok")
