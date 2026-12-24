import sys, os, json, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
import splits as S

def test_counts_match_old_study():
    ids = list(range(102918))                       # number of scenes in train2017
    tr, va = S.reproduce_old_split(ids)
    assert (len(tr), len(va)) == (97772, 5146)
    sp = S.make_split(ids, 5000)
    assert (len(sp["train"]), len(sp["val"]), len(sp["test"])) == (92772, 5146, 5000)

def test_old_validation_unchanged_and_test_only_from_old_train():
    ids = list(range(1000, 3000))
    old_train, old_val = S.reproduce_old_split(ids)
    sp = S.make_split(ids, 300)
    assert sp["val"] == old_val
    assert set(sp["test"]) <= set(old_train)
    assert not (set(sp["test"]) & set(old_val))

def test_no_overlap_detected():
    ids = list(range(500))
    sp = S.make_split(ids, 50)
    bad = {"train": sp["train"] + [sp["test"][0]], "val": sp["val"], "test": sp["test"]}
    try:
        S.check_split(bad, ids); raise SystemExit("overlap was not caught")
    except AssertionError:
        pass

def test_manifest_roundtrip_and_tamper():
    ids = list(range(2000))
    sp = S.make_split(ids, 100)
    m = S.build_manifest("coco", sp)
    p = os.path.join(tempfile.mkdtemp(), "m.json"); S.save_manifest(m, p)
    m2 = json.load(open(p)); assert S.verify_manifest(m2, ids)
    m2["ids"]["test"][0] = m2["ids"]["train"][0]    # tamper by hand
    try:
        S.verify_manifest(m2, ids); raise SystemExit("tampering was not caught")
    except AssertionError:
        pass

def test_deterministic():
    ids = list(range(3000))
    a = S.make_split(ids, 200); b = S.make_split(ids, 200)
    assert a == b

def test_scene_rules():
    # small objects, crowds, at least 2 and at most 30 objects
    w = h = 100
    rows = [S.box_to_row(0, (10, 10, 50, 50), w, h), S.box_to_row(1, (60, 60, 20, 20), w, h)]
    assert S.finish_scene(rows).shape == (2, 3)
    assert S.box_to_row(0, (0, 0, 1, 1), w, h) is None             # area 0.0001 < 0.0005
    assert S.finish_scene(rows[:1]) is None
    many = [S.box_to_row(i % 80, (0, 0, 20 + i % 5, 20), w, h) for i in range(45)]
    assert S.finish_scene(many).shape[0] == 30

def test_load_coco_synthetic():
    d = {"categories": [{"id": 5, "name": "a"}, {"id": 9, "name": "b"}],
         "images": [{"id": 1, "width": 100, "height": 100}, {"id": 2, "width": 100, "height": 100}],
         "annotations": [
            {"image_id": 1, "category_id": 5, "bbox": [0, 0, 50, 50]},
            {"image_id": 1, "category_id": 9, "bbox": [50, 50, 30, 30]},
            {"image_id": 1, "category_id": 9, "bbox": [0, 0, 40, 40], "iscrowd": 1},
            {"image_id": 2, "category_id": 5, "bbox": [0, 0, 50, 50]}]}
    p = os.path.join(tempfile.mkdtemp(), "a.json"); json.dump(d, open(p, "w"))
    scenes, ids, names = S.load_coco_scenes(p)
    assert ids == [1] and len(scenes[0]) == 2 and names == {0: "a", 1: "b"}

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok:", n)
