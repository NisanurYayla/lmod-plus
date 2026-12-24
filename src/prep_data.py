"""Builds the scenes, the data splits and the manifest.
Output:
  {ds}_trainval.pkl   training and validation scenes (the training code reads only this file)
  {ds}_test.pkl       test scenes (never read by the training code)
  {ds}_secondary.pkl  secondary set: COCO val2017 or the official ADE20K validation images
  {ds}_manifest.json  image lists and hashes, fixed before training
Usage:  python prep_data.py coco --ann DIR --out DIR      |      python prep_data.py ade --ade DIR --out DIR
"""
import argparse, glob, json, os, pickle
import numpy as np
import splits as S, snapshot


def save(out, ds, all_scenes, all_ids, names, split, secondary, sec_ids, note):
    sel = lambda ids: S.select(all_scenes, all_ids, ids)
    pickle.dump(dict(train=sel(split["train"]), val=sel(split["val"]), names=names, train_ids=split["train"], val_ids=split["val"]),
                open(f"{out}/{ds}_trainval.pkl", "wb"))
    pickle.dump(dict(test=sel(split["test"]), test_ids=split["test"], names=names), open(f"{out}/{ds}_test.pkl", "wb"))
    pickle.dump(dict(scenes=secondary, ids=sec_ids, names=names), open(f"{out}/{ds}_secondary.pkl", "wb"))
    m = S.build_manifest(ds, split, extra_ids=sec_ids, note=note)
    S.save_manifest(m, f"{out}/{ds}_manifest.json")
    print(ds, "scenes:", m["counts"], "| secondary set:", len(sec_ids))
    print("hashes:", {k: v[:12] for k, v in m["sha256"].items()})


def prep_coco(ann, out):
    scenes, ids, names = S.load_coco_scenes(f"{ann}/instances_train2017.json")
    sec, sec_ids, _ = S.load_coco_scenes(f"{ann}/instances_val2017.json")
    print(f"train2017 scenes {len(scenes)} (102918 expected) | val2017 {len(sec)} (4345 expected)")
    split = S.make_split(ids, S.COCO_NEW_TEST_N)
    save(out, "coco", scenes, ids, names, split, sec, sec_ids, "test scenes were taken from the former training part; val2017 is a secondary set")


def parse_ade_png(fn):
    from PIL import Image
    from scipy import ndimage
    a = np.array(Image.open(fn)); Rc, G = a[:, :, 0].astype(np.int32), a[:, :, 1].astype(np.int32); H, W = G.shape; out = []
    for k, sl in enumerate(ndimage.find_objects(G), start=1):
        if sl is None: continue
        m = G[sl] == k; cats = np.unique(Rc[sl][m]); cats = cats[cats > 0]
        if len(cats) != 1: continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        area = (x1 - x0) * (y1 - y0) / (W * H)
        if area < S.MIN_AREA: continue
        cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
        out.append((int(cats[0]) - 1, min(int(cy * 4), 3) * 5 + min(int(cx * 5), 4), int(np.clip(np.digitize(area, S.EDGES), 0, 9)), area))
    return S.finish_scene(out)


def prep_ade(ade, out, names=None, workers=4):
    from multiprocessing import Pool
    tr_f = sorted(glob.glob(f"{ade}/**/training/*.png", recursive=True)); te_f = sorted(glob.glob(f"{ade}/**/validation/*.png", recursive=True))
    inst = lambda fs: [f for f in fs if "annotations_instance" in f]
    if inst(tr_f) and inst(te_f): tr_f, te_f = inst(tr_f), inst(te_f)          # use the instance labels when the semantic 'annotations' folder is there as well
    with Pool(workers) as pool:
        tr = pool.map(parse_ade_png, tr_f, chunksize=64); te = pool.map(parse_ade_png, te_f, chunksize=64)
    ids = [os.path.basename(f) for f, s in zip(tr_f, tr) if s is not None]; scenes = [s for s in tr if s is not None]
    sec_ids = [os.path.basename(f) for f, s in zip(te_f, te) if s is not None]; sec = [s for s in te if s is not None]
    assert 0 <= min(int(x[:, 0].min()) for x in scenes) and max(int(x[:, 0].max()) for x in scenes) < 100, "ADE20K class index outside 0-99"
    print(f"ADE20K training scenes {len(scenes)} | official validation {len(sec)}")
    split = S.make_split(ids, S.ADE_NEW_TEST_N)
    names = names or {i: f"class{i}" for i in range(100)}
    save(out, "ade", scenes, ids, names, split, sec, sec_ids, "test scenes were taken from the former training part; the official validation set is a secondary set")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("ds", choices=["coco", "ade"]); ap.add_argument("--ann"); ap.add_argument("--ade"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    prep_coco(a.ann, a.out) if a.ds == "coco" else prep_ade(a.ade, a.out)
    snapshot.zip_new(a.out, a.out.rstrip("/") + "_zips", f"data_{a.ds}")
