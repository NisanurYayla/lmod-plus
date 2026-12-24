"""Real misses, step 1: runs the detector on the COCO val2017 images (needs a GPU and ultralytics, not the LMOD+ models).
Usage:
  python detect_val2017.py --images VAL2017_DIR --ann instances_val2017.json --weights yolov8m.pt --name yolov8m --out OUT_DET
Output in {out}/:
  det_{name}.pkl    {"dets": {image_id: float32 [n,6] (x1,y1,x2,y2,confidence,class_index)}, "meta": {...}}
  gt_val2017.pkl    {"gt": {image_id: (w, h, [(class_index, x, y, bw, bh, iscrowd), ...])}, "names": [...]}   (written once)
Detections are kept down to a confidence of 0.05; the thresholds 0.25 and 0.5 are applied in step 2.
Class indices follow the sorted COCO category ids, as in training, and the class names of the detector must match them.
"""
import argparse, hashlib, json, os, pickle, sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def load_gt(ann_path):
    d = json.load(open(ann_path))
    cats = sorted(c["id"] for c in d["categories"])
    cat2idx = {c: i for i, c in enumerate(cats)}
    names = {cat2idx[c["id"]]: c["name"] for c in d["categories"]}
    names = [names[i] for i in range(len(names))]
    imgs = {im["id"]: (im["width"], im["height"], im["file_name"]) for im in d["images"]}
    gt = {k: (v[0], v[1], []) for k, v in imgs.items()}
    for a in d["annotations"]:
        x, y, bw, bh = a["bbox"]
        gt[a["image_id"]][2].append((cat2idx[a["category_id"]], float(x), float(y), float(bw), float(bh), int(a.get("iscrowd", 0))))
    return gt, names, {k: v[2] for k, v in imgs.items()}


def run(a):
    from ultralytics import YOLO
    import numpy as np, torch, ultralytics
    os.makedirs(a.out, exist_ok=True)
    gt, names, files = load_gt(a.ann)
    assert len(names) == 80, "expected the 80 COCO classes"
    model = YOLO(a.weights)
    det_names = [model.names[i] for i in range(len(model.names))]
    assert len(det_names) == 80 and det_names == names, "the class names of the detector do not match the COCO categories"
    ids = sorted(gt)
    paths = [os.path.join(a.images, files[i]) for i in ids]
    miss = [p for p in paths if not os.path.exists(p)]
    assert not miss, f"{len(miss)} images missing, for example: {miss[:3]}"
    if a.limit: ids, paths = ids[:a.limit], paths[:a.limit]
    dets = {}
    for s in range(0, len(ids), a.batch):
        res = model.predict(paths[s:s + a.batch], conf=a.conf, iou=a.iou, imgsz=a.imgsz, device=a.device, verbose=False)
        for i, r in zip(ids[s:s + a.batch], res):
            h, w = r.orig_shape
            assert (w, h) == (gt[i][0], gt[i][1]), f"image {i}: size differs from the json file"
            b = r.boxes
            dets[i] = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], 1).astype(np.float32) if len(b) else np.zeros((0, 6), np.float32)
        if (s // a.batch) % 20 == 0: print(f"{min(s + a.batch, len(ids))}/{len(ids)}", flush=True)
    meta = dict(name=a.name, weights=os.path.basename(a.weights), weights_sha256=sha256(a.weights), conf_floor=a.conf, nms_iou=a.iou, imgsz=a.imgsz,
                ultralytics=ultralytics.__version__, torch=torch.__version__, n_images=len(ids), n_dets=int(sum(len(v) for v in dets.values())), limit=a.limit)
    pickle.dump(dict(dets=dets, meta=meta), open(f"{a.out}/det_{a.name}.pkl", "wb"))
    gpath = f"{a.out}/gt_val2017.pkl"
    if not os.path.exists(gpath): pickle.dump(dict(gt=gt, names=names), open(gpath, "wb"))
    print("done.", meta, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--ann", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.05); ap.add_argument("--iou", type=float, default=0.7); ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--device", default=None); ap.add_argument("--limit", type=int, default=0, help="first N images only, for a quick try")
    run(ap.parse_args())
