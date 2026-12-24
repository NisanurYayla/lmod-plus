"""Candidate photographs for the example figure. Illustration only: no table uses them, and the test set is not touched.
Input: COCO val2017, YOLOv8m detections (confidence 0.25), two-task LMOD+ (q2) with seed 66, the first seed in the list.

Rule, fixed before the script was run:
  Pool       : eligible images of the real-miss experiment, condition 'det', missed objects without a trace (leak = 0).
  Readability: 3-10 visible detections, no annotated or detected person (confidence >= 0.05), and the shorter side of the missed object
               is at least 8% of the shorter side of the image.
  License    : 4 (CC BY), 7 (no known restrictions) or 8 (US government) in the COCO file.
  Types      : A  both right     : Class Top-5, Hit@3 and Joint Top-5 are correct
               B  only the class : Class Top-5 is correct, Hit@3 and Joint Top-5 are not
               C  both wrong     : large object (area > 6.3%), none of the three is correct
  Fallback   : if a type has fewer than 3 candidates, up to 15 visible objects are allowed, then a shorter side of 5%.
  Choice     : at most one case per image and type, in random order with a fixed seed. The first candidate is used. It is skipped only for
               a recognizable face, plate or brand, a clearly wrong label, or a missing Flickr page, and the reason is noted.
               This is decided on the preview, which does not show the predictions. An image is used for one type only.
Usage:  python make_examples.py --out examples --roots DIR [DIR ...]
Output: {out}/candidates.json, {out}/preview.png, {out}/img/*.jpg and {out}.zip
"""
import argparse, hashlib, json, os, pickle, shutil, zipfile
import numpy as np, torch
import core, metrics, final_eval, detect_val2017
import splits as S, real_miss as R, run_real

CONF, SEED, EPOCHS, SEL_SEED = 0.25, 66, 20, 2030
OK_LICENSES = {4, 7, 8}
MIN_VIS, MAX_VIS, MIN_SIDE = 3, 10, 0.08
TYPES = {"A": "both right", "B": "class right, location wrong", "C": "both wrong (large object)"}


def scan(roots, names):
    """Walks the folders once and returns {name: [paths]}."""
    hit = {n: set() for n in names}
    for r in roots:
        for d, _, fs in os.walk(r):
            for n in set(names) & set(fs): hit[n].add(os.path.realpath(os.path.join(d, n)))
    return {n: sorted(v) for n, v in hit.items()}


def one(hit, name, need=True):
    v = hit[name]
    if not v:
        if need: raise SystemExit(f"NOT FOUND: {name}  (add the folder that contains this file to --roots; unpack zip files first)")
        return None
    if len(v) > 1 and len({hashlib.sha256(open(p, "rb").read()).hexdigest() for p in v}) > 1: raise SystemExit(f"DIFFERENT COPIES: {name}\n" + "\n".join(v))
    return v[0]


def classify(c, k):
    """Type of case k, or None. Ties can give fractional scores, so only exact 1 and 0 count."""
    c5, h3, j5 = c["cls5"][k], c["hit3"][k], c["j5"][k]
    if c5 == 1 and h3 == 1 and j5 == 1: return "A"
    if c5 == 1 and h3 == 0 and j5 == 0: return "B"
    lo, hi = R.SIZE_GROUPS["large"]
    if c5 == 0 and h3 == 0 and j5 == 0 and lo <= c["ysz"][k] <= hi: return "C"
    return None


def readable(B, n, j, gt_entry, det, person, max_vis=MAX_VIS, min_side=MIN_SIDE):
    w, h, anns = gt_entry; x1, y1, x2, y2 = B["gt"][n][j][4]
    if not MIN_VIS <= len(B["det"][n]) <= max_vis: return False
    if any(a[0] == person for a in anns) or any(int(d[5]) == person for d in det): return False
    return min(x2 - x1, y2 - y1) >= min_side * min(w, h)


def top_outputs(p, yc, names, cs):
    """p [20,nc] -> top 5 classes, top 5 pairs, top 3 cells for the target class (row and column start at 1)."""
    rc = lambda c: [int(c) // S.NCELL_C + 1, int(c) % S.NCELL_C + 1]
    s = metrics.class_scores(p[None], cs)[0]; nc = p.shape[1]; f = p.reshape(-1)
    return dict(classes=[[names[int(i)], float(s[i])] for i in s.topk(5).indices],
                pairs=[[names[int(i) % nc], rc(int(i) // nc), float(f[i])] for i in f.topk(5).indices],
                cells=[[rc(i), float(p[i, yc])] for i in p[:, yc].topk(3).indices])


def select(B, I, c, gt, dets, lic, person, n_each):
    miss = [(n, j) for n in range(len(B["ids"])) for j, f in enumerate(B["found"][n]) if not f]       # same order as make_instances('det')
    assert len(miss) == len(I["img"])
    for k, (n, j) in enumerate(miss): assert int(I["img"][k]) == n and B["gt"][n][j][:3] == (int(I["yc"][k]), int(I["yh"][k]), int(I["ysz"][k]))
    all_t = {t: [(k, n, j) for k, (n, j) in enumerate(miss) if classify(c, k) == t] for t in TYPES}
    cnt = dict(missed=len(miss), missed_no_trace=sum(not B["leak"][n][j] for n, j in miss)); out, used = {}, set()
    for q, t in enumerate(TYPES):
        clean = [x for x in all_t[t] if not B["leak"][x[1]][x[2]]]
        for mv, ms in ((MAX_VIS, MIN_SIDE), (15, MIN_SIDE), (15, 0.05)):
            rd = [x for x in clean if readable(B, x[1], x[2], gt[B["ids"][x[1]]], dets[B["ids"][x[1]]], person, mv, ms)]
            pool = [x for x in rd if lic[B["ids"][x[1]]] in OK_LICENSES]
            if len({x[1] for x in pool} - used) >= 3: break
        cnt[t] = dict(type=len(all_t[t]), no_trace=len(clean), readable=len(rd), licensed=len(pool), max_vis=mv, min_side=ms)
        pick = []
        for o in np.random.default_rng([SEL_SEED, q]).permutation(len(pool)):
            x = pool[o]
            if x[1] in used: continue
            used.add(x[1]); pick.append(x)
            if len(pick) == n_each: break
        out[t] = pick
    return out, cnt


def preview(items, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.patches import Rectangle; from PIL import Image
    cols = max(1, max(len(v) for v in items.values()))
    fig, axs = plt.subplots(len(items), cols, figsize=(4.2 * cols, 4.4 * len(items)), squeeze=False)
    for r, (t, v) in enumerate(items.items()):
        for q in range(cols):
            ax = axs[r][q]; ax.axis("off")
            if q >= len(v): continue
            e = v[q]; w, h = e["size"]; ax.imshow(Image.open(f"{out}/img/{e['file']}").convert("RGB"))
            for g in range(1, 5): ax.axvline(w * g / 5, color="white", lw=.4, alpha=.7)
            for g in range(1, 4): ax.axhline(h * g / 4, color="white", lw=.4, alpha=.7)
            for name, (x1, y1, x2, y2), _ in e["visible"]:
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#2F6FED", lw=1.5)); ax.text(x1, y1, name, fontsize=6, color="white", bbox=dict(fc="#2F6FED", ec="none", pad=.8))
            x1, y1, x2, y2 = e["target"]["box"]; ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="red", lw=2, ls="--"))
            ax.set_title(f"{t}{q + 1}   missed: {e['target']['class']}", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out}/preview.png", dpi=110); plt.close(fig)


def check_against_results(path, c, N, names_key=("yolov8m", CONF)):
    r = pickle.load(open(path, "rb")); assert r["meta"]["query_score"] == "noisyor"
    si = list(r["meta"]["seeds"]).index(SEED); sm, ind = r["results"][names_key]["det"]["all"]["q2"]["j5"]
    a = metrics.aggregate(c, N, "scene")["j5"]
    assert sm.shape[1] == N and abs(sm[si].sum() / ind.sum() - a[0].sum() / a[1].sum()) < 2e-3, "does not match the result file"
    assert np.allclose(ind, a[1]) and (np.abs(sm[si] - a[0]) > 1e-3).mean() < 0.005, "does not match the result file at scene level"
    print(f"check: q2 seed {SEED} Joint Top-5 = {100 * a[0].sum() / a[1].sum():.2f}, saved result = {100 * sm[si].sum() / ind.sum():.2f}", flush=True)


def run(a):
    roots = a.roots; dev = "cuda" if torch.cuda.is_available() else "cpu"
    if os.path.exists(a.out): raise SystemExit(f"{a.out} already exists; give a new folder name to --out")
    need = dict(man="coco_manifest.json", sec="coco_secondary.pkl", ann="instances_val2017.json", det="det_yolov8m.pkl", ck=f"{S.PROTOCOL}_coco_final_q2_s{SEED}.pt")
    print("searching for the files (can take a few minutes)...", flush=True)
    hit = scan(roots, list(need.values()) + ["real_coco.pkl", "000000000139.jpg"]); paths = {k: one(hit, v) for k, v in need.items()}; real = one(hit, "real_coco.pkl", need=False)
    for k, v in paths.items(): print(f"{k:4s} {v}", flush=True)
    man = json.load(open(paths["man"])); P = pickle.load(open(paths["sec"], "rb")); assert S._digest(P["ids"]) == man["sha256"]["secondary_test"]
    gt, names, files = detect_val2017.load_gt(paths["ann"]); nc = len(names)
    assert [P["names"][i] for i in range(nc)] == names, "class names do not match"
    print("ground truth check:", run_real.check_gt_matches_secondary(gt, P), "scenes are the same", flush=True)
    J = json.load(open(paths["ann"])); info = {im["id"]: im for im in J["images"]}; lic = {i: int(im.get("license", 0)) for i, im in info.items()}; licn = {l["id"]: l for l in J["licenses"]}
    dirs = [os.path.dirname(p) for p in hit[files[min(gt)]]] if files[min(gt)] in hit else []
    dirs = [x for x in dirs if set(files.values()) <= set(os.listdir(x))]
    if not dirs: raise SystemExit("NOT FOUND: folder with the 5000 val2017 photographs; add it to --roots")
    img_dir = dirs[0]
    d = pickle.load(open(paths["det"], "rb")); dets = d["dets"]; assert set(dets) >= set(gt) and d["meta"]["name"] == "yolov8m"
    print("detector:", d["meta"], flush=True)
    model = final_eval.load_models(os.path.dirname(paths["ck"]), "coco", "final", ["q2"], [SEED], nc, dev, EPOCHS, man)["q2"][SEED]; model.class_score = "noisyor"
    B = R.build(gt, dets, CONF, 2029, 1); I = R.make_instances(B, "det"); c = R.evaluate_instances(model, I, nc, dev)
    if real: check_against_results(real, c, len(B["ids"]))
    else: print("WARNING: real_coco.pkl not found, results were not compared", flush=True)
    picks, cnt = select(B, I, c, gt, dets, lic, names.index("person"), a.n)
    os.makedirs(f"{a.out}/img"); items = {}
    for t, v in picks.items():
        items[t] = []
        for k, n, j in v:
            i = B["ids"][n]; g = B["gt"][n][j]; im = info[i]
            with torch.no_grad(): p = model.removal_probs(I["X"][I["img"][k:k + 1]].to(dev), I["vis"][k:k + 1].to(dev))[0].cpu()
            shutil.copy(os.path.join(img_dir, files[i]), f"{a.out}/img/{files[i]}")
            items[t].append(dict(image_id=int(i), file=files[i], size=[int(gt[i][0]), int(gt[i][1])], n_missed=int(sum(not f for f in B["found"][n])),
                target=dict(cls=int(g[0]), **{"class": names[g[0]]}, cell=[g[1] // S.NCELL_C + 1, g[1] % S.NCELL_C + 1], size_bin=int(g[2]) + 1, box=[float(x) for x in g[4]]),
                visible=[[names[r[0]], [float(x) for x in r[4]], float(r[5])] for r in B["det"][n]],
                other_missed=[[names[r[0]], [float(x) for x in r[4]]] for q, (r, f) in enumerate(zip(B["gt"][n], B["found"][n])) if not f and q != j],
                ranks=dict(cls=float(c["crank"][k]), cell=float(c["hrank"][k]), joint=float(c["jrank"][k])), **top_outputs(p, int(g[0]), names, "noisyor"),
                license=licn.get(lic[i], {}), flickr_url=im.get("flickr_url"), flickr_page="https://www.flickr.com/photo.gne?id=" + os.path.basename(im.get("flickr_url") or "").split("_")[0], coco_url=im.get("coco_url")))
    json.dump(dict(rule=__doc__, seed=SEED, sel_seed=SEL_SEED, counts=cnt, detector=d["meta"], types=TYPES, items=items), open(f"{a.out}/candidates.json", "w"), ensure_ascii=False, indent=1, default=str)
    preview(items, a.out)
    z = a.out.rstrip("/") + ".zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for r_, _, fs in os.walk(a.out):
            for x in fs: f.write(os.path.join(r_, x), os.path.relpath(os.path.join(r_, x), a.out))
    print(f"missed objects {cnt['missed']}, without a trace {cnt['missed_no_trace']}")
    for t in TYPES: print(f"{t} ({TYPES[t]}): {cnt[t]['type']} -> without a trace {cnt[t]['no_trace']} -> readable {cnt[t]['readable']} -> license ok {cnt[t]['licensed']} | candidates {len(items[t])}", flush=True)
    print("done:", z, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--roots", nargs="+", default=["."]); ap.add_argument("--n", type=int, default=6)
    run(ap.parse_args())
