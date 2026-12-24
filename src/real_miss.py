"""Real misses (exploratory), library: objects in COCO val2017 that a detector actually missed.
No training, and the main test set is not used. The models are the final checkpoints, trained with one removed object.

Conditions, on the same images (at least one missed object, one found object and one detection):
  sim_sm   simulation with similar size: for every missed object, an object of the same size bin in the same image is hidden
  sim      simulation: as many random objects as were missed are hidden together (REPS repetitions); the other annotated objects are visible
  matched  real misses, clean context: the missed objects are hidden and the found objects are visible with their annotations
  det      real misses, detector context: the missed objects are hidden and the detections are visible, false alarms and wrong classes included
Matching: same class, IoU >= 0.5, in order of confidence, one to one. An unmatched object counts as missed, even if it was found with a wrong class.
Main configuration, fixed in advance: first detector, confidence 0.25, condition det. The others are sensitivity checks.
"""
import numpy as np, torch
import core, metrics
import splits as S

IOU_THR = 0.5
SIZE_GROUPS = {"small": (1, 3), "medium": (4, 6), "large": (7, 9)}      # size bins (EDGES): small < 0.4%, medium 0.4-6.3%, large > 6.3% of the image area


def gt_objects(gt_entry):
    """(w, h, [(cls, x, y, bw, bh, iscrowd)]) -> rows (cls, cell, size, area, box_xyxy), same rules and order as splits.load_coco_scenes.
    None if fewer than 2 objects remain."""
    w, h, anns = gt_entry
    rows = []
    for c, x, y, bw, bh, crowd in anns:
        if crowd: continue
        r = S.box_to_row(c, (x, y, bw, bh), w, h)
        if r is not None: rows.append(r + ((x, y, x + bw, y + bh),))
    if len(rows) < 2: return None
    return sorted(rows, key=lambda r: -r[3])[:S.MAX_OBJ]


def det_objects(det, w, h, conf):
    """Detections [n,6] (x1,y1,x2,y2,confidence,class) -> confidence >= conf, same object rules, the 30 largest. One object is enough."""
    rows = []
    for x1, y1, x2, y2, cf, c in det:
        if cf < conf: continue
        r = S.box_to_row(int(c), (float(x1), float(y1), float(x2 - x1), float(y2 - y1)), w, h)
        if r is not None: rows.append(r + ((float(x1), float(y1), float(x2), float(y2)), float(cf)))
    return sorted(rows, key=lambda r: -r[3])[:S.MAX_OBJ]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / u) if u > 0 else 0.0


def match(gt_rows, det, conf, thr=IOU_THR):
    """Matches the raw detections (confidence >= conf, before the size rule) to the annotated objects. Returns found[len(gt_rows)], n_det_total, n_det_matched.
    Same class, IoU >= thr, greedy in order of confidence, each object and each detection at most once."""
    keep = [d for d in det if d[4] >= conf]
    keep.sort(key=lambda d: -d[4])
    found = [False] * len(gt_rows); used = [False] * len(keep)
    for j, d in enumerate(keep):
        best, bi = -1.0, -1
        for i, g in enumerate(gt_rows):
            if found[i] or g[0] != int(d[5]): continue
            v = iou([float(t) for t in d[:4]], g[4])
            if v >= thr and v > best: best, bi = v, i      # highest IoU; for ties the larger object comes first
        if bi >= 0: found[bi] = True; used[j] = True
    return found, len(keep), int(sum(used))


LEAK_IOU = 0.3


def leaked(g, det, conf, w, h):
    """Does a missed object leave a trace: a visible detection (confidence >= conf) of any class with IoU >= 0.3, or one of the same class centered in the same cell.
    The model may then see the hidden object itself or a close copy of it."""
    for d in det:
        if d[4] < conf: continue
        box = [float(t) for t in d[:4]]
        if iou(box, g[4]) >= LEAK_IOU: return True
        if int(d[5]) == g[0]:
            r = S.box_to_row(g[0], (box[0], box[1], box[2] - box[0], box[3] - box[1]), w, h)
            if r is not None and r[1] == g[1]: return True
    return False


def build(gt, dets, conf, rng_seed, reps, ids=None):
    """Builds the image-level data for one configuration (detector, threshold).
    Returns dict(ids, Xg [N,30,3] annotations, Vg, Xd [N,30,3] detections, Vd, found, stats).
    Images without a valid scene, without a miss, without a found object or without a detection are left out and counted."""
    ids = sorted(gt) if ids is None else ids
    out = dict(ids=[], gt=[], det=[], found=[], leak=[])
    st = dict(n_images=len(ids), n_no_scene=0, n_no_miss=0, n_all_missed=0, n_no_det_rows=0, n_eligible=0,
              gt_objects=0, gt_found=0, found_by_group={g: [0, 0] for g in SIZE_GROUPS}, n_det=0, n_det_matched=0)
    for i in ids:
        w, h, _ = gt[i]; rows = gt_objects(gt[i])
        if rows is None: st["n_no_scene"] += 1; continue
        found, nd, nm = match(rows, dets[i], conf)
        m = len(rows) - sum(found)
        st["gt_objects"] += len(rows); st["gt_found"] += sum(found); st["n_det"] += nd; st["n_det_matched"] += nm
        for r, f in zip(rows, found):
            for g, (lo, hi) in SIZE_GROUPS.items():
                if lo <= r[2] <= hi: st["found_by_group"][g][0] += int(f); st["found_by_group"][g][1] += 1
        if m == 0: st["n_no_miss"] += 1; continue
        if m == len(rows): st["n_all_missed"] += 1; continue
        drows = det_objects(dets[i], w, h, conf)
        if not drows: st["n_no_det_rows"] += 1; continue
        out["ids"].append(i); out["gt"].append(rows); out["det"].append(drows); out["found"].append(found)
        out["leak"].append([False if f else leaked(g, dets[i], conf, w, h) for g, f in zip(rows, found)])
    st["n_eligible"] = len(out["ids"])
    arr = lambda rows_list: [np.array([r[:3] for r in rows], dtype=np.int16) for rows in rows_list]
    out["Xg"], out["Vg"] = core.pad_scenes(arr(out["gt"]))
    out["Xd"], out["Vd"] = core.pad_scenes(arr(out["det"]))
    st["n_miss"] = int(sum(1 for fl in out["found"] for f in fl if not f)); st["n_miss_leak"] = int(sum(1 for lk in out["leak"] for x in lk if x))
    out["stats"] = st; out["seed"] = rng_seed; out["reps"] = reps
    return out


def _pick_size_matched(rows, miss, rng):
    """For every missed object, one annotated object of the same size bin (or the nearest one), without repetition."""
    chosen = []
    for j in miss:
        b = rows[j][2]; pool = [k for k in range(len(rows)) if k not in chosen]
        d = [abs(rows[k][2] - b) for k in pool]; best = [k for k, x in zip(pool, d) if x == min(d)]
        chosen.append(int(rng.choice(best)))
    return sorted(chosen)


def make_instances(B, cond):
    """Cases for one condition: scenes, image index, visible mask, target class, cell and size, scene index, trace flag and number of misses in the image.
    Every hidden object is one case, and the other hidden objects are not visible either.
    sim: random objects, as many as were missed; sim_sm: one random object of the same size bin for every missed object.
    The trace flag has a meaning only for real misses (0 in the simulations)."""
    N = len(B["ids"]); X = B["Xd"] if cond == "det" else B["Xg"]
    img, vis, yc, yh, ysz, sc, lk, mm = [], [], [], [], [], [], [], []
    for n in range(N):
        found, rows = B["found"][n], B["gt"][n]; L = len(rows); miss = [j for j in range(L) if not found[j]]
        if cond in ("sim", "sim_sm"):
            for rep in range(B["reps"]):
                rng = np.random.default_rng([B["seed"], int(B["ids"][n]), rep, 1 if cond == "sim_sm" else 0])
                hid = sorted(rng.choice(L, len(miss), replace=False).tolist()) if cond == "sim" else _pick_size_matched(rows, miss, rng)
                v = np.ones(core.L3, bool); v[L:] = False; v[hid] = False
                for j in hid: img.append(n); vis.append(v); yc.append(rows[j][0]); yh.append(rows[j][1]); ysz.append(rows[j][2]); sc.append(n); lk.append(False); mm.append(len(miss))
        else:
            if cond == "matched": v = np.array(list(found) + [False] * (core.L3 - L), dtype=bool)
            else: v = B["Vd"][n].numpy().copy()
            for j in miss: img.append(n); vis.append(v); yc.append(rows[j][0]); yh.append(rows[j][1]); ysz.append(rows[j][2]); sc.append(n); lk.append(B["leak"][n][j]); mm.append(len(miss))
    t = lambda a, dt: torch.tensor(np.array(a), dtype=dt)
    return dict(X=X, img=t(img, torch.long), vis=t(np.stack(vis), torch.bool), yc=t(yc, torch.long), yh=t(yh, torch.long), ysz=t(ysz, torch.long), scene=t(sc, torch.long),
                leak=t(lk, torch.long), m=t(mm, torch.long))


@torch.no_grad()
def evaluate_instances(model, I, nc, device, chunk=1024, class_score=None):
    """Same metrics as metrics.evaluate_cases, with a given visible mask."""
    model.eval()
    out = {}
    def put(k, v): out.setdefault(k, []).append(v.detach().cpu().float().numpy())
    X = I["X"].to(device)
    for i in range(0, len(I["img"]), chunk):
        sl = slice(i, i + chunk)
        img, vis = I["img"][sl].to(device), I["vis"][sl].to(device)
        yc, yh = I["yc"][sl].to(device), I["yh"][sl].to(device)
        Xb = X[img]
        p = model.removal_probs(Xb, vis)
        for k, v in metrics.case_metrics(p, yc, yh, core.visible_class_mask(Xb, vis, nc), class_score or model.class_score).items(): put(k, v)
        put("scene", I["scene"][sl].double()); put("ysz", I["ysz"][sl].double()); put("yc", I["yc"][sl].double()); put("yh", I["yh"][sl].double())
        put("leak", I["leak"][sl].double()); put("m", I["m"][sl].double())
    return {k: np.concatenate(v) for k, v in out.items()}


def group_masks(cases):
    ysz, lk, m = cases["ysz"], cases["leak"], cases["m"]
    g = {n: (ysz >= lo) & (ysz <= hi) for n, (lo, hi) in SIZE_GROUPS.items()}
    g["strict"] = lk == 0                 # only real misses without a trace
    g["m1"] = m == 1; g["m2p"] = m >= 2
    return g


def aggregate_groups(cases, N):
    """Scene-weighted means for 'all', the size groups, 'strict' (no trace), 'm1' and 'm2p' (1 or at least 2 misses in the image). Images without a case in a group get indicator 0."""
    res = {"all": metrics.aggregate(cases, N, "scene")}
    for g, msk in group_masks(cases).items():
        res[g] = metrics.aggregate({k: v[msk] for k, v in cases.items()}, N, "scene") if msk.any() else None
    return res
