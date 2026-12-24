"""Real misses, addition (exploratory): the detector's own low-confidence detections, LMOD+, and both together.
No training, YOLO is not run again, and the test set is not touched. Same targets as in run_real.py (YOLOv8m, threshold 0.25, condition det).

Rule, fixed before the results were seen:
  Candidates : detections with 0.05 <= confidence < 0.25 (0.05 is the lowest value that was saved). Class, cell and size follow the usual rules (area < 0.05% is dropped).
               A candidate that overlaps a visible detection of the same class with IoU >= 0.5 repeats a found object and is dropped (kept in the 'det_raw' row).
  det        : a (cell, class) pair gets the highest confidence of its candidates, and a class the highest value over the cells. Pairs without a candidate get 0,
               and ties count with their expected value, as for the other methods. 'det_strict' gives no credit to an answer without a candidate.
  det+X      : candidates come first, ordered by confidence x probability of X; the other pairs (classes, cells) follow in the order of X. Nothing is tuned.
               X is LMOD+ (q2, five seeds) or the best simple combination.
  det|X      : candidates keep their order by confidence, and X fills the remaining places.
  Main differences (j5, all misses): (1) LMOD+ - det, (2) det+LMOD+ - det. Control: det+LMOD+ - det+simple. The rest is descriptive.
  Groups     : 'has_cand' = a candidate of the right class with IoU >= 0.5; 'no_cand' = no candidate of the right class in the image, so det gets only the credit for ties.
  Limits     : nothing below 0.05 was saved. Candidates with a wrong class on a found object stay in the list. The limit of 30 objects is not applied to the candidates.
               Images in which everything was missed are left out, as in the main experiment. With five or more candidate pairs, the Joint Top-5 of det+X only reorders them.
Usage: python recheck_lowconf.py --out lowconf --roots DIR [DIR ...]
Output: {out}/lowconf_coco.pkl, {out}/tables_lowconf.md, {out}.zip
"""
import argparse, json, os, pickle, shutil, tempfile, time
import numpy as np, torch
import baselines, core, detect_val2017, final_eval, metrics, real_miss as R, tables_real as T
import splits as S
from make_examples import one, scan

LOW, CONF, SEEDS, EPOCHS, SIM_SEED, DUP_IOU = 0.05, 0.25, [66, 67, 68, 69, 70], 20, 2029, 0.5
KEYS = ["cls5", "hit3", "j5"]
LAB = {"det": "Low-confidence detections", "det_raw": "  same, repeated detections kept", "det_strict": "  same, no credit for ties", "q2": "LMOD+", "simple": "Best simple combination",
       "det+q2": "Detections + LMOD+ (reordered)", "det+simple": "Detections + best simple (reordered)", "det|q2": "Detections, rest filled by LMOD+", "det|simple": "Detections, rest filled by best simple"}


def candidates(det, w, h):
    """One image: [(class, cell, confidence, box, repeats a visible detection)]."""
    vis = [d for d in det if d[4] >= CONF]; out = []
    for d in det:
        if not LOW <= d[4] < CONF: continue
        box = tuple(float(t) for t in d[:4]); r = S.box_to_row(int(d[5]), (box[0], box[1], box[2] - box[0], box[3] - box[1]), w, h)
        if r is None: continue
        dup = any(int(v[5]) == int(d[5]) and R.iou([float(t) for t in v[:4]], box) >= DUP_IOU for v in vis)
        out.append((r[0], r[1], float(d[4]), box, dup))
    return out


def det_matrix(cands, nc, drop_dup=True):
    """[N,20,nc]: highest candidate confidence of each pair, 0 without a candidate."""
    D = torch.zeros(len(cands), core.NCELL, nc)
    for n, cs in enumerate(cands):
        for c, g, s, _, dup in cs:
            if not (drop_dup and dup): D[n, g, c] = max(float(D[n, g, c]), s)
    return D


def score(pair, cls, yc, yh, strict=False):
    """Pair scores [B,20,nc] and class scores [B,nc] -> cls5, hit3, j5 with metrics.topk_hit."""
    B, nc = len(yc), pair.shape[2]; ar = torch.arange(B, device=pair.device); pc = pair[ar, :, yc]; flat = pair.reshape(B, -1); jt = yh * nc + yc
    m = dict(cls5=metrics.topk_hit(cls, yc, 5), hit3=metrics.topk_hit(pc, yh, 3), j5=metrics.topk_hit(flat, jt, 5))
    if strict: m = dict(cls5=m["cls5"] * (cls[ar, yc] > 0), hit3=m["hit3"] * (pc[ar, yh] > 0), j5=m["j5"] * (flat[ar, jt] > 0))
    return m


def merge(D, P, rerank):
    """2 + (confidence x P, or confidence) where there is a candidate, P elsewhere. P is scaled to at most 1 per image, which keeps its order."""
    D, P = D.double(), P.double()                                   # float32 loses small differences near 2
    P = P / P.flatten(1).amax(1).view(-1, *[1] * (P.dim() - 1)).clamp(min=1e-300)
    return torch.where(D > 0, 2 + (D * P if rerank else D), P)


def agg(m, I, masks, N):
    sc = I["scene"].numpy(); out = {}
    for g, k in masks.items():
        r = {}
        for key, v in m.items():
            sm, cn = np.zeros(N), np.zeros(N); np.add.at(sm, sc[k], v[k]); np.add.at(cn, sc[k], 1.0)
            r[key] = (np.divide(sm, cn, out=np.zeros(N), where=cn > 0), (cn > 0).astype(float))
        out[g] = r
    return out


def group_masks(B, I, cands):
    lk, ysz = I["leak"].numpy(), I["ysz"].numpy(); has, none = [], []
    for n in range(len(B["ids"])):
        for j, f in enumerate(B["found"][n]):
            if f: continue
            g = B["gt"][n][j]; same = [c for c in cands[n] if c[0] == g[0] and not c[4]]; ov = any(R.iou(c[3], g[4]) >= R.IOU_THR for c in same)
            has.append(ov); none.append(not same)
    M = {"all": np.ones(len(lk), bool), "strict": lk == 0}
    M.update({s: (ysz >= lo) & (ysz <= hi) for s, (lo, hi) in R.SIZE_GROUPS.items()}); M["has_cand"], M["no_cand"] = np.array(has), np.array(none)
    assert all(len(v) == len(I["img"]) for v in M.values())
    return M


@torch.no_grad()
def run_all(models, simple, B, I, D, Draw, masks, nc, dev, chunk=512):
    N = len(B["ids"]); X = I["X"].to(dev); K = len(I["img"]); acc = {}
    def put(name, seed, m): 
        for k, v in m.items(): acc.setdefault((name, seed), {}).setdefault(k, []).append(v.float().cpu().numpy())
    for i in range(0, K, chunk):
        sl = slice(i, i + chunk); img = I["img"][sl]; yc, yh = I["yc"][sl].to(dev), I["yh"][sl].to(dev); vis = I["vis"][sl].to(dev); d, dr = D[img].to(dev), Draw[img].to(dev); dc = d.amax(1)
        put("det", 0, score(d, dc, yc, yh)); put("det_strict", 0, score(d, dc, yc, yh, True)); put("det_raw", 0, score(dr, dr.amax(1), yc, yh))
        for name, ms in (("q2", models), ("simple", {0: simple})):
            for sd, m in ms.items():
                p = m.removal_probs(X[img.to(dev)], vis); s = metrics.class_scores(p, m.class_score)
                put(name, sd, score(p, s, yc, yh))
                put("det+" + name, sd, score(merge(d, p, True), merge(dc, s, True), yc, yh)); put("det|" + name, sd, score(merge(d, p, False), merge(dc, s, False), yc, yh))
    cases = {k: {m: np.concatenate(v) for m, v in r.items()} for k, r in acc.items()}; res = {}
    for g in masks: res[g] = {}
    for name in LAB:
        per = [agg(cases[(name, sd)], I, masks, N) for (n_, sd) in cases if n_ == name]
        for g in masks: res[g][name] = final_eval.stack([p[g] for p in per])
    return res, cases


def vd(a, b, B, share):
    """T.vdiff, but with shared seeds, since both sides can use the same model (det+LMOD+ and LMOD+)."""
    if not share: return T.vdiff(a, b, B)
    if T.empty(a, b): return "-"
    d = T.bdiff(a, b, B, share=True); return f"{T.fmt(d, T.point(a) - T.point(b))[0]} {metrics.verdict(d)[0]}"


def report(res, cases, stats, masks, I, names, path, B):
    A = res["all"]; L = ["# Low-confidence detections (COCO val2017, YOLOv8m, exploratory)", "", "Images and seeds are drawn together. " + T.RULE, ""]
    L += ["## 0. Counts", "", T.table(["Item", "Value"], [[k, str(v)] for k, v in stats.items()])]
    hd = ["Method", "Class Top-5", "Hit@3", "Joint Top-5"]
    for g, t in (("all", "All misses"), ("strict", "No trace left (threshold 0.25)"), ("small", "Small"), ("medium", "Medium"), ("large", "Large"), ("has_cand", "WITH an overlapping low-confidence candidate of the right class"), ("no_cand", "WITHOUT a low-confidence candidate of the right class (det gets only the credit for ties)")):
        L += [f"## {t} ({int(masks[g].sum())} objects)", "", T.table(hd, [[LAB[m]] + [T.cell(res[g][m][k], B) for k in KEYS] for m in LAB])]
    L += ["## Differences (points)", "", "Difference = first - second; 'q2' in the decision rule stands for the first one. In each group, the first two rows are the main comparisons and the third is the control; the rest is descriptive.", ""]; rows = []
    for a, b in (("q2", "det"), ("det+q2", "det"), ("det+q2", "det+simple"), ("det+q2", "q2"), ("det|q2", "det"), ("det|q2", "det|simple"), ("q2", "simple"), ("q2", "det_raw")):
        for g in ("all", "strict", "large"): rows.append([f"{LAB[a].strip()} - {LAB[b].strip()}", g] + [vd(res[g][a][k], res[g][b][k], B, (a, b) == ("det+q2", "q2")) for k in KEYS])
    rows.sort(key=lambda r: ["all", "strict", "large"].index(r[1])); L += [T.table(["Difference", "Group", "Class Top-5", "Hit@3", "Joint Top-5"], rows)]
    lg = masks["large"]; yc = I["yc"].numpy(); q = {k: np.mean([cases[("q2", s)][k] for s in SEEDS], 0) for k in KEYS}; b = cases[("simple", 0)]; rows = []
    for c in sorted(set(yc[lg]), key=lambda c: -(yc[lg] == c).sum())[:12]:
        m = lg & (yc == c); rows.append([names[c], str(int(m.sum())), f"{100 * m.sum() / lg.sum():.1f}"] + [T.pct(float(x[k][m].mean())) for k in KEYS for x in (q, b)])
    L += ["## Large missed objects: the 12 most frequent classes (every object has equal weight, no intervals, descriptive)", "", T.table(["Class", "Objects", "Share %", "Class Top-5 LMOD+", "simple", "Hit@3 LMOD+", "simple", "Joint LMOD+", "simple"], rows)]
    open(path, "w", encoding="utf-8").write("\n".join(L)); return "\n".join(L)


def check_saved(res, R_, ep):
    d = R_["results"][("yolov8m", CONF)]["det"]; assert list(R_["meta"]["seeds"]) == SEEDS
    print(f"saved choice: {R_['meta']['best_combo']}, epoch {R_['meta']['logreg_epoch']} | epoch now {ep}")
    for g in ("all", "strict", "large"):
        for mine, old in (("q2", "q2"), ("simple", "Best simple combination")):
            for k in KEYS:
                a, b = T.point(res[g][mine][k]), T.point(d[g][old][k]); tol = 2e-3 if mine == "q2" else 5e-3
                print(f"check {g:6s} {mine:6s} {k:4s}: now {100 * a:.2f}  saved {100 * b:.2f}")
                if mine == "q2": assert abs(a - b) < tol, "does not match the saved result"
                elif abs(a - b) >= tol: print("   WARNING: the simple method was refitted, difference from the saved one", round(100 * (a - b), 2), "points")


def run(a):
    a.out = a.out.rstrip("/"); t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"; print("device:", dev, flush=True)
    if os.path.exists(a.out): raise SystemExit(f"{a.out} already exists; give a new folder name to --out")
    base = [f"{S.PROTOCOL}_coco_final_q2_s{s}" for s in SEEDS]; need = ["coco_manifest.json", "coco_trainval.pkl", "coco_secondary.pkl", "instances_val2017.json", "det_yolov8m.pkl", "real_coco.pkl"] + [b + e for b in base for e in (".pt", ".json")]
    print("searching for the files (can take a few minutes)...", flush=True); hit = scan(a.roots, need); P = {n: one(hit, n) for n in need}
    man = json.load(open(P["coco_manifest.json"])); assert man["protocol"] == S.PROTOCOL
    TV = pickle.load(open(P["coco_trainval.pkl"], "rb")); nc = len(TV["names"]); sec = pickle.load(open(P["coco_secondary.pkl"], "rb"))
    assert S._digest(TV["train_ids"]) == man["sha256"]["train"] and S._digest(TV["val_ids"]) == man["sha256"]["val"] and S._digest(sec["ids"]) == man["sha256"]["secondary_test"], "does not match the manifest"
    gt, names, _ = detect_val2017.load_gt(P["instances_val2017.json"]); assert list(names) == [TV["names"][i] for i in range(nc)], "class names do not match"
    import run_real; run_real.check_gt_matches_secondary(gt, sec)
    dj = pickle.load(open(P["det_yolov8m.pkl"], "rb")); dets = dj["dets"]; assert set(dets) >= set(gt) and dj["meta"].get("conf_floor", LOW) <= LOW + 1e-9, "the lowest saved confidence is above 0.05"
    ck = tempfile.mkdtemp()
    for b in base:
        for e in (".pt", ".json"): os.symlink(P[b + e], f"{ck}/{b}{e}")
    models = final_eval.load_models(ck, "coco", "final", ["q2"], SEEDS, nc, dev, EPOCHS, man)["q2"]; [setattr(m, "class_score", "noisyor") for m in models.values()]
    print(f"models ready ({time.time() - t0:.0f} s); fitting the simple method", flush=True)
    tr, va = core.pad_scenes(TV["train"], dev), core.pad_scenes(TV["val"], dev); _, combos, ep = baselines.all_baselines(TV["train"], tr, va, nc, dev, max_epochs=50)
    sv = {n: metrics.means(metrics.evaluate(b, va[0], va[1], nc, dev))["j5"] for n, b in combos.items()}; R_ = pickle.load(open(P["real_coco.pkl"], "rb")); best = R_["meta"]["best_combo"]; print("simple method (saved):", best, "| best on validation now:", max(sv, key=sv.get))
    B = R.build(gt, dets, CONF, SIM_SEED, 1); I = R.make_instances(B, "det"); cands = [candidates(dets[i], *gt[i][:2]) for i in B["ids"]]
    st = R_["meta"]["stats"][("yolov8m", CONF)]; assert (len(B["ids"]), len(I["img"])) == (st["n_eligible"], st["n_miss"]), "the targets differ from the saved experiment"
    assert dj["meta"] == R_["meta"]["det_meta"]["yolov8m"] and R_["meta"]["query_score"] == "noisyor", "detections or scoring rule differ from the saved experiment"
    D, Draw = det_matrix(cands, nc), det_matrix(cands, nc, False); masks = group_masks(B, I, cands)
    print(f"images {len(B['ids'])}, missed objects {len(I['img'])}; evaluating", flush=True)
    res, cases = run_all(models, combos[best], B, I, D, Draw, masks, nc, dev); check_saved(res, R_, ep)
    na = [sum(not c[4] for c in cs) for cs in cands]; K = len(I["img"]); f = lambda m: f"{int(m.sum())} ({100 * m.mean():.1f}%)"; yc, yh = I["yc"], I["yh"]; pr = (D[I["img"], yh, yc] > 0).numpy(); cl = (D.amax(1)[I["img"], yc] > 0).numpy()
    stats = {"images": len(B["ids"]), "missed objects": K, "candidates (repeated ones dropped)": sum(na), "dropped repetitions": sum(c[4] for cs in cands for c in cs), "candidates per image, mean / median": f"{np.mean(na):.1f} / {np.median(na):.0f}", "images without a candidate": int(sum(x == 0 for x in na)),
             "candidate of the right class": f(cl), "candidate of the right class in the right cell": f(pr), "candidate of the right class, IoU >= 0.5": f(masks["has_cand"]), "no candidate of the right class": f(masks["no_cand"]), "candidate with IoU >= 0.5 among misses without a trace": f(masks["has_cand"][masks["strict"]])}
    os.makedirs(a.out); keep = {k: {m: v.astype(np.float32) for m, v in r.items()} for k, r in cases.items()}
    pickle.dump(dict(results=res, cases=keep, masks=masks, inst={k: I[k].numpy() for k in ("scene", "yc", "yh", "ysz", "leak", "m")}, ids=B["ids"], stats=stats, names=list(names), meta=dict(exploratory=True, rule=__doc__, low=LOW, conf=CONF, best_combo=best, logreg_epoch=ep, seeds=SEEDS, det_meta=dj["meta"])), open(f"{a.out}/lowconf_coco.pkl", "wb"))
    print(f"results saved ({time.time() - t0:.0f} s); computing intervals", flush=True)
    txt = report(res, cases, stats, masks, I, names, f"{a.out}/tables_lowconf.md", a.boot); shutil.make_archive(a.out, "zip", a.out); print(txt); print(f"done: {a.out}.zip ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--roots", nargs="+", default=["."]); ap.add_argument("--boot", type=int, default=5000)
    run(ap.parse_args())
