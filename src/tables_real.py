"""Tables for the real misses (exploratory). Usage: python tables_real.py OUT_REAL/real_coco.pkl OUT.md [B]
95% intervals without correction. The primary comparison, fixed in advance, is q2 - best simple method, j5, condition det, first detector, threshold 0.25.
Differences between q2 and another method use the wording of the main tables. For the same model in two conditions, only whether the interval contains 0 is reported.
Both sides of a difference share the drawn scenes, and also the drawn seeds when they are the same model."""
import sys, pickle
import numpy as np
import metrics

KEYS = ["j5", "hit3", "cls5", "mrr"]
MODELS = ["q2", "q1", "seq", "ds", "d1", "d2", "Best simple combination", "Frequency", "Random"]
BASE = "Best simple combination"
COND = {"sim": "Simulation (as many random objects)", "sim_sm": "Simulation, similar size", "matched": "Real misses, clean context", "det": "Real misses, detector output as context"}
RULE = ("Decision rule (q2 against another method, in this order): interval above 0 = better ('by less than 1 point' if the upper bound is below 1 point); below 0 = worse; "
        "contains 0 and lies within ±1 point = practically equal; otherwise no difference detected. 95% intervals without correction.")


def pct(x): return f"{100 * x:.1f}"
def point(r): return float((r[0].sum(1) / r[1].sum()).mean())
MIN_SCENES = 30


def empty(*rs): return any(r is None or (r[1] > 0).sum() < MIN_SCENES for r in rs)      # no interval for groups with very few images


def cell(r, B):
    if empty(r): return "-"
    ci = np.percentile(metrics.boot(r[0], r[1], B, 0), [2.5, 97.5]); return f"{pct(point(r))} [{pct(ci[0])}, {pct(ci[1])}]"


def _val(r, da, sc): return (r[0][da][:, sc].sum(1) / r[1][sc].sum()).mean()


def bdiff(a, b, B, seed=1, share=False):
    """a - b with shared scenes. share=True also shares the seeds (same model in two conditions)."""
    rng = np.random.default_rng(seed); N = a[0].shape[1]; out = np.empty(B)
    for i in range(B):
        sc = rng.integers(0, N, N); da = rng.integers(0, a[0].shape[0], a[0].shape[0])
        db = da if share else rng.integers(0, b[0].shape[0], b[0].shape[0])
        out[i] = _val(a, da, sc) - _val(b, db, sc)
    return out


def dd(q1, b1, q2, b2, B, seed=2):
    """(q1 - b1) - (q2 - b2): change of the advantage between two conditions. q1 and q2 are the same model (shared seeds), b1 and b2 have one seed."""
    rng = np.random.default_rng(seed); N = q1[0].shape[1]; out = np.empty(B)
    for i in range(B):
        sc = rng.integers(0, N, N); da = rng.integers(0, q1[0].shape[0], q1[0].shape[0]); db1, db2 = rng.integers(0, b1[0].shape[0], b1[0].shape[0]), rng.integers(0, b2[0].shape[0], b2[0].shape[0])
        out[i] = (_val(q1, da, sc) - _val(b1, db1, sc)) - (_val(q2, da, sc) - _val(b2, db2, sc))
    return out


def fmt(d, pt):
    lo, hi = np.percentile(d, [2.5, 97.5]); return f"{100 * pt:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]", lo, hi


def vdiff(a, b, B):
    """q2 - other method, with the decision rule."""
    if empty(a, b): return "-"
    d = bdiff(a, b, B); v, lo, hi = metrics.verdict(d); return f"{fmt(d, point(a) - point(b))[0]} {v}"


def xdiff(a, b, B):
    """Difference between two conditions for the same model: does the interval contain 0?"""
    if empty(a, b): return "-"
    d = bdiff(a, b, B, share=True); s, lo, hi = fmt(d, point(a) - point(b)); return f"{s} {'excludes 0' if lo > 0 or hi < 0 else 'contains 0'}"


def table(head, rows):
    return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"


def main(path, out, B=5000):
    R = pickle.load(open(path, "rb")); res, meta = R["results"], R["meta"]
    prim = tuple(meta["primary"]); r = res[prim]; L = []
    L += ["# Real misses (COCO val2017, exploratory)", "",
          "EXPLORATORY: not part of the six main tests; secondary set, 95% intervals without correction. The results are means over 5 training seeds.", "", RULE, "",
          f"Main configuration, fixed in advance: detector {prim[0]}, confidence threshold {prim[1]}, condition 'det'. Primary comparison: q2 - best simple method, j5 (section 3). The other detector and thresholds are sensitivity checks. Matching: same class, IoU >= {meta['iou_thr']}; repetitions of the simulation {meta['reps']}. Bootstrap B = {B}.", ""]
    L += ["## 1. Detector and case counts", ""]
    rows = []
    for (n, c), st in meta["stats"].items():
        fb = st["found_by_group"]; rg = lambda g: pct(fb[g][0] / max(fb[g][1], 1))
        rows.append([n, str(c), str(st["n_images"] - st["n_no_scene"]), str(st["gt_objects"]), pct(st["gt_found"] / st["gt_objects"]), f"{rg('small')} / {rg('medium')} / {rg('large')}",
                     pct(st["n_det_matched"] / max(st["n_det"], 1)), str(st["n_eligible"]), f"{st['n_no_miss']} / {st['n_all_missed']} / {st['n_no_det_rows']}", f"{st['n_miss']}", pct(st["n_miss_leak"] / max(st["n_miss"], 1))])
    L.append(table(["Detector", "Threshold", "Scenes", "Objects", "Found %", "Found % (small/medium/large)", "Precision (against the filtered annotations) %", "Eligible images", "Excluded: none missed / all missed / no detection", "Missed objects", "Misses with a trace %"], rows))
    L += ["Eligible images have at least one missed object, one found object and one detection. Images in which everything was missed are left out. An object is missed if no detection of the same class has IoU >= 0.5 with it, so objects found with a wrong class or a poor box count as missed. The last column gives the share of misses with a trace: a detection of any class with IoU >= 0.3, or one of the same class centered in the same cell. Precision is specific to this protocol, because crowd regions and very small objects are not in the annotations used here.", ""]
    L += [f"## 2. Main configuration ({prim[0]}, threshold {prim[1]}): models and conditions (%, mean [95% interval])", ""]
    for cond in ("sim", "sim_sm", "matched", "det"):
        L += [f"### {COND[cond]}", "", table(["Model"] + KEYS, [[m] + [cell(r[cond]["all"][m][k], B) for k in KEYS] for m in MODELS if m in r[cond]["all"]])]
    L += ["## 3. Primary comparison and the advantage in each condition (q2 - best simple method; points [95% interval], decision)", "",
          "Primary: j5, condition det. The other rows and metrics are descriptive.", ""]
    rows = []
    for k in ("j5", "hit3", "cls5"):
        rows.append([k] + [vdiff(r[c]["all"]["q2"][k], r[c]["all"][BASE][k], B) for c in ("sim", "sim_sm", "matched", "det")])
    L += [table(["Metric"] + [COND[c] for c in ("sim", "sim_sm", "matched", "det")], rows)]
    rows = []
    for k in ("j5", "hit3", "cls5"):
        a = r["det"]["all"]; s = r["sim_sm"]["all"]
        d = dd(a["q2"][k], a[BASE][k], s["q2"][k], s[BASE][k], B); pt = (point(a["q2"][k]) - point(a[BASE][k])) - (point(s["q2"][k]) - point(s[BASE][k])); t, lo, hi = fmt(d, pt)
        rows.append([k, t, "excludes 0" if lo > 0 or hi < 0 else "contains 0"])
    L += ["Change in the advantage: (q2 - best simple) on real misses (det) minus the same difference in the simulation with similar size. Below zero, the advantage is smaller on real misses.", "", table(["Metric", "Change (det - sim_sm) [95% interval]", "Interval"], rows)]
    L += ["## 4. Differences between conditions for the same model (points [95% interval]; against the simulation with similar size, descriptive)", ""]
    rows = []
    for m in ("q2", BASE, "seq", "d1"):
        for k in ("j5", "hit3", "cls5"):
            rows.append([m, k, xdiff(r["matched"]["all"][m][k], r["sim_sm"]["all"][m][k], B), xdiff(r["det"]["all"][m][k], r["sim_sm"]["all"][m][k], B), xdiff(r["det"]["all"][m][k], r["matched"]["all"][m][k], B)])
    L += [table(["Model", "Metric", "Clean context - sim_sm", "Detector output - sim_sm", "Detector output - clean context"], rows),
          "These differences are descriptive. The missed and the simulated objects are matched by size only, and the visible context changes as well: found objects only in the clean condition, false alarms and shifted boxes in the detector condition. With the detector output, a miss with a trace can leave the target or a close copy visible, so see also the strict row in section 6.", ""]
    L += ["## 5. q2 against the other methods, real misses (detector output as context)", ""]
    rows = [[o, k, vdiff(r["det"]["all"]["q2"][k], r["det"]["all"][o][k], B)] for o in (BASE, "seq", "ds", "d1", "q1") for k in ("j5", "hit3", "cls5") if o in r["det"]["all"]]
    L += [table(["q2 against", "Metric", "Difference [95% interval], decision"], rows)]
    L += ["## 6. Subsets (condition det; q2 and the best simple method; %)", "",
          "strict: real misses without a trace (no box with IoU >= 0.3 and no box of the same class in the same cell). m1 / m2p: one, or at least two, misses in the image. The size groups follow the share of the image area (small < 0.4%, medium 0.4% to 6.3%, large > 6.3%) and are not the COCO definitions. Groups with fewer than 30 images get no interval. The simulation with similar size (sim_sm) is given for comparison.", ""]
    rows = []
    for g in ("strict", "m1", "m2p", "small", "medium", "large"):
        for cond in ("det", "sim_sm") if g in ("small", "medium", "large") else ("det",):
            if g in r[cond] and "q2" in r[cond][g]:
                rows.append([g, COND[cond]] + [cell(r[cond][g][m][k], B) for m in ("q2", BASE) for k in ("j5", "hit3")] + [vdiff(r[cond][g]["q2"]["j5"], r[cond][g][BASE]["j5"], B)])
    L += [table(["Subset", "Condition", "q2 j5", "q2 hit3", "Best simple j5", "Best simple hit3", "q2 - best simple (j5)"], rows)]
    L += ["## 7. Sensitivity to detector and threshold (condition det)", ""]
    rows = []
    for (n, c), rr in res.items():
        d = rr["det"]["all"]; s = rr["sim_sm"]["all"]
        rows.append([n, str(c), str(meta["stats"][(n, c)]["n_eligible"]), cell(d["q2"]["j5"], B), cell(d[BASE]["j5"], B), vdiff(d["q2"]["j5"], d[BASE]["j5"], B), cell(s["q2"]["j5"], B)])
    L += [table(["Detector", "Threshold", "Eligible images", "q2 j5 (real)", "Best simple j5 (real)", "q2 - best simple", "q2 j5 (simulation, similar size)"], rows)]
    open(out, "w", encoding="utf-8").write("\n".join(L)); print("written:", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5000)
