"""Extra checks computed from a saved result file (no GPU, no training). Exploratory.
A) spread between training seeds, B) the six main tests with equivalence margins of 0.5, 1 and 2 points,
C) further comparisons with 95% intervals: q2-seq, q1-d1 (class), d2-d1 (location), q2-q1, q2-DeepSets.
Usage: python analysis_extra.py results_coco.pkl q2 OUT.md [B]
"""
import pickle, sys
import numpy as np
import metrics, tables

MARGINS = (0.005, 0.01, 0.02)


def per_seed(res, name, metric):
    s, c = res[name][metric]
    return 100 * s.sum(1) / c.sum()


def category(lo, hi, m):
    """Same decision rule as in the tables, with margin m."""
    if hi < 0: return "worse" + (" (<m)" if lo > -m else "")
    if lo > 0: return "better" + (" (<m)" if hi < m else "")
    if lo >= -m and hi <= m: return "practically equal"
    return "no difference detected"


def run(pkl, main, out_md, B=10000):
    R = pickle.load(open(pkl, "rb")); res = R["results"]
    need = {main, main + "c", "q1", "d1", "Logistic regression", "Scene-aware position prior", "Best simple combination"}
    if need - set(res): raise SystemExit(f"missing result: {sorted(need - set(res))}")
    names = [n for n in ["ds", "seq", "d1", "d2", "q1", "q2", "q1c", "q2c"] if n in res]
    t = ["# Extra checks (exploratory)", f"Source: {pkl}; test scenes: {R['meta']['n_test']}; number of seeds: { {n: res[n]['j5'][0].shape[0] for n in res if n in ('q1','q2','d1','d2','ds','seq','q1c','q2c')} }", ""]
    t += ["## A. Spread between seeds (percentage points; scene-weighted mean of each seed)", "| model | metric | mean | SD | min | max |", "|---|---|---|---|---|---|"]
    for n in names:
        for m in ("cls5", "hit3", "j5"):
            v = per_seed(res, n, m)
            t.append(f"| {tables.NAMES.get(n, n)} | {m} | {v.mean():.2f} | {v.std(ddof=1):.2f} | {v.min():.2f} | {v.max():.2f} |")
    cls = main + "c"
    plan = [("what", main, "Logistic regression", "cls5"), ("where", main, "Scene-aware position prior", "hit3"), ("both", main, "Best simple combination", "j5"),
            ("queries", "q1", "d1", "hit3"), ("what/where", main, cls, "cls5"), ("what/where", main, cls, "hit3")]
    t += ["", "## B. Sensitivity to the equivalence margin (six main tests, 99.17% Bonferroni intervals)", "Rule for margin m: interval above 0 = better, inside ±m = practically equal, otherwise no difference detected. '(<m)' marks a difference smaller than m.",
          "| test | metric | difference | interval | m=0.5 | m=1 | m=2 |", "|---|---|---|---|---|---|---|"]
    for nm, a, b, met in plan:
        d = metrics.boot_diff(res[a][met], res[b][met], B=B)
        lo, hi = np.percentile(d, [100 * tables.MAIN_ALPHA / 2, 100 * (1 - tables.MAIN_ALPHA / 2)])
        mean = float((res[a][met][0].sum(1) / res[a][met][1].sum()).mean() - (res[b][met][0].sum(1) / res[b][met][1].sum()).mean())
        t.append(f"| {nm}: {a} - {b} | {met} | {100*mean:+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] | " + " | ".join(category(lo, hi, m) for m in MARGINS) + " |")
    extra = [(main, "seq", "j5"), (main, "seq", "hit3"), (main, "seq", "cls5"), (main, "ds", "j5"), ("q1", "d1", "cls5"), ("d2", "d1", "hit3"), (main, "q1" if main != "q1" else "q2", "j5")]
    t += ["", "## C. Further comparisons (95% intervals, no correction for multiple comparisons)", "| a | b | metric | difference | interval | result (m=1) |", "|---|---|---|---|---|---|"]
    for a, b, met in extra:
        if a not in res or b not in res: continue
        d = metrics.boot_diff(res[a][met], res[b][met], B=B)
        lo, hi = np.percentile(d, [2.5, 97.5])
        mean = float((res[a][met][0].sum(1) / res[a][met][1].sum()).mean() - (res[b][met][0].sum(1) / res[b][met][1].sum()).mean())
        t.append(f"| {a} | {b} | {met} | {100*mean:+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] | {category(lo, hi, 0.01)} |")
    open(out_md, "w", encoding="utf-8").write("\n".join(t)); print("\n".join(t))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 10000)
