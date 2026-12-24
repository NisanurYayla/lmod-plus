"""Main tables and the five main comparisons, read from the result file of final_eval.py.
Wording: interval above 0 = 'better', below 0 = 'worse'; inside ±1 point = 'practically equal'; otherwise 'no difference detected'.
The five comparisons give six tests, because one of them uses two metrics (Bonferroni, alpha 0.05/6)."""
import pickle, sys, json
import numpy as np
import metrics

NAMES = {"lmod": "LMOD", "q1": "LMOD+ single-task", "q2": "LMOD+ two-task", "d1": "Queryless Transformer (single-task)",
         "d2": "Queryless Transformer (two-task)", "ds": "DeepSets", "q1c": "Class-only (single-task)", "q2c": "Class-only (two-task)",
         "seq": "Class-then-position Transformer"}
RULE = "Rule, applied in this order: interval above zero = better ('by less than 1 point' is added if the upper bound is below 1 point), below zero = worse; interval contains zero and lies within ±1 point = practically equal; otherwise no difference detected. Intervals come from a two-stage bootstrap over scenes and seeds, with a Bonferroni correction for the six main tests (99.17%)."
N_TESTS = 6                      # five comparisons, one of them with two metrics (class and location)
MAIN_ALPHA = 0.05 / N_TESTS


def ci(res, name, metric, alpha=0.05, B=10000):
    s, c = res[name][metric]
    d = metrics.boot(s, c, B=B)
    return float((s.sum(1) / c.sum()).mean()), np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def compare(res, a, b, metric, B=10000):
    d = metrics.boot_diff(res[a][metric], res[b][metric], B=B)
    v, lo, hi = metrics.verdict(d, 0.01, MAIN_ALPHA)
    mean = float((res[a][metric][0].sum(1) / res[a][metric][1].sum()).mean() - (res[b][metric][0].sum(1) / res[b][metric][1].sum()).mean())
    return dict(a=a, b=b, metric=metric, diff=mean, lo=float(lo), hi=float(hi), verdict=v)


def main_comparisons(res, main):
    cls = main + "c"
    plan = [("what", main, "Logistic regression", "cls5"), ("where", main, "Scene-aware position prior", "hit3"),
            ("both", main, "Best simple combination", "j5"), ("queries", "q1", "d1", "hit3"),
            ("what/where", main, cls, "cls5"), ("what/where", main, cls, "hit3")]
    # 'queries' compares models with the same number of tasks: q1-d1 or q2-d2
    missing = sorted({x for _, a, b, _ in plan for x in (a, b) if x not in res})
    if missing: raise SystemExit(f"missing results for the comparison: {missing}")
    return [dict(name=n, **compare(res, a, b, m)) for n, a, b, m in plan]


def table(res, names, metric_list):
    rows = []
    for n in names:
        if n not in res: continue
        row = {"model": NAMES.get(n, n)}
        for m in metric_list:
            if m in res[n]:
                mean, (lo, hi) = ci(res, n, m)
                k = 1 if m == "dist" else 100                      # dist is the Manhattan distance in cells, the others are percentages
                row[m] = f"{k*mean:.1f} [{k*lo:.1f}, {k*hi:.1f}]"
        rows.append(row)
    return rows


def md(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows: out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def build(results_pkl, main, out_md):
    R = pickle.load(open(results_pkl, "rb")); res = R["results"]
    order = ["Random", "Frequency", "Copy visible (by count)", "Co-occurrence", "Logistic regression", "Class-position prior", "Scene-aware position prior",
             "Best simple combination", "ds", "seq", "lmod", "d1", "d2", "q1", "q2", "q1c", "q2c"]
    mets = ["lab1", "cls1", "cls5", "mrr", "sub5_excl", "sub5_plain", "hit1", "hit3", "dist", "j1", "j3", "j5", "j10"]
    rows = table(res, order, mets)
    if R["meta"].get("exploratory"): print("NOTE: these results come from the secondary set and are exploratory; the 'main' headings and Bonferroni intervals below were defined for the test set.")
    text = f"# Main table (%, 95% intervals; every scene has equal weight)\n{RULE}\n\n" + md(rows, ["model"] + mets)
    comp = main_comparisons(res, main)
    text += "\n\n# Six predefined tests (five comparisons, one with two metrics)\n" + RULE + "\n\n" + md([dict(c, diff=f"{100*c['diff']:+.1f}", ci=f"[{100*c['lo']:+.1f}, {100*c['hi']:+.1f}]") for c in comp],
                                                           ["name", "a", "b", "metric", "diff", "ci", "verdict"])
    Rc = R["results_case_weighted"]
    text += "\n\n# Sensitivity: every removal has equal weight\n" + md(table(Rc, order, ["cls5", "hit3", "j5"]), ["model", "cls5", "hit3", "j5"])
    if R["meta"].get("exploratory"): text = "> EXPLORATORY: secondary set, not part of the six main tests. The six tests below use 99.17% intervals.\n\n" + text
    text += f"\n\nBest simple combination (chosen on validation): {R['meta']['best_combo']}; logistic regression epoch: {R['meta']['logreg_epoch']}; test scenes: {R['meta']['n_test']}"
    open(out_md, "w", encoding="utf-8").write(text); print(text)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3])
