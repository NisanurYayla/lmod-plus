"""Tables for several removed objects, from multi_{ds}_{split}.pkl. All comparisons are exploratory (95% intervals).
Usage: python tables_multi.py multi_coco_secondary.pkl OUT.md [B]
"""
import pickle, sys
import numpy as np
import metrics
from tables import NAMES

ORDER = ["Random", "Frequency", "Copy visible (by count)", "Co-occurrence", "Logistic regression", "Class-position prior", "Scene-aware position prior",
         "Best simple combination", "ds", "seq", "d1", "d2", "q1", "q2", "q2c"]
MET = ["cls5", "hit3", "j5", "j5_f", "hsr10", "ahr5", "ahr10", "ahr5k"]
RULE = ("Exploratory: 95% intervals, not part of the six main tests. Same wording as in the main tables "
        "(interval above zero = better, below zero = worse; contains zero and lies within ±1 point = practically equal; otherwise no difference detected). The models were trained with one removed object.")
PLAN = [("q2", "Best simple combination", "j5"), ("q2", "seq", "j5"), ("q2", "seq", "hit3"), ("q2", "seq", "cls5"),
        ("q1", "d1", "hit3"), ("q1", "d1", "cls5"), ("q2", "q2c", "hit3")]


def cell(res, n, m, B):
    s, c = res[n][m]
    d = metrics.boot(s, c, B=B)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f"{100*float((s.sum(1)/c.sum()).mean()):.1f} [{100*lo:.1f}, {100*hi:.1f}]"


def md(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows: out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def build(pkl, out_md, B=10000):
    R = pickle.load(open(pkl, "rb")); meta = R["meta"]; text = f"# Several removed objects ({meta['split']} set, {meta['n_scenes']} scenes)\n{RULE}\n"
    for k, res in sorted(R["results"].items()):
        sm = meta["subsets"][k]
        text += f"\n## k = {k}: eligible scenes {sm['n_scenes']}, subsets {sm['n_subsets']}, subsets in which two objects share a (cell, class) pair {100*sm['dup_fraction']:.1f}%\n"
        rows = [dict({"model": NAMES.get(n, n)}, **{m: cell(res, n, m, B) for m in MET if m in res[n]}) for n in ORDER if n in res]
        text += md(rows, ["model"] + MET) + "\n\nExploratory comparisons:\n\n"
        comp = []
        for a, b, m in PLAN:
            if a not in res or b not in res: continue
            d = metrics.boot_diff(res[a][m], res[b][m], B=B)
            v, lo, hi = metrics.verdict(d, 0.01, 0.05)
            mean = float((res[a][m][0].sum(1) / res[a][m][1].sum()).mean() - (res[b][m][0].sum(1) / res[b][m][1].sum()).mean())
            comp.append(dict(a=a, b=NAMES.get(b, b), metric=m, diff=f"{100*mean:+.1f}", ci=f"[{100*lo:+.1f}, {100*hi:+.1f}]", verdict=v))
        text += md(comp, ["a", "b", "metric", "diff", "ci", "verdict"]) + "\n"
    text += "\nMetrics: cls5, hit3 and j5 are computed for each hidden object, with the other hidden objects left in the ranking; _f leaves them out. hsr10 is the share of the hidden set in the top 10; ahr5, ahr10 and ahr5k give how often the whole set is in the top 5, 10 and 5k.\n"
    open(out_md, "w", encoding="utf-8").write(text); print(text)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10000)
