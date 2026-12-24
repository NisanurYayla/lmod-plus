"""Metrics, scene-level aggregation and the two-stage bootstrap (scenes x seeds). All models and simple methods use this code."""
import numpy as np, torch
import core
from core import NCELL


def _greater_equal(scores, target, exclude=None):
    if exclude is not None: scores = scores.masked_fill(exclude, float("-inf"))
    v = scores.gather(1, target[:, None])
    return (scores > v).sum(1).float(), (scores == v).sum(1).float()


def topk_hit(scores, target, k, exclude=None):
    """Probability that the target is in the top k. Ties count with their expected value under random order."""
    g, e = _greater_equal(scores, target, exclude)
    return torch.where(e > 0, ((k - g) / e.clamp(min=1)).clamp(0, 1), torch.zeros_like(e))     # a NaN score gives e=0 and no credit


def class_scores(p, kind):
    return p.sum(1) if kind == "sum" else 1 - (1 - p).prod(1)


def case_metrics(p, yc, yh, vc, class_score):
    """p: [B,20,nc]. Metrics per case. 'notvis': no other object of the target class is visible."""
    B, nc = len(yc), p.shape[2]
    ar = torch.arange(B, device=p.device)
    s = class_scores(p, class_score)
    pc = p[ar, :, yc]                                             # cell distribution for the target class [B,20]
    flat, jt = p.reshape(B, -1), yh * nc + yc
    g, e = _greater_equal(s, yc)
    top_cell = pc.argmax(1)
    dist = ((top_cell // 5 - yh // 5).abs() + (top_cell % 5 - yh % 5).abs()).float()
    return {
        "cls1": topk_hit(s, yc, 1), "cls5": topk_hit(s, yc, 5), "mrr": 1.0 / (g + (e + 1) / 2),
        "sub5_excl": topk_hit(s, yc, 5, exclude=vc),
        "hit1": topk_hit(pc, yh, 1), "hit3": topk_hit(pc, yh, 3), "dist": dist,
        "j1": topk_hit(flat, jt, 1), "j3": topk_hit(flat, jt, 3), "j5": topk_hit(flat, jt, 5), "j10": topk_hit(flat, jt, 10),
        "cls5_hit3": topk_hit(s, yc, 5) * topk_hit(pc, yh, 3),
        "notvis": (~vc[ar, yc]).float(),
        # raw ranks for later tables (mean rank for ties)
        "crank": g + (e + 1) / 2, "topcell": top_cell.float(),
        "hrank": (lambda gg, ee: gg + (ee + 1) / 2)(*_greater_equal(pc, yh)),
        "jrank": (lambda gg, ee: gg + (ee + 1) / 2)(*_greater_equal(flat, jt)),
        "crank_excl": (lambda gg, ee: gg + (ee + 1) / 2)(*_greater_equal(s, yc, vc)),
    }


METRICS = ["lab1", "cls1", "cls5", "mrr", "sub5_excl", "sub5_plain", "hit1", "hit3", "dist", "j1", "j3", "j5", "j10", "cls5_hit3"]
SUBSET = {"sub5_excl": "sub5_excl", "sub5_plain": "cls5"}          # subset metrics: (name -> metric of the case), weighted by notvis


@torch.no_grad()
def evaluate_cases(model, X, V, nc, device, chunk=1024, label_task=False, removal=True, class_score=None):
    """Removes every object once (and masks every label once for the label task). Returns the metrics of each case as numpy arrays."""
    model.eval()
    s_all, o_all = core.all_cases(V)
    out = {}
    def put(k, v): out.setdefault(k, []).append(v.detach().cpu().float().numpy())
    for i in range(0, len(s_all), chunk):
        s, o = s_all[i:i + chunk], o_all[i:i + chunk]
        Xb, vis, yc, yh = core.hide_cases(X, V, s, o)
        put("scene", s.double()); put("obj", o.double()); put("yc", yc.double()); put("yh", yh.double()); put("ysz", Xb[torch.arange(len(s), device=X.device), o, 2].double())
        if removal:
            p = model.removal_probs(Xb, vis)
            for k, v in case_metrics(p, yc, yh, core.visible_class_mask(Xb, vis, nc), class_score or model.class_score).items(): put(k, v)
        if label_task:
            put("lab1", (model.label_logits(Xb, V[s], o).argmax(1) == yc).float())
    return {k: np.concatenate(v) for k, v in out.items()}


def aggregate(cases, n_scenes, weighting="scene"):
    """Aggregates the cases per scene. weighting='scene': every scene has equal weight (mean of scene means);
    'case': every removal has equal weight, so crowded scenes count more. Returns {metric: (sums [N], weights [N])}."""
    sc = cases["scene"].astype(np.int64)
    def one(vals, w):
        sm, cn = np.zeros(n_scenes), np.zeros(n_scenes)
        np.add.at(sm, sc, vals * w); np.add.at(cn, sc, w)
        if weighting == "scene":
            ind = (cn > 0).astype(float); return np.divide(sm, cn, out=np.zeros(n_scenes), where=cn > 0), ind
        return sm, cn
    res, ones = {}, np.ones(len(sc))
    for k in METRICS:
        if k in SUBSET: continue
        if k in cases: res[k] = one(cases[k], ones)
    if "notvis" in cases:
        for k, src in SUBSET.items():
            if src in cases: res[k] = one(cases[src], cases["notvis"])
    return res


def evaluate(model, X, V, nc, device, chunk=1024, label_task=False, removal=True, class_score=None, weighting="scene"):
    return aggregate(evaluate_cases(model, X, V, nc, device, chunk, label_task, removal, class_score), len(X), weighting)


def means(res):
    return {k: float(v[0].sum() / v[1].sum()) for k, v in res.items()}


def boot(sums_list, cnt, B=2000, seed=0):
    """Two-stage bootstrap: scenes and seeds are drawn with replacement. sums_list: [S,N] sums, cnt: [N] counts.
    Returns B values, each averaged over the drawn seeds."""
    S, N = sums_list.shape
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        sc = rng.integers(0, N, N)
        sd = rng.integers(0, S, S)
        out[b] = (sums_list[sd][:, sc].sum(1) / cnt[sc].sum()).mean()
    return out


def boot_diff(a, b, B=2000, seed=0):
    """a, b: (sums [S,N], cnt [N]). The scenes are shared, the seeds are drawn separately. Returns the distribution of a - b."""
    sa, ca = a; sb, cb = b
    Sa, N = sa.shape; Sb = sb.shape[0]
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for i in range(B):
        sc = rng.integers(0, N, N)
        da, db = rng.integers(0, Sa, Sa), rng.integers(0, Sb, Sb)
        out[i] = (sa[da][:, sc].sum(1) / ca[sc].sum()).mean() - (sb[db][:, sc].sum(1) / cb[sc].sum()).mean()
    return out


def verdict(diffs, margin=0.01, alpha=0.05):
    """Wording rule: interval above 0 = 'better', below 0 = 'worse'; inside ±margin = 'practically equal'; otherwise 'no difference detected'.
    alpha=0.05 is for a single comparison; tables.py passes 0.05/6 for the main tests."""
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    if hi < 0: return ("worse, by less than 1 point" if lo > -margin else "worse"), lo, hi
    if lo > 0: return ("better, by less than 1 point" if hi < margin else "better"), lo, hi
    if lo >= -margin and hi <= margin: return "practically equal", lo, hi
    return "no difference detected", lo, hi
