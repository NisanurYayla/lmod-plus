"""Removal of several objects at once (extra analysis, no training).

k objects are hidden together and the model gives its (cell, class) distribution in one forward pass.
Per object: every hidden object is one case. The other hidden objects stay in the ranking, or are left out in the _f metrics (cls5_f, hit3_f, j5_f).
Per set: hsr{K} is the share of the hidden set in the top K, ahr{K} is 1 if the whole set is in the top K. Ties count with their expected value.
"""
import itertools, math
import numpy as np, torch
import core, metrics
from core import L3

KS_LABEL = ("5", "10", "5k")


def check_padding(V):
    n = V.sum(1)
    assert (V == (n[:, None] > torch.arange(L3, device=V.device))).all(), "objects must fill the first slots of a scene"


def make_subsets(V, k, reps, seed, min_objects):
    """Up to `reps` different subsets of size k for every eligible scene (fixed seed, independent of model, order and chunk size).
    Eligible: at least max(min_objects, k+1) objects. If a scene has fewer than reps subsets, all are used. Returns scene index [M], object indices [M,k]."""
    check_padding(V)
    n = V.sum(1).cpu().numpy()
    sc, subs = [], []
    for i, ni in enumerate(n):
        ni = int(ni)
        if ni < max(min_objects, k + 1): continue
        if math.comb(ni, k) <= reps:
            combos = list(itertools.combinations(range(ni), k))
        else:
            rng = np.random.default_rng([seed, k, i])
            seen = set()
            while len(seen) < reps:
                seen.add(tuple(sorted(rng.choice(ni, k, replace=False).tolist())))
            combos = sorted(seen)
        for c in combos:
            sc.append(i); subs.append(c)
    return torch.tensor(sc, dtype=torch.long), torch.tensor(subs, dtype=torch.long).reshape(len(sc), k)


def ensure_nonempty(sc, k):
    if len(sc) == 0:
        raise SystemExit(f"k={k}: no eligible scene (needs at least max(min_objects, k+1) objects); lower --min-objects or k.")


def dup_fraction(X, V, sc, subs, nc):
    """Share of subsets in which two hidden objects have the same (cell, class) pair."""
    if len(sc) == 0: return 0.0
    Xs = X[sc.to(X.device)]
    ar = torch.arange(len(sc), device=X.device)[:, None]
    o = subs.to(X.device)
    jt = Xs[ar, o, 1] * nc + Xs[ar, o, 0]
    d = torch.zeros(len(sc), dtype=torch.bool, device=X.device)
    for j in range(1, jt.shape[1]):
        for l in range(j): d |= jt[:, j] == jt[:, l]
    return float(d.float().mean())


def _lg(x): return torch.lgamma(x)


def set_metrics(flat, jt, k_values):
    """flat [B,N] scores, jt [B,k] target pairs. Returns [(hsr [B], ahr [B]), ...] in the order of k_values.
    Repeated pairs count once. Ties give the exact expected value under random tie breaking.
    A NaN target score gives 0."""
    B, k = jt.shape
    v = flat.gather(1, jt)
    g = (flat[:, None, :] > v[:, :, None]).sum(2).double()
    e = (flat[:, None, :] == v[:, :, None]).sum(2).double()
    dup = torch.zeros(B, k, dtype=torch.bool, device=flat.device)
    for j in range(1, k):
        for l in range(j): dup[:, j] |= jt[:, j] == jt[:, l]
    distinct = ~dup
    m_tot = distinct.sum(1).double()
    same = (v[:, :, None] == v[:, None, :]) & distinct[:, :, None] & distinct[:, None, :]
    first = distinct & ~torch.tril(same, -1).any(2)
    mg = same.sum(2).double()
    out = []
    for K in k_values:
        hit = torch.where(e > 0, ((K - g) / e.clamp(min=1)).clamp(0, 1), torch.zeros_like(e))
        hsr = (hit * distinct).sum(1) / m_tot
        r = K - g
        full = (g + e) <= K
        none = g >= K
        ok = ~full & ~none & (r >= mg) & (e > 0)
        one = torch.ones_like(e)
        lc = _lg(torch.where(ok, e - mg + 1, one)) - _lg(torch.where(ok, r - mg + 1, one)) - _lg(torch.where(ok, e - r + 1, one))
        ld = _lg(torch.where(ok, e + 1, one)) - _lg(torch.where(ok, r + 1, one)) - _lg(torch.where(ok, e - r + 1, one))
        f = torch.where(full, one, torch.where(ok, torch.exp(lc - ld), torch.zeros_like(e)))
        f = torch.where(e > 0, f, torch.zeros_like(e))                 # NaN target score
        f = torch.where(first, f, one)
        ahr = f.prod(1)
        ahr = torch.where(m_tot <= K, ahr, torch.zeros_like(ahr))
        out.append((hsr, ahr))
    return out


def _excl(shape, device): return torch.zeros(shape, dtype=torch.bool, device=device)


@torch.no_grad()
def evaluate_multi(model, X, V, nc, device, sc, subs, chunk=256, class_score=None):
    """Metrics per case (hidden object) and per subset. Returns (cases, setm), both with a 'scene' entry."""
    model.eval()
    k = subs.shape[1]
    cs = class_score or model.class_score
    cases, setm = {}, {}
    def put(d, key, val): d.setdefault(key, []).append(val.detach().cpu().double().numpy())
    for i in range(0, len(sc), chunk):
        s, O = sc[i:i + chunk].to(device), subs[i:i + chunk].to(device)
        B = len(s); ar = torch.arange(B, device=device)
        Xb = X[s]; vis = V[s].clone(); vis[ar[:, None], O] = False           # the k objects are hidden TOGETHER
        yc, yh = Xb[ar[:, None], O, 0], Xb[ar[:, None], O, 1]
        p = model.removal_probs(Xb, vis)
        vc = core.visible_class_mask(Xb, vis, nc)
        flat = p.reshape(B, -1); jt = yh * nc + yc
        scls = metrics.class_scores(p, cs)
        for j in range(k):
            m = metrics.case_metrics(p, yc[:, j], yh[:, j], vc, cs)
            mc, mh, mj = _excl((B, nc), device), _excl((B, core.NCELL), device), _excl(flat.shape, device)
            for l in range(k):
                if l == j: continue
                mc[ar, yc[:, l]] |= yc[:, l] != yc[:, j]
                mh[ar, yh[:, l]] |= (yc[:, l] == yc[:, j]) & (yh[:, l] != yh[:, j])
                mj[ar, jt[:, l]] |= jt[:, l] != jt[:, j]
            pc = p[ar, :, yc[:, j]]
            m["cls5_f"] = metrics.topk_hit(scls, yc[:, j], 5, exclude=mc)
            m["hit3_f"] = metrics.topk_hit(pc, yh[:, j], 3, exclude=mh)
            m["j5_f"] = metrics.topk_hit(flat, jt[:, j], 5, exclude=mj)
            for key, val in m.items(): put(cases, key, val)
            put(cases, "scene", s); put(cases, "obj", O[:, j]); put(cases, "sub", torch.arange(i, i + B)); put(cases, "slot", torch.full((B,), j))
        for K, (hsr, ahr) in zip(KS_LABEL, set_metrics(flat, jt, [5, 10, 5 * k])):
            put(setm, "hsr" + K, hsr); put(setm, "ahr" + K, ahr)
        put(setm, "scene", s)
    return {a: np.concatenate(b) for a, b in cases.items()}, {a: np.concatenate(b) for a, b in setm.items()}


EXTRA_CASE = ("cls5_f", "hit3_f", "j5_f")
EXTRA_SET = ("hsr5", "hsr10", "hsr5k", "ahr5", "ahr10", "ahr5k")


def scene_mean(vals, sc, N):
    sm, cn = np.zeros(N), np.zeros(N)
    np.add.at(sm, sc, vals); np.add.at(cn, sc, 1.0)
    return np.divide(sm, cn, out=np.zeros(N), where=cn > 0), (cn > 0).astype(float)


def aggregate_multi(cases, setm, N):
    """Every scene has equal weight. Same format as metrics.aggregate: {metric: (scene mean [N], indicator [N])}."""
    res = metrics.aggregate(cases, N, "scene")
    sc = cases["scene"].astype(np.int64)
    for key in EXTRA_CASE: res[key] = scene_mean(cases[key], sc, N)
    ss = setm["scene"].astype(np.int64)
    for key in EXTRA_SET: res[key] = scene_mean(setm[key], ss, N)
    return res
