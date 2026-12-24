"""Simple methods, computed from the training scenes only.
They share the interface of the models: removal_probs(X, vis) -> [B, 20, nc], class_score='sum',
with p(cell, class) = class score (sums to 1) x cell distribution given the class.
Class scorers: uniform, freq (class frequency), copy (visible classes first), cooc (co-occurrence), logreg (object counts as input)
Cell scorers : uniform, marginal (all classes pooled), classpos (P(cell | class)), scene (adjusted by the visible objects)
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import core
from core import NCELL, L3


def count_stats(scenes, nc):
    cnt_c = np.zeros(nc); cell_c = np.zeros((nc, NCELL)); pair = np.zeros((nc, nc)); nsc = np.zeros(nc); idx_all = []
    for s in scenes:
        s = s[:L3].astype(np.int64); c, h = s[:, 0], s[:, 1]
        np.add.at(cnt_c, c, 1); np.add.at(cell_c, (c, h), 1)
        u = np.unique(c); nsc[u] += 1; pair[np.ix_(u, u)] += 1
        k = len(s)
        if k >= 2:
            i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij"); m = i != j; i, j = i[m], j[m]
            idx_all.append((((c[i] * NCELL + h[i]) * nc + c[j]) * NCELL + h[j]).astype(np.int64))
    cnt4 = np.bincount(np.concatenate(idx_all), minlength=nc * NCELL * nc * NCELL).reshape(nc, NCELL, nc, NCELL).astype(np.float32)
    return cnt_c, cell_c, pair, nsc, cnt4


class Baseline:
    class_score = "sum"

    def __init__(s, name, cls_scorer, cell_scorer, st, device):
        s.name, s.cs, s.ps, s.st, s.device = name, cls_scorer, cell_scorer, st, device

    def class_probs(s, X, vis):
        nc, B = s.st["nc"], X.shape[0]
        if s.cs == "uniform": return torch.full((B, nc), 1.0 / nc, device=X.device)
        if s.cs == "freq": return s.st["prior"].expand(B, nc)
        pres = s.st["presence"](X, vis)
        if s.cs == "copy":                                       # visible classes ranked by count, the rest by frequency
            q = s.st["rawcounts"](X, vis) + 1e-3 * s.st["prior"]
            return q / q.sum(1, keepdim=True)
        if s.cs == "cooc":
            q = (pres.float() @ s.st["cond"]) / pres.float().sum(1, keepdim=True).clamp(min=1)
            q = q + 1e-9
            return q / q.sum(1, keepdim=True)
        if s.cs == "logreg":
            return torch.softmax(s.st["lr"](s.st["counts"](X, vis)), -1)
        raise ValueError(s.cs)

    def cell_probs(s, X, vis):                                  # [B, nc, 20]
        B, nc = X.shape[0], s.st["nc"]
        if s.ps == "uniform": return torch.full((B, nc, NCELL), 1.0 / NCELL, device=X.device)
        if s.ps == "marginal": return s.st["cell_marg"].expand(B, nc, NCELL)
        if s.ps == "classpos": return s.st["cell_given"].expand(B, nc, NCELL)
        if s.ps == "scene":
            llr, lp = s.st["llr"], s.st["lp"]                   # llr [nc,20,nc,20]; lp [nc,20]
            out = []
            for i in range(0, B, 128):
                x, v = X[i:i + 128], vis[i:i + 128]
                ev = llr[:, :, x[:, :, 0], x[:, :, 1]]          # [nc,20,b,L3]
                ev = (ev * v[None, None].float()).sum(-1) / v.float().sum(1).clamp(min=1)[None, None]   # [nc,20,b]
                out.append(torch.softmax(lp[:, :, None] + ev, 1).permute(2, 0, 1))                      # [b,nc,20]
            return torch.cat(out)
        raise ValueError(s.ps)

    @torch.no_grad()
    def removal_probs(s, X, vis):
        return (s.class_probs(X, vis)[:, :, None] * s.cell_probs(X, vis)).transpose(1, 2)

    def eval(s): return s


def make_state(train_scenes, nc, device, logreg_state=None):
    cnt_c, cell_c, pair, nsc, cnt4 = count_stats(train_scenes, nc)
    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
    lp = np.log((cell_c + 0.5) / (cell_c + 0.5).sum(1, keepdims=True))
    llr = np.log((cnt4 + 0.5) / (cnt4 + 0.5).sum(1, keepdims=True)) - lp[:, :, None, None]
    def presence(X, vis):
        P = torch.zeros(X.shape[0], nc, dtype=torch.bool, device=X.device); b, l = vis.nonzero(as_tuple=True); P[b, X[b, l, 0]] = True; return P
    def counts(X, vis):
        C = torch.zeros(X.shape[0], nc, device=X.device); b, l = vis.nonzero(as_tuple=True); C.index_put_((b, X[b, l, 0]), torch.ones(len(b), device=X.device), accumulate=True)
        return torch.log1p(C)
    def rawcounts(X, vis):
        C = torch.zeros(X.shape[0], nc, device=X.device); b, l = vis.nonzero(as_tuple=True); C.index_put_((b, X[b, l, 0]), torch.ones(len(b), device=X.device), accumulate=True)
        return C
    st = dict(rawcounts=rawcounts, nc=nc, prior=T(cnt_c / cnt_c.sum()), cell_marg=T(cell_c.sum(0) / cell_c.sum()),
              cell_given=T(cell_c / np.maximum(cell_c.sum(1, keepdims=True), 1)), cond=T(pair / np.maximum(nsc[:, None], 1)),
              lp=T(lp), llr=T(llr), presence=presence, counts=counts)
    return st


def fit_logreg(train, val, nc, device, max_epochs=50, seed=0, log=print):
    """Logistic regression from log(1 + count) of the visible classes to the removed class. The epoch is chosen on validation cls5."""
    Xtr, Vtr = train; Xva, Vva = val
    torch.manual_seed(seed)
    lr = nn.Linear(nc, nc).to(device)
    opt = torch.optim.AdamW(lr.parameters(), lr=3e-3, weight_decay=1e-5)
    def counts(X, vis):
        C = torch.zeros(X.shape[0], nc, device=X.device); b, l = vis.nonzero(as_tuple=True); C.index_put_((b, X[b, l, 0]), torch.ones(len(b), device=X.device), accumulate=True)
        return torch.log1p(C)
    sv, ov = core.all_cases(Vva); Xv, visv, ycv, _ = core.hide_cases(Xva, Vva, sv, ov)
    best, best_sd, best_ep = -1, None, 0
    for ep in range(max_epochs):
        perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]; vis, _, _, idx = core.hide_one_random(Xtr[b], Vtr[b], nc)
            y = Xtr[b][torch.arange(len(b), device=device), idx, 0]
            loss = F.cross_entropy(lr(counts(Xtr[b], vis)), y); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            p = torch.softmax(lr(counts(Xv, visv)), -1)
            from metrics import topk_hit
            sc = float(topk_hit(p, ycv, 5).mean())
        if sc > best: best, best_ep, best_sd = sc, ep + 1, {k: v.clone() for k, v in lr.state_dict().items()}
    lr.load_state_dict(best_sd); lr.eval()
    log(f"logistic regression: epoch chosen on validation {best_ep} (cls5 {best:.4f})")
    return lr, best_ep


def all_baselines(train_scenes, train, val, nc, device, log=print, max_epochs=50):
    st = make_state(train_scenes, nc, device)
    st["lr"], ep = fit_logreg(train, val, nc, device, max_epochs=max_epochs, log=log)
    mk = lambda n, c, p: Baseline(n, c, p, st, device)
    named = {"Random": mk("Random", "uniform", "uniform"), "Frequency": mk("Frequency", "freq", "marginal"),
             "Copy visible (by count)": mk("Copy visible (by count)", "copy", "marginal"), "Co-occurrence": mk("Co-occurrence", "cooc", "marginal"),
             "Logistic regression": mk("Logistic regression", "logreg", "marginal"),
             "Class-position prior": mk("Class-position prior", "freq", "classpos"),
             "Scene-aware position prior": mk("Scene-aware position prior", "freq", "scene")}
    combos = {f"{c}+{p}": mk(f"{c}+{p}", c, p) for c in ("freq", "copy", "cooc", "logreg") for p in ("classpos", "scene")}
    return named, combos, ep
