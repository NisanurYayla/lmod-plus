"""Scene tensors, removal and masking, and the models.

A scene is a list of at most 30 objects, each (class, cell 0-19, size bin 0-9).
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

NCELL, L3, NSIZE = 20, 30, 10


def pad_scenes(scenes, device="cpu"):
    X = np.zeros((len(scenes), L3, 3), np.int64)
    V = np.zeros((len(scenes), L3), bool)
    for i, s in enumerate(scenes):
        s = s[:L3]
        X[i, :len(s)] = s
        V[i, :len(s)] = True
    return torch.tensor(X).to(device), torch.tensor(V).to(device)


# ------------------------------------------------------------- removal and masking
def all_cases(V):
    """Every object of every scene is removed once: returns the (scene, object) pairs."""
    s, o = V.nonzero(as_tuple=True)
    return s, o


def hide_cases(X, V, s, o):
    """Removes the given (scene, object) pairs. Returns the scenes, the mask of visible objects, the target class and the target cell."""
    Xb, vis = X[s], V[s].clone()
    ar = torch.arange(len(s), device=X.device)
    vis[ar, o] = False
    yc, yh = Xb[ar, o, 0], Xb[ar, o, 1]
    return Xb, vis, yc, yh


def visible_class_mask(Xb, vis, nc):
    vc = torch.zeros(len(Xb), nc, dtype=torch.bool, device=Xb.device)
    b, l = vis.nonzero(as_tuple=True)
    vc[b, Xb[b, l, 0]] = True
    return vc


def hide_one_random(X, V, nc):
    """Training: removes one random object per scene. Returns the visible mask, the target class of each cell, the joint target cell*nc+class and the index of the removed object."""
    B = X.shape[0]
    ar = torch.arange(B, device=X.device)
    idx = (torch.rand(B, L3, device=X.device) * V).argmax(1)
    vis = V.clone()
    vis[ar, idx] = False
    tgt = torch.full((B, NCELL), nc, device=X.device, dtype=torch.long)       # 'empty' = nc
    tgt[ar, X[ar, idx, 1]] = X[ar, idx, 0]
    joint = X[ar, idx, 1] * nc + X[ar, idx, 0]
    return vis, tgt, joint, idx


def label_mask(vis, frac=0.15):
    """Label task: masks 15% of the visible objects, at least one."""
    r = (torch.rand(vis.shape, device=vis.device) < frac) & vis
    one = (torch.rand(vis.shape, device=vis.device) * vis).argmax(1)
    r[torch.arange(vis.shape[0], device=vis.device), one] = True
    return r & vis


# ------------------------------------------------------------- models
def _enc(d, layers, heads, ff, drop):
    layer = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class QueryNet(nn.Module):
    """LMOD+ with one query per cell, also used for the label-only LMOD. Every output has nc+1 classes, the last one is 'empty'.
    use_pos/use_size=False drops position and size from the object tokens (class-only model); the queries still know their cell."""
    class_score = "noisyor"

    def __init__(s, nc, d=256, layers=4, heads=8, ff=512, drop=0.1, use_pos=True, use_size=True):
        super().__init__()
        s.nc, s.use_pos, s.use_size = nc, use_pos, use_size
        s.ce, s.pe, s.se, s.te = nn.Embedding(nc + 1, d), nn.Embedding(NCELL, d), nn.Embedding(NSIZE + 1, d), nn.Embedding(2, d)
        s.enc, s.norm, s.head = _enc(d, layers, heads, ff, drop), nn.LayerNorm(d), nn.Linear(d, nc + 1)

    def forward(s, X, vis, mc, use_q):
        B, nc = X.shape[0], s.nc
        cls = torch.where(mc, torch.full_like(X[:, :, 0], nc), X[:, :, 0])
        obj = s.ce(cls) + s.te.weight[0]
        if s.use_pos: obj = obj + s.pe(X[:, :, 1])
        if s.use_size: obj = obj + s.se(X[:, :, 2])
        q = s.ce.weight[nc] + s.pe(torch.arange(NCELL, device=X.device)) + s.se.weight[NSIZE] + s.te.weight[1]
        q = q.unsqueeze(0).expand(B, -1, -1)
        padq = (~use_q)[:, None].expand(B, NCELL)
        h = s.enc(torch.cat([obj, q], 1), src_key_padding_mask=torch.cat([~vis, padq], 1))
        lg = s.head(s.norm(h))
        return lg[:, :L3], lg[:, L3:]                      # object outputs, query outputs

    def removal_probs(s, X, vis):
        B = X.shape[0]
        mc = torch.zeros_like(vis)
        _, q = s(X, vis, mc, torch.ones(B, dtype=torch.bool, device=X.device))
        return torch.softmax(q, -1)[..., :s.nc]            # [B, 20, nc]

    def label_logits(s, X, vis, obj_idx):
        B = X.shape[0]
        mc = torch.zeros_like(vis)
        mc[torch.arange(B, device=X.device), obj_idx] = True
        o, _ = s(X, vis, mc, torch.zeros(B, dtype=torch.bool, device=X.device))
        return o[torch.arange(B, device=X.device), obj_idx][:, :s.nc]


class DirectNet(nn.Module):
    """Queryless Transformer: one output token gives a joint distribution over (cell, class). two_task=True adds a label head."""
    class_score = "sum"

    def __init__(s, nc, d=256, layers=4, heads=8, ff=512, drop=0.1, two_task=False):
        super().__init__()
        s.nc, s.two_task = nc, two_task
        s.ce, s.pe, s.se, s.te = nn.Embedding(nc + 1, d), nn.Embedding(NCELL, d), nn.Embedding(NSIZE + 1, d), nn.Embedding(2, d)
        s.out = nn.Parameter(torch.randn(d) * 0.02)
        s.enc, s.norm, s.jhead = _enc(d, layers, heads, ff, drop), nn.LayerNorm(d), nn.Linear(d, NCELL * nc)
        if two_task: s.lab_head = nn.Linear(d, nc)

    def forward(s, X, vis, mc=None):
        B, nc = X.shape[0], s.nc
        cls = X[:, :, 0] if mc is None else torch.where(mc, torch.full_like(X[:, :, 0], nc), X[:, :, 0])
        obj = s.ce(cls) + s.pe(X[:, :, 1]) + s.se(X[:, :, 2]) + s.te.weight[0]
        o = (s.out + s.te.weight[1]).expand(B, 1, -1)
        h = s.norm(s.enc(torch.cat([obj, o], 1), src_key_padding_mask=torch.cat([~vis, torch.zeros(B, 1, dtype=torch.bool, device=X.device)], 1)))
        lab = s.lab_head(h[:, :L3]) if s.two_task else None
        return lab, s.jhead(h[:, L3])

    def removal_probs(s, X, vis):
        return torch.softmax(s(X, vis)[1], -1).view(X.shape[0], NCELL, s.nc)

    def label_logits(s, X, vis, obj_idx):
        B = X.shape[0]
        mc = torch.zeros_like(vis)
        mc[torch.arange(B, device=X.device), obj_idx] = True
        return s(X, vis, mc)[0][torch.arange(B, device=X.device), obj_idx]


class DeepSets(nn.Module):
    """DeepSets without queries (our implementation): an MLP per object, mean and max pooling over the visible objects, and an output MLP.
    Its size is close to that of the Transformers."""
    class_score = "sum"

    def __init__(s, nc, d=256, hid=768, drop=0.1):
        super().__init__()
        s.nc = nc
        s.ce, s.pe, s.se = nn.Embedding(nc, d), nn.Embedding(NCELL, d), nn.Embedding(NSIZE, d)
        s.phi = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(drop), nn.Linear(d, d), nn.ReLU())
        s.rho = nn.Sequential(nn.Linear(2 * d, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, NCELL * nc))

    def forward(s, X, vis, mc=None):
        h = s.phi(s.ce(X[:, :, 0]) + s.pe(X[:, :, 1]) + s.se(X[:, :, 2]))
        m = vis[:, :, None].float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = h.masked_fill(~vis[:, :, None], -1e4).max(1).values
        return None, s.rho(torch.cat([mean, mx], -1))

    def removal_probs(s, X, vis):
        return torch.softmax(s(X, vis)[1], -1).view(X.shape[0], NCELL, s.nc)


class SeqNet(nn.Module):
    """Class first, then location (our implementation, not a copy of LayoutBERT).
    p(cell, class) = p(class) * p(cell | class). The location head sees the true class during training."""
    class_score = "sum"

    def __init__(s, nc, d=256, layers=4, heads=8, ff=512, drop=0.1):
        super().__init__()
        s.nc = nc
        s.ce, s.pe, s.se, s.te = nn.Embedding(nc, d), nn.Embedding(NCELL, d), nn.Embedding(NSIZE, d), nn.Embedding(2, d)
        s.out = nn.Parameter(torch.randn(d) * 0.02)
        s.enc, s.norm = _enc(d, layers, heads, ff, drop), nn.LayerNorm(d)
        s.chead = nn.Linear(d, nc)
        s.phead = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, NCELL))
        s.cemb = nn.Embedding(nc, d)

    def encode(s, X, vis):
        B = X.shape[0]
        obj = s.ce(X[:, :, 0]) + s.pe(X[:, :, 1]) + s.se(X[:, :, 2]) + s.te.weight[0]
        o = (s.out + s.te.weight[1]).expand(B, 1, -1)
        h = s.enc(torch.cat([obj, o], 1), src_key_padding_mask=torch.cat([~vis, torch.zeros(B, 1, dtype=torch.bool, device=X.device)], 1))
        return s.norm(h[:, L3])

    def forward(s, X, vis, mc=None, true_class=None):
        h = s.encode(X, vis)
        cl = s.chead(h)
        if true_class is None: return None, cl, None
        return None, cl, s.phead(h + s.cemb(true_class))

    def removal_probs(s, X, vis):
        h = s.encode(X, vis)
        pc = torch.softmax(s.chead(h), -1)                                        # [B, nc]
        hh = h[:, None, :] + s.cemb.weight[None]                                  # [B, nc, d]
        pp = torch.softmax(s.phead(hh), -1)                                       # [B, nc, 20]
        return (pc[:, :, None] * pp).transpose(1, 2)                              # [B, 20, nc]


def build_model(kind, nc):
    """kind: lmod, q1, q2, q1c, q2c, d1, d2, ds, seq (full names in tables.py)."""
    if kind in ("lmod", "q1", "q2"): return QueryNet(nc)
    if kind in ("q1c", "q2c"): return QueryNet(nc, use_pos=False, use_size=False)
    if kind == "d1": return DirectNet(nc)
    if kind == "d2": return DirectNet(nc, two_task=True)
    if kind == "ds": return DeepSets(nc)
    if kind == "seq": return SeqNet(nc)
    raise ValueError(kind)


KIND_TASK = {"lmod": "label", "q1": "removal", "q2": "both", "q1c": "removal", "q2c": "both",
             "d1": "removal", "d2": "both", "ds": "removal", "seq": "removal"}
