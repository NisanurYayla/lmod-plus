"""Training. This file never sees test data.

- Fixed number of epochs, no early stopping; the learning rate schedule follows this number.
- model.train() is called again after every validation, so dropout is active in every epoch.
- The checkpoint is the epoch with the best validation score:
    label model: label Top-1; removal models: Top-5 of the removed class (cls5); two-task models: (label Top-1 + cls5) / 2.
- In removal examples the visible labels are not masked, as in the test. Label examples mask 15% of the objects, at least one.
Validation removes, and masks, every object of the validation scenes once.
"""
import math, time, copy, json
import numpy as np, torch, torch.nn.functional as F
import core, metrics


def sched_for(opt, steps_per_epoch, epochs):
    total, warm = epochs * steps_per_epoch, steps_per_epoch
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))


def training_loss(model, kind, Xb, Vb, nc, wvec):
    task = core.KIND_TASK[kind]
    B, dev = Xb.shape[0], Xb.device
    if task == "label":                                       # LMOD: label task only
        vis = Vb; mc = core.label_mask(vis)
        o, _ = model(Xb, vis, mc, torch.zeros(B, dtype=torch.bool, device=dev))
        return F.cross_entropy(o[mc], Xb[:, :, 0][mc], reduction="sum") / B
    vis_h, tgt, joint, _ = core.hide_one_random(Xb, Vb, nc)
    if kind in ("q1", "q1c"):
        _, q = model(Xb, vis_h, torch.zeros_like(vis_h), torch.ones(B, dtype=torch.bool, device=dev))
        return F.cross_entropy(q.reshape(-1, nc + 1), tgt.reshape(-1), weight=wvec, reduction="sum") / B
    if kind in ("q2", "q2c"):
        useq = torch.rand(B, device=dev) < 0.5
        vis = torch.where(useq[:, None], vis_h, Vb)
        mc = core.label_mask(vis) & ~useq[:, None]            # no label mask in removal examples
        o, q = model(Xb, vis, mc, useq)
        loss = F.cross_entropy(o[mc], Xb[:, :, 0][mc], reduction="sum") / B
        if useq.any(): loss = loss + F.cross_entropy(q[useq].reshape(-1, nc + 1), tgt[useq].reshape(-1), weight=wvec, reduction="sum") / B
        return loss
    if kind in ("d1", "ds"):
        return F.cross_entropy(model(Xb, vis_h)[1], joint)
    if kind == "d2":
        useq = torch.rand(B, device=dev) < 0.5
        vis = torch.where(useq[:, None], vis_h, Vb)
        mc = core.label_mask(vis) & ~useq[:, None]
        lab, j = model(Xb, vis, mc)
        loss = F.cross_entropy(lab[mc], Xb[:, :, 0][mc], reduction="sum") / B
        if useq.any(): loss = loss + F.cross_entropy(j[useq], joint[useq], reduction="sum") / B
        return loss
    if kind == "seq":
        yc, yh = joint % nc, joint // nc
        _, cl, pl = model(Xb, vis_h, true_class=yc)
        return F.cross_entropy(cl, yc) + F.cross_entropy(pl, yh)
    raise ValueError(kind)


def val_score(model, kind, X, V, nc, device):
    task = core.KIND_TASK[kind]
    res = metrics.means(metrics.evaluate(model, X, V, nc, device, removal=task != "label", label_task=task != "removal"))
    if task == "label": return res["lab1"], res
    if task == "removal": return res["cls5"], res
    return (res["lab1"] + res["cls5"]) / 2, res


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def train_model(kind, seed, train, val, nc, epochs, device, bs=256, lr=3e-4, log=print, step_hook=None):
    """train, val: (X, V) tensors. Returns the weights of the best validation epoch, the history and the run info."""
    Xtr, Vtr = train
    torch.manual_seed(seed); np.random.seed(seed)
    model = core.build_model(kind, nc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    spe = len(Xtr) // bs
    sch = sched_for(opt, spe, epochs)
    wvec = torch.ones(nc + 1, device=device); wvec[nc] = 0.2
    best, best_sd, best_ep, hist, t0 = -1.0, None, 0, [], time.time()
    for ep in range(epochs):
        model.train()                                           # validation switches the model to eval mode
        perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(perm) - bs + 1, bs):
            if step_hook: step_hook(model)
            Xb, Vb = Xtr[perm[i:i + bs]], Vtr[perm[i:i + bs]]
            loss = training_loss(model, kind, Xb, Vb, nc, wvec)
            if not torch.isfinite(loss): raise FloatingPointError(f"{kind} s{seed}: loss is not finite, training stopped")
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        score, res = val_score(model, kind, val[0], val[1], nc, device)
        if not np.isfinite(score): raise FloatingPointError(f"{kind} s{seed}: validation score is not finite")
        if score > best: best, best_sd, best_ep = score, copy.deepcopy(model.state_dict()), ep + 1
        hist.append(dict(ep=ep + 1, sec=round(time.time() - t0), score=round(score, 4), **{k: round(v, 4) for k, v in res.items()}))
        log(json.dumps(dict(kind=kind, seed=seed, **hist[-1]), ensure_ascii=False))
    info = dict(kind=kind, seed=seed, epochs=epochs, best_epoch=best_ep, best_score=round(best, 4), gpu=gpu_name(),
                minutes=round((time.time() - t0) / 60, 1), params=int(sum(p.numel() for p in model.parameters())))
    return best_sd, hist, info
