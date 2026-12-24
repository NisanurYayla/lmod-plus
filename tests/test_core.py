"""Tests for the models, metrics and evaluation code. Synthetic data, runs on the CPU."""
import sys, os, re, glob
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, torch
import core, train, metrics, baselines

NC = 12
def scenes(n, seed=0, lo=2, hi=9):
    r = np.random.default_rng(seed)
    return [np.stack([r.integers(0, NC, k), r.integers(0, 20, k), r.integers(0, 10, k)], 1).astype(np.int16) for k in r.integers(lo, hi, n)]

def test_1_dropout_active_every_epoch_and_step():
    seen = []
    tr, va = core.pad_scenes(scenes(256)), core.pad_scenes(scenes(64, 1))
    train.train_model("q2", 1, tr, va, NC, 3, "cpu", bs=64, log=lambda s: None, step_hook=lambda m: seen.append(m.training))
    assert len(seen) == 3 * (256 // 64) and all(seen), "model is in eval mode during some training steps"

def test_2_removal_hides_exactly_one_and_target_correct():
    X, V = core.pad_scenes(scenes(200))
    vis, tgt, joint, idx = core.hide_one_random(X, V, NC)
    assert ((V.sum(1) - vis.sum(1)) == 1).all()
    ar = torch.arange(len(X))
    assert (~vis[ar, idx] & V[ar, idx]).all()
    assert (joint == X[ar, idx, 1] * NC + X[ar, idx, 0]).all()
    assert ((tgt != NC).sum(1) == 1).all() and (tgt[ar, X[ar, idx, 1]] == X[ar, idx, 0]).all()

def test_3_removal_examples_have_no_label_masks_and_label_examples_do():
    X, V = core.pad_scenes(scenes(400))
    wv = torch.ones(NC + 1); wv[NC] = 0.2
    masks = []
    orig = core.label_mask
    m = core.build_model("q2", NC)
    class Spy(torch.nn.Module):
        def __init__(s, inner): super().__init__(); s.inner = inner
        def forward(s, X, vis, mc, useq): masks.append((vis.clone(), mc.clone(), useq.clone())); return s.inner(X, vis, mc, useq)
    train.training_loss(Spy(m), "q2", X, V, NC, wv)
    vis, mc, useq = masks[0]
    assert not mc[useq].any(), "removal examples contain a label mask"
    assert mc[~useq].any(1).all(), "some label examples have no mask"
    assert (mc & ~vis).sum() == 0

def test_4_label_mask_rate_and_minimum():
    vis = torch.ones(20000, 20, dtype=torch.bool)
    r = core.label_mask(vis)
    assert r.any(1).all()
    rate = r.float().mean().item()
    assert 0.15 < rate < 0.21, rate                        # 0.15 plus at least one (about 0.19 for 20 objects)

def test_5_no_leak_of_deleted_object_into_prediction():
    torch.manual_seed(0)
    X, V = core.pad_scenes(scenes(64))
    for kind in ("q1", "d1", "ds", "seq"):
        m = core.build_model(kind, NC).eval()
        s, o = core.all_cases(V); s, o = s[:64], o[:64]
        Xb, vis, yc, yh = core.hide_cases(X, V, s, o)
        p1 = m.removal_probs(Xb, vis)
        X2 = Xb.clone(); ar = torch.arange(len(s))
        X2[ar, o, 0] = (X2[ar, o, 0] + 5) % NC; X2[ar, o, 1] = (X2[ar, o, 1] + 7) % 20     # change the content of the removed object
        p2 = m.removal_probs(X2, vis)
        assert torch.allclose(p1, p2, atol=1e-5), kind

def test_6_evaluation_deletes_every_object_once():
    X, V = core.pad_scenes(scenes(50))
    s, o = core.all_cases(V)
    assert len(s) == int(V.sum())
    assert len({(int(a), int(b)) for a, b in zip(s, o)}) == len(s)
    m = baselines.Baseline.__new__(baselines.Baseline)       # count: totals of metrics.evaluate
    class Const:
        class_score = "sum"
        def eval(self): return self
        def removal_probs(self, X, vis): return torch.full((len(X), 20, NC), 1.0 / (20 * NC))
    res = metrics.evaluate(Const(), X, V, NC, "cpu", weighting="case")
    assert int(res["cls5"][1].sum()) == int(V.sum())

def test_7_metrics_perfect_random_and_ties():
    B = 500
    yc = torch.randint(0, NC, (B,)); yh = torch.randint(0, 20, (B,)); vc = torch.zeros(B, NC, dtype=torch.bool)
    p = torch.zeros(B, 20, NC); p[torch.arange(B), yh, yc] = 1.0
    m = metrics.case_metrics(p, yc, yh, vc, "sum")
    assert m["cls5"].mean() == 1 and m["hit3"].mean() == 1 and m["j5"].mean() == 1
    u = torch.full((B, 20, NC), 1.0 / (20 * NC))             # full ties: expected values
    m = metrics.case_metrics(u, yc, yh, vc, "sum")
    assert abs(m["cls5"].mean() - 5 / NC) < 1e-5 and abs(m["hit3"].mean() - 3 / 20) < 1e-5 and abs(m["j5"].mean() - 5 / (20 * NC)) < 1e-5
    vc2 = torch.zeros(B, NC, dtype=torch.bool); vc2[torch.arange(B), yc] = True      # target class is visible, so it is not in the subset
    assert (metrics.case_metrics(p, yc, yh, vc2, "sum")["notvis"] == 0).all()

def test_8_bootstrap_ci_covers_known_mean_and_diff_rule():
    r = np.random.default_rng(0); N, S = 400, 3
    cnt = np.ones(N); sums = (r.random((S, N)) < 0.6).astype(float)
    d = metrics.boot(sums, cnt, B=500)
    lo, hi = np.percentile(d, [2.5, 97.5]); assert lo < 0.6 < hi and hi - lo < 0.12
    a = (sums, cnt); b = ((r.random((S, N)) < 0.3).astype(float), cnt)
    assert metrics.verdict(metrics.boot_diff(a, b, B=300))[0] == "better"
    assert metrics.verdict(metrics.boot_diff(a, a, B=300), 0.05)[0] == "practically equal"

def test_9_lr_schedule_matches_fixed_epochs_and_training_code_never_touches_test():
    p = torch.nn.Parameter(torch.zeros(1)); opt = torch.optim.AdamW([p], lr=1.0)
    sch = train.sched_for(opt, 10, 5); lrs = []
    for _ in range(50): lrs.append(opt.param_groups[0]["lr"]); opt.step(); sch.step()
    assert lrs[0] < lrs[9] and lrs[-1] < 0.01, "schedule does not reach zero at the fixed number of epochs"
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    for f in ("train.py", "run_train.py", "baselines.py", "core.py", "metrics.py"):
        src = open(os.path.join(root, f)).read()
        assert not re.search(r"_test\.pkl|test_opened|final_eval|secondary", src), f"{f} touches the test or secondary files"

def test_10_scene_weighting_and_new_metrics():
    # two scenes with 2 and 10 objects; scene weighting must give the mean of the scene means
    cases = {"scene": np.array([0] * 2 + [1] * 10, float), "cls5": np.array([1.0] * 2 + [0.0] * 10), "notvis": np.ones(12)}
    sc = metrics.aggregate(cases, 2, "scene"); cs = metrics.aggregate(cases, 2, "case")
    assert abs(metrics.means(sc)["cls5"] - 0.5) < 1e-9 and abs(metrics.means(cs)["cls5"] - 2 / 12) < 1e-9
    B = 300; yc = torch.randint(0, NC, (B,)); yh = torch.randint(0, 20, (B,)); vc = torch.zeros(B, NC, dtype=torch.bool)
    p = torch.zeros(B, 20, NC); p[torch.arange(B), yh, yc] = 1.0
    m = metrics.case_metrics(p, yc, yh, vc, "sum")
    assert m["cls1"].mean() == 1 and m["mrr"].mean() == 1 and m["hit1"].mean() == 1 and m["j1"].mean() == 1 and m["j10"].mean() == 1 and m["dist"].mean() == 0

def test_11_copy_visible_ranks_by_count():
    scenes_ = [np.array([[3, 0, 0], [3, 1, 0], [5, 2, 0], [7, 3, 0]], np.int16)] * 20
    tr = core.pad_scenes(scenes_); st = baselines.make_state(scenes_, NC, "cpu")
    b = baselines.Baseline("c", "copy", "marginal", st, "cpu")
    X, V = tr[0][:1], tr[1][:1].clone(); V[0, 3] = False                     # class 7 is hidden; 3 (twice) and 5 (once) are visible
    cp = b.class_probs(X, V)[0]
    assert cp.argmax() == 3 and cp[3] > cp[5] > cp[7]

def test_12_test_lock_lives_with_data_and_checkpoints_are_mandatory():
    src = open(os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"), "final_eval.py")).read()
    assert 'lock = f"{a.data}/test_opened_' in src and "missing checkpoint" in src

def _cases(n=48, seed=3):
    X, V = core.pad_scenes(scenes(n, seed)); s, o = core.all_cases(V); s, o = s[:n], o[:n]
    return core.hide_cases(X, V, s, o), X, V, s, o

def test_13_deleted_object_class_cell_and_size_never_reach_any_model():
    torch.manual_seed(0)
    (Xb, vis, yc, yh), X, V, s, o = _cases(); ar = torch.arange(len(s))
    for kind in ("q1", "q2", "q1c", "d1", "d2", "ds", "seq", "lmod"):
        m = core.build_model(kind, NC).eval()
        if kind in ("lmod",): continue
        X2 = Xb.clone(); X2[ar, o, 0] = (X2[ar, o, 0] + 3) % NC; X2[ar, o, 1] = (X2[ar, o, 1] + 9) % 20; X2[ar, o, 2] = (X2[ar, o, 2] + 4) % 10
        assert torch.allclose(m.removal_probs(Xb, vis), m.removal_probs(X2, vis), atol=1e-5), kind

def test_14_label_task_hides_answer_and_class_only_ignores_position_and_size():
    torch.manual_seed(0)
    (Xb, vis, yc, yh), X, V, s, o = _cases(); ar = torch.arange(len(s))
    for kind in ("lmod", "q2", "d2"):
        m = core.build_model(kind, NC).eval(); Xf, Vf = X[s], V[s]
        a = m.label_logits(Xf, Vf, o); X2 = Xf.clone(); X2[ar, o, 0] = (X2[ar, o, 0] + 5) % NC
        assert torch.allclose(a, m.label_logits(X2, Vf, o), atol=1e-5), kind + ": the masked class leaks into the model"
    mc, mf = core.build_model("q1c", NC).eval(), core.build_model("q1", NC).eval()
    X2 = Xb.clone(); X2[:, :, 1] = (X2[:, :, 1] + 7) % 20; X2[:, :, 2] = (X2[:, :, 2] + 3) % 10
    assert torch.allclose(mc.removal_probs(Xb, vis), mc.removal_probs(X2, vis), atol=1e-5), "the class-only model sees position or size"
    assert not torch.allclose(mf.removal_probs(Xb, vis), mf.removal_probs(X2, vis), atol=1e-3), "the full model ignores position"

def test_15_hand_computed_scores_exclusion_and_verdicts():
    p = torch.zeros(1, 20, 4); p[0, 0, 1] = 0.5; p[0, 3, 1] = 0.5; p[0, 2, 2] = 0.4
    assert torch.allclose(metrics.class_scores(p, "noisyor")[0], torch.tensor([0.0, 0.75, 0.4, 0.0]))      # 1-(0.5*0.5), 0.4
    assert torch.allclose(metrics.class_scores(p, "sum")[0], torch.tensor([0.0, 1.0, 0.4, 0.0]))
    vc = torch.tensor([[False, True, False, False]]); yc = torch.tensor([2]); yh = torch.tensor([2])
    m = metrics.case_metrics(p, yc, yh, vc, "noisyor")
    assert m["cls1"][0] == 0 and m["sub5_excl"][0] == 1 and m["hit1"][0] == 1 and m["notvis"][0] == 1       # class 1 is visible: without it, class 2 comes first
    rng = np.random.default_rng(0)
    big = np.full(2000, 0.05) + rng.normal(0, 0.001, 2000)
    assert metrics.verdict(big)[0].startswith("better") and "less" not in metrics.verdict(big + 0.04)[0]
    assert metrics.verdict(-big - 0.04)[0] == "worse" and metrics.verdict(-big)[0].startswith("worse")
    assert metrics.verdict(rng.normal(0, 0.001, 2000))[0] == "practically equal"
    assert metrics.verdict(np.full(2000, 0.005))[0].startswith("better") and metrics.verdict(rng.normal(0, 0.02, 2000))[0] == "no difference detected"

def test_16_best_epoch_chosen_nan_stops_and_incomplete_checkpoints_stop():
    tr, va = core.pad_scenes(scenes(128)), core.pad_scenes(scenes(32, 1))
    scripted = iter([(0.2, {}), (0.9, {}), (0.4, {}), (0.3, {})]); orig = train.val_score
    train.val_score = lambda *a, **k: next(scripted)
    try: _, hist, info = train.train_model("q1", 1, tr, va, NC, 4, "cpu", bs=64, log=lambda s: None)
    finally: train.val_score = orig
    assert info["best_epoch"] == 2, "best validation epoch was not chosen"
    orig_loss = train.training_loss; train.training_loss = lambda *a, **k: torch.tensor(float("nan"))
    try:
        try: train.train_model("q1", 1, tr, va, NC, 1, "cpu", bs=64, log=lambda s: None); raise SystemExit("NaN loss was not caught")
        except FloatingPointError: pass
    finally: train.training_loss = orig_loss
    assert metrics.topk_hit(torch.full((2, 5), float("nan")), torch.tensor([0, 1]), 5).sum() == 0, "NaN score gets credit"
    import final_eval, tempfile
    try: final_eval.load_models(tempfile.mkdtemp(), "coco", "final", ["q1"], [66], NC, "cpu", 20, {"sha256": {}}); raise SystemExit("missing checkpoint was not caught")
    except AssertionError: pass

def test_17_code_and_data_hashes_change_with_content():
    import splits as S
    a = core.pad_scenes(scenes(10)); b = core.pad_scenes(scenes(10, 5))
    assert S.data_hash(*a) != S.data_hash(*b) and S.data_hash(*a) == S.data_hash(*a)
    assert len(S.code_hash()) == 64

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok:", n)
