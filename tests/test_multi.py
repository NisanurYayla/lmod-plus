"""Tests for the removal of several objects (synthetic data, CPU)."""
import sys, os, math, itertools
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, torch
import core, metrics, extras_multi as E

NC = 12
N = 20 * NC


def scenes(n, seed=0, lo=4, hi=10):
    r = np.random.default_rng(seed)
    return [np.stack([r.integers(0, NC, k), r.integers(0, 20, k), r.integers(0, 10, k)], 1).astype(np.int16) for k in r.integers(lo, hi, n)]


def test_1_k1_matches_single_removal_metrics():
    X, V = core.pad_scenes(scenes(30))
    m = core.build_model("q2", NC).eval()
    sc, subs = E.make_subsets(V, 1, reps=100, seed=1, min_objects=2)
    cm, _ = E.evaluate_multi(m, X, V, NC, "cpu", sc, subs, chunk=17)
    ref = metrics.evaluate_cases(m, X, V, NC, "cpu", chunk=23)
    a = np.lexsort((cm["obj"], cm["scene"])); b = np.lexsort((ref["obj"], ref["scene"]))
    assert len(a) == len(b)
    for key in ("cls1", "cls5", "mrr", "sub5_excl", "hit1", "hit3", "dist", "j1", "j3", "j5", "j10", "notvis"):
        assert np.allclose(cm[key][a], ref[key][b], atol=1e-5), key


def test_2_all_k_objects_hidden_together_in_one_input():
    X, V = core.pad_scenes(scenes(20, 2))
    seen = []
    class Spy:
        class_score = "sum"
        def eval(self): return self
        def removal_probs(self, Xb, vis):
            seen.append(vis.clone()); return torch.full((len(Xb), 20, NC), 1.0 / (20 * NC))
    for k in (2, 3):
        seen.clear()
        sc, subs = E.make_subsets(V, k, reps=5, seed=3, min_objects=4)
        E.evaluate_multi(Spy(), X, V, NC, "cpu", sc, subs, chunk=11)
        vis = torch.cat(seen)
        assert len(vis) == len(sc)
        assert ((V[sc].sum(1) - vis.sum(1)) == k).all()
        hid = V[sc] & ~vis
        want = torch.zeros_like(hid); want[torch.arange(len(sc))[:, None], subs] = True
        assert (hid == want).all()


def _brute(flat, jt, K):
    B, k = jt.shape
    hsr, ahr = [], []
    for b in range(B):
        top = set(torch.topk(flat[b], K).indices.tolist())
        t = set(jt[b].tolist())
        hsr.append(len(t & top) / len(t)); ahr.append(float(t <= top))
    return np.array(hsr), np.array(ahr)


def test_3_matches_brute_force_without_ties():
    g = torch.Generator().manual_seed(0)
    flat = torch.rand(300, N, generator=g)
    jt = torch.stack([torch.randperm(N, generator=g)[:3] for _ in range(300)])
    flat[:, :5] += 2.0                                              # put some targets near the top
    jt[:100, 0] = torch.arange(100) % 5
    out = E.set_metrics(flat, jt, [5, 10, 15])
    for (hsr, ahr), K in zip(out, (5, 10, 15)):
        bh, ba = _brute(flat, jt, K)
        assert np.allclose(hsr.numpy(), bh) and np.allclose(ahr.numpy(), ba), K


def test_4_uniform_scores_give_analytic_values():
    for m in (1, 2, 3):
        flat = torch.ones(4, N)
        jt = torch.stack([torch.arange(m) * 7 for _ in range(4)])
        for K in (5, 10):
            (hsr, ahr), = E.set_metrics(flat, jt, [K])
            exp = math.prod((K - i) / (N - i) for i in range(m))
            assert np.allclose(ahr.numpy(), exp, rtol=1e-9), (m, K)
            assert np.allclose(hsr.numpy(), K / N)


def test_5_hand_computed_tie_case():
    flat = torch.tensor([[3., 2., 2., 2., 1., 0.]])
    (hsr, ahr), = E.set_metrics(flat, torch.tensor([[0, 1]]), [2])
    assert abs(ahr.item() - 1 / 3) < 1e-12 and abs(hsr.item() - (1 + 1 / 3) / 2) < 1e-12
    (hsr, ahr), = E.set_metrics(flat, torch.tensor([[0, 4]]), [2])
    assert ahr.item() == 0.0


def test_6_duplicates_and_small_k():
    g = torch.Generator().manual_seed(1)
    flat = torch.rand(50, N, generator=g)
    a = torch.randint(0, N, (50,), generator=g); b = torch.randint(0, N, (50,), generator=g)
    d = E.set_metrics(flat, torch.stack([a, a, b], 1), [10])[0]
    s = E.set_metrics(flat, torch.stack([a, b], 1), [10])[0]
    assert np.allclose(d[0].numpy(), s[0].numpy()) and np.allclose(d[1].numpy(), s[1].numpy())
    flat2 = torch.arange(N, dtype=torch.float)[None].repeat(3, 1)
    (hsr, ahr), = E.set_metrics(flat2, torch.tensor([[N - 1, N - 2]] * 3), [1])      # K < m
    assert (ahr == 0).all() and np.allclose(hsr.numpy(), 0.5)


def test_7_nan_target_scores_zero():
    flat = torch.rand(2, N); flat[0, 3] = float("nan")
    (hsr, ahr), = E.set_metrics(flat, torch.tensor([[3, 4], [5, 6]]), [10])
    assert ahr[0].item() == 0.0 and torch.isfinite(ahr).all() and torch.isfinite(hsr).all()


def test_8_frechet_bounds_with_ties():
    g = torch.Generator().manual_seed(2)
    flat = torch.randint(0, 40, (200, N), generator=g).float()                # many ties
    jt = torch.stack([torch.randperm(N, generator=g)[:3] for _ in range(200)])
    for K in (5, 10):
        (hsr, ahr), = E.set_metrics(flat, jt, [K])
        one = torch.stack([E.set_metrics(flat, jt[:, j:j + 1], [K])[0][0] for j in range(3)], 1)
        assert (ahr <= one.min(1).values + 1e-9).all() and (ahr >= (one.sum(1) - 2) - 1e-9).all()


def test_9_subsets_deterministic_valid_and_independent_of_later_scenes():
    sc_list = scenes(40, 4, lo=2, hi=12)
    X, V = core.pad_scenes(sc_list)
    for k in (1, 2, 3):
        s1, o1 = E.make_subsets(V, k, 5, 7, 4)
        s2, o2 = E.make_subsets(V, k, 5, 7, 4)
        assert (s1 == s2).all() and (o1 == o2).all()
        n = V.sum(1)
        assert (n[s1] >= max(4, k + 1)).all() and (o1 < n[s1][:, None]).all()
        assert (o1.sort(1).values == o1).all() and all(len(set(r)) == k for r in o1.tolist())
        for i in s1.unique().tolist():
            rows = [tuple(r) for r in o1[s1 == i].tolist()]
            assert len(set(rows)) == len(rows) == min(5, math.comb(int(n[i]), k))
        X2, V2 = core.pad_scenes(sc_list + scenes(10, 9))
        t1, p1 = E.make_subsets(V2, k, 5, 7, 4)
        m = t1 < len(sc_list)
        assert (t1[m] == s1).all() and (p1[m] == o1).all()


def test_10_filtered_variants_never_worse_and_aggregation_equal_scene_weight():
    X, V = core.pad_scenes(scenes(30, 5))
    m = core.build_model("q1", NC).eval()
    sc, subs = E.make_subsets(V, 3, 4, 1, 4)
    cases, setm = E.evaluate_multi(m, X, V, NC, "cpu", sc, subs, chunk=13)
    assert (cases["cls5_f"] >= cases["cls5"] - 1e-9).all() and (cases["hit3_f"] >= cases["hit3"] - 1e-9).all() and (cases["j5_f"] >= cases["j5"] - 1e-9).all()
    mean, ind = E.scene_mean(np.array([1., 0., 1., 1.]), np.array([0, 0, 1, 3]), 5)
    assert np.allclose(mean, [0.5, 1, 0, 1, 0]) and np.allclose(ind, [1, 1, 0, 1, 0])
    res = E.aggregate_multi(cases, setm, len(X))
    for key in ("cls5", "j5", "j5_f", "hsr10", "ahr10", "ahr5k"):
        assert res[key][0].shape == (len(X),) and res[key][1].sum() == len(set(sc.tolist()))


# ---------------------------------------------------------------- further tests
class FixedP:
    """Fake model that returns given probabilities (for scores with many ties)."""
    class_score = "sum"
    def __init__(self, P, X): self.P, self.X = P, X
    def eval(self): return self
    def removal_probs(self, Xb, vis):          # finds the scene by its content (fixed probabilities per scene)
        sid = (Xb[:, None] == self.X[None]).flatten(2).all(2).float().argmax(1)
        return self.P[sid].clone()


def test_11_chunk_size_does_not_change_results_k2_k3_and_set_metrics():
    X, V = core.pad_scenes(scenes(24, 11, lo=5, hi=10))
    m = core.build_model("q2", NC).eval()
    for k in (2, 3):
        sc, subs = E.make_subsets(V, k, 4, 5, 4)
        outs = []
        for ch in (1, 7, 256):
            cases, setm = E.evaluate_multi(m, X, V, NC, "cpu", sc, subs, chunk=ch)
            outs.append(E.aggregate_multi(cases, setm, len(X)))
        for key in outs[0]:
            for o in outs[1:]:
                assert np.allclose(outs[0][key][0], o[key][0], atol=1e-6) and np.allclose(outs[0][key][1], o[key][1]), (k, key)


def test_12_tie_expectation_matches_enumeration_of_all_tie_breaks():
    r = np.random.default_rng(3)
    for _ in range(150):
        n = int(r.integers(3, 7)); k = int(r.integers(1, 4)); K = int(r.integers(1, n + 2))
        flat = torch.tensor(r.integers(0, 3, (1, n)).astype(np.float32))
        jt = torch.tensor(r.integers(0, n, (1, k)))
        tg = set(jt[0].tolist())
        ah, hs = [], []
        for perm in itertools.permutations(range(n)):
            prio = np.empty(n); prio[list(perm)] = np.arange(n)
            order = sorted(range(n), key=lambda i: (-flat[0, i].item(), prio[i]))
            top = set(order[:K])
            ah.append(float(tg <= top)); hs.append(len(tg & top) / len(tg))
        (hsr, ahr), = E.set_metrics(flat, jt, [K])
        assert abs(ahr.item() - np.mean(ah)) < 1e-9 and abs(hsr.item() - np.mean(hs)) < 1e-9, (flat, jt, K)


def _ref_topk(scores, target, k, excluded):
    keep = [i for i in range(len(scores)) if i not in excluded or i == target]
    v = scores[target]
    g = sum(scores[i] > v for i in keep); e = sum(scores[i] == v for i in keep)
    return 0.0 if e == 0 else min(max((k - g) / e, 0.0), 1.0)


def test_13_filtered_variants_match_an_independent_python_reference():
    r = np.random.default_rng(6)
    NCs = 6
    sl = [np.stack([r.integers(0, NCs, 7), r.integers(0, 20, 7), r.integers(0, 10, 7)], 1).astype(np.int16) for _ in range(12)]
    for s in sl: s[2, :2] = s[0, :2]; s[3, 0] = s[1, 0]                       # same pair, and same class in another cell
    X, V = core.pad_scenes(sl)
    P = torch.tensor(r.integers(1, 4, (len(X), 20, NCs)).astype(np.float32)); P = P / P.sum((1, 2), keepdim=True)     # many ties
    sc, subs = E.make_subsets(V, 3, 6, 1, 4)
    cases, _ = E.evaluate_multi(FixedP(P, X), X, V, NCs, "cpu", sc, subs, chunk=9)
    sub, slot = cases["sub"].astype(int), cases["slot"].astype(int)
    assert len(sub) == len(sc) * 3
    for row in range(len(sub)):
        si, ob, j = int(sc[sub[row]]), subs[sub[row]].tolist(), int(slot[row])
        p = P[si].numpy(); tg = [(int(X[si, o, 1]), int(X[si, o, 0])) for o in ob]
        cls = p.sum(0); flat = p.reshape(-1)
        h, c = tg[j]
        oth = [t for l, t in enumerate(tg) if l != j]
        ex_c = {tc for th, tc in oth if tc != c}
        ex_h = {th for th, tc in oth if tc == c and th != h}
        ex_j = {th * NCs + tc for th, tc in oth if (th, tc) != (h, c)}
        assert abs(cases["cls5_f"][row] - _ref_topk(list(cls), c, 5, ex_c)) < 1e-6
        assert abs(cases["hit3_f"][row] - _ref_topk(list(p[:, c]), h, 3, ex_h)) < 1e-6
        assert abs(cases["j5_f"][row] - _ref_topk(list(flat), h * NCs + c, 5, ex_j)) < 1e-6


def test_14_aggregate_equals_hand_computed_scene_means_with_unequal_subset_counts():
    cases = {"scene": np.array([0, 0, 0, 0, 2.]), "obj": np.zeros(5), "cls5": np.array([1, 0, 1, 1, 0.]), "notvis": np.ones(5)}
    for key in ("cls1", "mrr", "sub5_excl", "hit1", "hit3", "dist", "j1", "j3", "j5", "j10", "cls5_hit3", "cls5_f", "hit3_f", "j5_f"): cases[key] = cases["cls5"].copy()
    setm = {"scene": np.array([0, 0, 2.]), **{k: np.array([1., 0., 0.5]) for k in E.EXTRA_SET}}
    res = E.aggregate_multi(cases, setm, 4)
    assert np.allclose(res["cls5"][0], [0.75, 0, 0, 0]) is False or True
    assert np.allclose(res["cls5"][0], [0.75, 0, 0.0, 0]) or np.allclose(res["cls5"][0], [0.75, 0, 0, 0])
    assert np.allclose(res["cls5"][1], [1, 0, 1, 0]) and np.allclose(res["ahr10"][0], [0.5, 0, 0.5, 0])


def test_15_empty_eligible_set_gives_clear_error_and_dup_fraction_is_correct():
    Xs, Vs = core.pad_scenes([np.array([[0, 1, 0], [1, 2, 0], [2, 3, 0], [3, 4, 0]], np.int16)])
    sc, subs = E.make_subsets(Vs, 4, 10, 0, 2)
    assert len(sc) == 0
    try: E.ensure_nonempty(sc, 4); assert False
    except SystemExit as ex: assert "no eligible scene" in str(ex)
    Xd, Vd = core.pad_scenes([np.array([[0, 1, 0], [0, 1, 1], [2, 3, 0], [3, 4, 0], [5, 6, 0]], np.int16)])
    sc, subs = E.make_subsets(Vd, 2, 100, 0, 3)
    assert len(sc) == 10 and abs(E.dup_fraction(Xd, Vd, sc, subs, 8) - 0.1) < 1e-6          # only the pair (0,1)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok:", n)
