"""Class score of the query models, noisy-OR against the sum over cells (validation data only).
Run before the test set is opened; the result sets --query-score of final_eval.py. Rule, fixed before training: use the sum only if its validation cls5 is more than 1 point better."""
import sys, glob, pickle, torch, numpy as np
import core, metrics
import splits as S
ckpt, data, ds, kind = sys.argv[1:5]; n_expected = int(sys.argv[5]) if len(sys.argv) > 5 else 5
dev = "cuda" if torch.cuda.is_available() else "cpu"
D = pickle.load(open(f"{data}/{ds}_trainval.pkl", "rb")); nc = len(D["names"]); va = core.pad_scenes(D["val"], dev)
out = {"noisyor": [], "sum": []}
assert len(glob.glob(f"{ckpt}/{S.PROTOCOL}_{ds}_final_{kind}_s*.pt")) >= n_expected, "fewer checkpoints than expected; no choice is made"
for f in sorted(glob.glob(f"{ckpt}/{S.PROTOCOL}_{ds}_final_{kind}_s*.pt")):
    m = core.build_model(kind, nc).to(dev); m.load_state_dict(torch.load(f, map_location=dev))
    for cs in out: out[cs].append(metrics.means(metrics.evaluate(m, va[0], va[1], nc, dev, class_score=cs)))
for cs, r in out.items(): print(cs, {k: round(float(np.mean([x[k] for x in r])), 4) for k in ("cls5", "sub5_excl", "j5")})
d = np.mean([x["cls5"] for x in out["sum"]]) - np.mean([x["cls5"] for x in out["noisyor"]])
print("choice:", "sum" if d > 0.01 else "noisyor", "(difference", round(float(d), 4), ")")
