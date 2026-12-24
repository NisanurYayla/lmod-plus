"""Choice of the main model from the trial runs (tag=trial, validation data only).
Rule, fixed before training: take the two-task q2 unless its joint Top-5 (j5) is more than 1 point (0.01) below that of q1.
Each run counts with its best epoch, and the runs are averaged over the seeds."""
import glob, json, sys
import numpy as np
import splits as S

def best_row(path):
    h = json.load(open(path)); b = h["info"]["best_epoch"]; return [r for r in h["hist"] if r["ep"] == b][0]

def main(ckpt, ds, margin=0.01):
    m, meta = {}, {}
    for kind in ("q1", "q2"):
        files = sorted(glob.glob(f"{ckpt}/{S.PROTOCOL}_{ds}_trial_{kind}_s*.json"))
        meta[kind] = (sorted(f.rsplit("_s", 1)[1] for f in files), sorted({json.load(open(f))["info"]["epochs"] for f in files}))
        rows = [best_row(f) for f in files]
        assert len(rows) >= 3, f"{kind}: no trial run or fewer than 3 seeds ({len(rows)}); cannot choose the main model"
        m[kind] = float(np.mean([r["j5"] for r in rows])); print(kind, "validation j5 (mean over seeds):", round(m[kind], 4), "| seeds:", len(rows))
    assert meta["q1"] == meta["q2"], f"q1 and q2 trials used different seeds or epochs: {meta}"
    choice = "q2" if m["q1"] - m["q2"] <= margin else "q1"
    print("main model:", choice, "(difference q1 - q2 =", round(m["q1"] - m["q2"], 4), ", margin", margin, ")"); return choice

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
