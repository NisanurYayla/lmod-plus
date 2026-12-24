"""Training. Reads {ds}_trainval.pkl only and has no path to the test file.
Example: python run_train.py --data DIR --ds coco --kinds q1 q2 --seeds 66 67 68 --epochs 20 --out CKPT [--tag trial]
"""
import argparse, hashlib, json, os, pickle, torch
import core, train, snapshot
import splits as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--ds", required=True, choices=["coco", "ade"])
    ap.add_argument("--kinds", nargs="+", required=True); ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True); ap.add_argument("--out", required=True); ap.add_argument("--tag", default="final")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = pickle.load(open(f"{a.data}/{a.ds}_trainval.pkl", "rb"))
    man = json.load(open(f"{a.data}/{a.ds}_manifest.json"))
    assert man["protocol"] == S.PROTOCOL
    for k in ("train", "val"):                                   # training and validation ids must match the manifest
        assert S._digest(D[f"{k}_ids"]) == man["sha256"][k], f"{k} ids do not match the manifest"
    nc = len(D["names"])
    tr, va = core.pad_scenes(D["train"], dev), core.pad_scenes(D["val"], dev)
    code_sha, data_sha = S.code_hash(), S.data_hash(*tr, *va)
    for seed in a.seeds:
        for kind in a.kinds:
            name = f"{S.PROTOCOL}_{a.ds}_{a.tag}_{kind}_s{seed}"
            if os.path.exists(f"{a.out}/{name}.json"):
                old = json.load(open(f"{a.out}/{name}.json"))["info"]
                assert (old.get("epochs"), old.get("manifest"), old.get("data_sha")) == (a.epochs, man["sha256"], data_sha) and S.same_code(old.get("code_sha")), f"{name}: saved settings, code or data differ from the present ones; remove the old run by hand"
                print("already done with the same settings, skipped:", name); continue
            sd, hist, info = train.train_model(kind, seed, tr, va, nc, a.epochs, dev, log=lambda s: print(s, flush=True))
            info.update(ds=a.ds, tag=a.tag, protocol=S.PROTOCOL, manifest=man["sha256"], code_sha=code_sha, data_sha=data_sha)
            torch.save(sd, f"{a.out}/{name}.pt")
            json.dump(dict(info=info, hist=hist), open(f"{a.out}/{name}.json", "w"), ensure_ascii=False)
            print(json.dumps(info), flush=True)
        snapshot.zip_new(a.out, a.out.rstrip("/") + "_zips", f"{a.ds}_{a.tag}")      # zip of the new models after each seed


if __name__ == "__main__":
    main()
