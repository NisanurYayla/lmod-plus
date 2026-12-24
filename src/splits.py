"""Scenes, data splits and the manifest.

Rules: no crowd annotations, no objects below 0.05% of the image area, at least 2 objects,
the 30 largest objects, a 4 x 5 grid and 10 logarithmic size bins.

Splits (same steps for COCO and ADE20K):
  1. The first split of the project is reproduced: scenes in file order, permutation with rng(66), 5% validation, the rest training.
  2. The test scenes are taken from that training part. The validation part stays as it is.
  3. The image lists go into the manifest and are fixed before training.
"""
import json, hashlib
import numpy as np

PROTOCOL = "rev2"
RELEASED_CODE_SHA = "c485085fdc9e845199466f415e9df461782437fefefba5be7d36a04b987b1543"      # training code of the released checkpoints
OLD_SEED = 66                 # seed of the first split
VAL_FRAC = 0.05
NEW_TEST_SEED = 2027          # seed of the test scenes
COCO_NEW_TEST_N = 5000
ADE_NEW_TEST_N = 1500
NCELL_R, NCELL_C = 4, 5
MIN_AREA = 0.0005
MAX_OBJ = 30
EDGES = np.logspace(-4, 0, 11)[1:-1]      # 10 size bins


# ---------------------------------------------------------------- scenes
def box_to_row(cls, box_xywh, w, h):
    """One object as (class, cell, size bin, area), or None if it breaks a rule."""
    x, y, bw, bh = box_xywh
    if bw <= 0 or bh <= 0:
        return None
    area = bw * bh / (w * h)
    if area < MIN_AREA:
        return None
    col = min(int((x + bw / 2) / w * NCELL_C), NCELL_C - 1)
    row = min(int((y + bh / 2) / h * NCELL_R), NCELL_R - 1)
    size = int(np.clip(np.digitize(area, EDGES), 0, 9))
    return (cls, row * NCELL_C + col, size, area)


def finish_scene(rows):
    """Scene array from the object rows: at least 2 objects, the 30 largest."""
    if len(rows) < 2:
        return None
    rows = sorted(rows, key=lambda r: -r[3])[:MAX_OBJ]
    return np.array([r[:3] for r in rows], dtype=np.int16)


def load_coco_scenes(ann_json_path):
    """Reads a COCO instances_*.json file. Returns scenes, image ids and class names,
    in the order in which the images first appear in the annotations."""
    d = json.load(open(ann_json_path))
    cats = sorted(c["id"] for c in d["categories"])
    cat2idx = {c: i for i, c in enumerate(cats)}
    names = {cat2idx[c["id"]]: c["name"] for c in d["categories"]}
    imgs = {im["id"]: (im["width"], im["height"]) for im in d["images"]}
    rows = {}
    for a in d["annotations"]:
        if a.get("iscrowd", 0):
            continue
        w, h = imgs[a["image_id"]]
        r = box_to_row(cat2idx[a["category_id"]], a["bbox"], w, h)
        if r is not None:
            rows.setdefault(a["image_id"], []).append(r)
    scenes, ids = [], []
    for k, v in rows.items():
        s = finish_scene(v)
        if s is not None:
            scenes.append(s)
            ids.append(int(k))
    return scenes, ids, names


# ---------------------------------------------------------------- splits
def reproduce_old_split(ids, seed=OLD_SEED, val_frac=VAL_FRAC):
    """Reproduces the first split. ids must be in file order."""
    ids = list(ids)
    perm = np.random.default_rng(seed).permutation(len(ids))
    nv = int(round(val_frac * len(ids)))
    old_val = [ids[i] for i in perm[:nv]]
    old_train = [ids[j] for j in perm[nv:]]
    return old_train, old_val


def carve_new_test(old_train_ids, n_test, seed=NEW_TEST_SEED):
    """Takes the test scenes from the first training part. Returns (new_train, new_test)."""
    old_train_ids = list(old_train_ids)
    if n_test >= len(old_train_ids):
        raise ValueError("the test set must be smaller than the training set")
    perm = np.random.default_rng(seed).permutation(len(old_train_ids))
    new_test = [old_train_ids[i] for i in perm[:n_test]]
    new_train = [old_train_ids[j] for j in perm[n_test:]]
    return new_train, new_test


def make_split(all_ids, n_test):
    old_train, old_val = reproduce_old_split(all_ids)
    new_train, new_test = carve_new_test(old_train, n_test)
    split = {"train": new_train, "val": old_val, "test": new_test}
    check_split(split, all_ids)
    return split


def check_split(split, all_ids):
    """Checks that the splits do not overlap and cover all scenes."""
    tr, va, te = set(split["train"]), set(split["val"]), set(split["test"])
    assert not (tr & va), "training and validation overlap"
    assert not (tr & te), "training and test overlap"
    assert not (va & te), "validation and test overlap"
    assert len(tr) == len(split["train"]) and len(va) == len(split["val"]) and len(te) == len(split["test"]), "repeated ids"
    assert tr | va | te == set(all_ids), "the splits do not cover all scenes"
    return True


# ---------------------------------------------------------------- manifest
def _digest(ids):
    return hashlib.sha256(",".join(str(i) for i in sorted(ids)).encode()).hexdigest()


def build_manifest(dataset, split, extra_ids=None, note=""):
    m = {
        "protocol": PROTOCOL, "dataset": dataset, "old_seed": OLD_SEED,
        "val_frac": VAL_FRAC, "new_test_seed": NEW_TEST_SEED,
        "counts": {k: len(v) for k, v in split.items()},
        "sha256": {k: _digest(v) for k, v in split.items()},
        "ids": {k: [int(i) if not isinstance(i, str) else i for i in v] for k, v in split.items()},
        "note": note,
    }
    if extra_ids is not None:               # for example the val2017 images
        m["secondary_test_ids"] = list(extra_ids)
        m["sha256"]["secondary_test"] = _digest(extra_ids)
    return m


def save_manifest(m, path):
    json.dump(m, open(path, "w"))


def verify_manifest(m, all_ids):
    """Compares a saved manifest with a freshly computed split, hashes included."""
    for k, v in m["ids"].items():
        assert _digest(v) == m["sha256"][k], f"{k} list is corrupted"
    check_split(m["ids"], all_ids)
    if "secondary_test_ids" in m: assert _digest(m["secondary_test_ids"]) == m["sha256"]["secondary_test"], "list of the secondary set is corrupted"
    again = make_split(all_ids, m["counts"]["test"])
    for k in ("train", "val", "test"):
        assert again[k] == m["ids"][k], f"{k} does not match the recomputed split"
    return True


def select(scenes, ids, id_list):
    """Picks scenes by id, in the order of id_list."""
    pos = {i: p for p, i in enumerate(ids)}
    return [scenes[pos[i]] for i in id_list]


def code_hash(root=None):
    """Hash of the files that determine training. It is saved with every checkpoint."""
    import os
    root = root or os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for f in ("core.py", "train.py", "splits.py"): h.update(open(os.path.join(root, f), "rb").read())
    return h.hexdigest()


def same_code(saved):
    """True for checkpoints trained with this code. The released ones carry the hash from before the comments were edited."""
    return saved in (code_hash(), RELEASED_CODE_SHA)


def data_hash(*tensors):
    """Hash of the scene content used for training."""
    h = hashlib.sha256()
    for t in tensors: h.update(t.cpu().numpy().tobytes())
    return h.hexdigest()
