"""Puts the files that are new since the last call into a separate zip in DEST, so that long runs can be saved step by step."""
import json, os, zipfile


def zip_new(src, dest, label):
    os.makedirs(dest, exist_ok=True)
    state_f = os.path.join(dest, f".{label}.zipped.json")
    done = set(json.load(open(state_f))) if os.path.exists(state_f) else set()
    files = sorted(f for f in os.listdir(src) if os.path.isfile(os.path.join(src, f)) and f not in done)
    if not files: return None
    n = len([f for f in os.listdir(dest) if f.startswith(label + "_part")]) + 1
    path = os.path.join(dest, f"{label}_part{n:02d}.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files: z.write(os.path.join(src, f), f)
    json.dump(sorted(done | set(files)), open(state_f, "w"))
    print(f"zip written: {path} ({len(files)} files)", flush=True)
    return path
