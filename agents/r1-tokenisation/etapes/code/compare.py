"""Comparaison au bit pres entre l'execution normale et les etapes R1."""
import argparse
import hashlib
import json
import os

import numpy as np


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def same_bytes(a, b):
    if os.path.getsize(a) != os.path.getsize(b):
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x = fa.read(1 << 20)
            y = fb.read(1 << 20)
            if x != y:
                return False
            if not x:
                return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref, run = os.path.abspath(a.ref), os.path.abspath(a.run)
    mapping = {
        "bpe.json": (os.path.join(ref, "bpe.json"),
                     os.path.join(run, "ckpt/train_bpe/bpe.json")),
        "train.txt": (os.path.join(ref, "train.txt"),
                      os.path.join(run, "ckpt/prep_train/train.txt")),
        "toktext.txt": (os.path.join(ref, "toktext.txt"),
                        os.path.join(run, "ckpt/prep_train/toktext.txt")),
        "valid.txt": (os.path.join(ref, "valid.txt"),
                      os.path.join(run, "ckpt/prep_valid/valid.txt")),
        "train_ids.npy": (os.path.join(ref, "train_ids.npy"),
                          os.path.join(run, "ckpt/concat_train/train_ids.npy")),
        "valid_ids.npy": (os.path.join(ref, "valid_ids.npy"),
                          os.path.join(run, "ckpt/encode_valid/valid_ids.npy")),
    }
    entries = {}
    all_ok = True
    for name, (p, q) in mapping.items():
        e = {"ref_path": p, "run_path": q}
        for side, path in (("ref", p), ("run", q)):
            if not os.path.exists(path):
                e[side + "_exists"] = False
            else:
                e[side + "_exists"] = True
                e[side + "_bytes"] = os.path.getsize(path)
                e[side + "_sha256"] = sha_file(path)
        e["sha_equal"] = (e.get("ref_sha256") == e.get("run_sha256")
                          and e.get("ref_exists") and e.get("run_exists"))
        e["bytes_equal"] = bool(e.get("ref_exists") and e.get("run_exists")
                               and same_bytes(p, q))
        if name.endswith(".npy"):
            ra = np.load(p, mmap_mode="r")
            qa = np.load(q, mmap_mode="r")
            e["ref_shape"] = list(ra.shape)
            e["run_shape"] = list(qa.shape)
            e["ref_dtype"] = str(ra.dtype)
            e["run_dtype"] = str(qa.dtype)
            e["array_equal"] = bool(ra.shape == qa.shape and ra.dtype == qa.dtype
                                    and np.array_equal(ra, qa))
            e["first_ref"] = [int(x) for x in ra[:8]]
            e["first_run"] = [int(x) for x in qa[:8]]
            e["last_ref"] = [int(x) for x in ra[-8:]]
            e["last_run"] = [int(x) for x in qa[-8:]]
            ok = e["bytes_equal"] and e["array_equal"]
        else:
            ok = e["bytes_equal"]
        e["identical"] = bool(ok)
        all_ok = all_ok and ok
        entries[name] = e
    man_path = os.path.join(run, "ckpt/manifest/manifest.json")
    man = json.load(open(man_path, encoding="utf-8")) if os.path.exists(man_path) else None
    res = {"ref": ref, "run": run, "all_identical": all_ok, "files": entries,
           "manifest_train_tokens": man["train_tokens"] if man else None,
           "manifest_valid_tokens": man["valid_tokens"] if man else None}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for name, e in entries.items():
        print(f"{name:16s} identique={e['identical']} "
              f"sha_ref={e.get('ref_sha256','-')[:12]} sha_run={e.get('run_sha256','-')[:12]}"
              + (f" tokens={e.get('run_shape')}" if name.endswith('.npy') else ""))
    print("TOUT IDENTIQUE AU BIT PRES:", all_ok)
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
