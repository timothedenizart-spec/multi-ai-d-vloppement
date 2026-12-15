"""Execution normale de reference (sans etapes) : le chemin de tokexp.py.

Un seul processus, fonctions tokexp.py appelees telles quelles :
raw_train_text, get_tokenizer (apprentissage BPE), enc (tranches de 2 M),
valid_text. Le pic RSS inclut l'import de tokexp (donc torch), comme dans
un run normal. Sert de temoin pour l'invariance au bit pres.

Usage :
  python3 ref_normal.py --tok bpe1024 --chars 10000000 --tokchars 3000000 \
      --seed 0 --corpus-dir /chemin/corpus --out-dir /chemin/ref_10M
"""
import argparse
import hashlib
import importlib.util
import json
import os
import resource
import shutil
import sys
import time

T_START = time.time()
CPU_START = time.process_time()


def find_tokexp():
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(here, "..", "..", "tokexp.py"),
             os.path.join(here, "..", "..", "code", "tokexp.py"),
             os.path.join(here, "..", "tokexp.py")]
    for c in cands:
        c = os.path.abspath(c)
        if os.path.exists(c):
            return c
    raise SystemExit("tokexp.py introuvable autour de " + here)


def vmhwm():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return 0


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="bpe1024")
    ap.add_argument("--chars", type=int, default=10_000_000)
    ap.add_argument("--tokchars", type=int, default=3_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokexp", default=None)
    a = ap.parse_args()
    tokexp_path = a.tokexp or find_tokexp()
    out = os.path.abspath(a.out_dir)
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(out, "_cache")
    shutil.rmtree(cache, ignore_errors=True)
    os.makedirs(os.path.join(cache, "tok"), exist_ok=True)
    t0 = time.time()
    spec = importlib.util.spec_from_file_location("tokexp_ref", tokexp_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import_wall = time.time() - t0
    mod.CORPUS = os.path.abspath(a.corpus_dir)
    mod.HERE = cache
    if not a.tok.startswith("bpe"):
        raise SystemExit("reference de ce test : bpeN uniquement")

    # --- preparation du texte (tokexp.raw_train_text) ---
    w0, c0 = time.time(), time.process_time()
    text = mod.raw_train_text(a.chars)
    tok_text, tok_n = text, len(text)
    if a.tokchars and a.tokchars != len(text):
        tok_text, tok_n = mod.raw_train_text(a.tokchars), a.tokchars
    prep_wall, prep_cpu = time.time() - w0, time.process_time() - c0
    # --- BPE (tokexp.get_tokenizer) ---
    w1, c1 = time.time(), time.process_time()
    enc, V, tname = mod.get_tokenizer(a.tok, tok_text, tok_n, seed=a.seed)
    bpe_wall, bpe_cpu = time.time() - w1, time.process_time() - c1
    # --- encodage (tokexp.enc) ---
    w2, c2 = time.time(), time.process_time()
    ids = enc(text)
    vtext = mod.valid_text()
    vids = enc(vtext)
    enc_wall, enc_cpu = time.time() - w2, time.process_time() - c2

    # --- fichiers sur disque pour comparaison octet par octet ---
    import numpy as np
    np.save(os.path.join(out, "train_ids.npy"), ids)
    np.save(os.path.join(out, "valid_ids.npy"), vids)
    with open(os.path.join(out, "train.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(out, "toktext.txt"), "w", encoding="utf-8") as f:
        f.write(tok_text)
    with open(os.path.join(out, "valid.txt"), "w", encoding="utf-8") as f:
        f.write(vtext)
    # tokenizers 0.23.3 : save(path) ecrit un seul fichier JSON a `path`.
    tkbase = os.path.join(cache, "tok", f"bpe{V}_{tok_n}_{a.seed}")
    shutil.copyfile(tkbase, os.path.join(out, "bpe.json"))
    files = {}
    for fn in ("bpe.json", "train.txt", "toktext.txt",
               "valid.txt", "train_ids.npy", "valid_ids.npy"):
        p = os.path.join(out, fn)
        files[fn] = {"bytes": os.path.getsize(p), "sha256": sha_file(p)}
    res = {
        "mode": "normal (un processus, tokexp.py)",
        "tok": a.tok, "chars": a.chars, "tokchars": tok_n, "seed": a.seed,
        "vocab": V, "train_tokens": int(ids.shape[0]), "valid_tokens": int(vids.shape[0]),
        "train_dtype": str(ids.dtype), "valid_dtype": str(vids.dtype),
        "chars_per_tok": len(text) / int(ids.shape[0]),
        "chars_train": len(text), "chars_valid": len(vtext),
        "import_wall_s": import_wall,
        "prep_wall_s": prep_wall, "prep_cpu_s": prep_cpu,
        "bpe_wall_s": bpe_wall, "bpe_cpu_s": bpe_cpu,
        "encode_wall_s": enc_wall, "encode_cpu_s": enc_cpu,
        "wall_total_s": time.time() - T_START,
        "cpu_total_s": time.process_time() - CPU_START,
        "vmhwm_bytes": vmhwm(),
        "ru_maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "tokexp": tokexp_path,
        "tokenizer_file": tkbase,
        "files": files,
    }
    with open(os.path.join(out, "ref.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
