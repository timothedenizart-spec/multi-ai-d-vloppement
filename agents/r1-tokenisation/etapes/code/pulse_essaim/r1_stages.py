"""Etapes R1 : preparation des donnees Gutenberg, BPE et encodage, sur disque.

Le decoupage reprend tokexp.py a l'identique :
  - livres TRAIN_IDS dans l'ordre, joints par "\\n", tronques a n_chars ;
    validation = 100 000 caracteres des Miserables I (17489), jamais vus ;
  - BPE ByteLevel (tokenizers), vocab_size V, min_frequency=2, appris sur le
    texte toktext (tokchars caracteres ou tout le train) ;
  - encodage par tranches de 2 000 000 de caracteres (SLICE), ids int64.

Corrections appliquees :
  - ordre exact des additions : livres puis paquets concatenes dans l'ordre
    strict des indices (0..N-1), verifie par des assertions et le SHA-256 ;
  - gros paquets : un paquet d'encodage = une tranche de 2 M de caracteres
    (la taille de tokexp, pas plus), corpus ecrit en flux livre par livre,
    concatenation finale par memmap (jamais tout le tableau en RAM) ;
  - garde-fou disque : controle avant chaque ecriture (libre - besoin >= marge
    de 2 Go ; taille du run plafonnee a 4 Go) et chiffres reportes dans la trace ;
  - marge avant l'OOM : le moteur garde son thread de garde et son seuil
    5,80 Go (marge 0,41 Go sous le plafond 6,21 Go, OOM observe a 6,04 Go).
"""
import hashlib
import os
import shutil
import time

import numpy as np

from pulse_essaim import ckpt
from pulse_essaim.measure import rss_bytes

TRAIN_IDS = [5154, 5250, 5711, 6470, 6497, 796, 798, 797, 14155, 14157, 12065, 11049,
             24217, 799, 800, 4791, 4717, 10746, 11131, 11450, 10775, 10687, 11770,
             5423, 6994, 6838, 4785, 11035, 4650, 12338, 12367, 1910, 7770, 12666,
             3456, 4548, 6558, 14288, 10053, 12726, 5105, 41211, 7263, 11199, 12949,
             10385, 10678, 10953, 10289, 10346, 10384, 10682, 10685, 10689, 10697,
             10061, 11132, 8186, 8453, 8454, 2419, 5104, 6319, 11766]
VALID_ID = 17489
N_VALID = 100_000
SLICE = 2_000_000
DEFAULT_MIN_FREE = 2_000_000_000
DEFAULT_MAX_RUN = 4_000_000_000


# --------------------------------------------------------------------------- #
# Garde-fou disque
# --------------------------------------------------------------------------- #
def _existing_ancestor(path):
    p = os.path.abspath(path)
    while not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return p


def disk_check(run_dir, need_bytes, min_free=None, max_run=None, args=None):
    """Refuse une ecriture si la marge libre ou le plafond du run est depasse."""
    a = args or {}
    if min_free is None:
        min_free = int(a.get("min_free_bytes") or
                       os.environ.get("R1_DISK_MIN_FREE_BYTES", DEFAULT_MIN_FREE))
    if max_run is None:
        max_run = int(a.get("max_run_bytes") or
                      os.environ.get("R1_RUN_MAX_BYTES", DEFAULT_MAX_RUN))
    free = shutil.disk_usage(_existing_ancestor(run_dir)).free
    used = ckpt.dir_bytes(run_dir)
    if free - need_bytes < min_free:
        raise RuntimeError(
            f"garde disque: libre={free} octets, besoin={need_bytes}, "
            f"marge={min_free} -> refus (reste {free - need_bytes})")
    if used + need_bytes > max_run:
        raise RuntimeError(
            f"garde disque: run={used} octets + besoin={need_bytes} "
            f"> plafond={max_run} -> refus")
    return {
        "free_bytes_before": free,
        "run_bytes_before": used,
        "need_bytes": need_bytes,
        "min_free_bytes": min_free,
        "max_run_bytes": max_run,
    }


def _disk_report(run_dir, need_bytes, args):
    info = disk_check(run_dir, need_bytes, args=args)
    free_after = shutil.disk_usage(_existing_ancestor(run_dir)).free
    info["free_bytes_after"] = free_after
    info["run_bytes_after"] = ckpt.dir_bytes(run_dir)
    return info


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _replace_tmp(tmp, path):
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    ckpt.fsync_dir(os.path.dirname(path))


# --------------------------------------------------------------------------- #
# Preparation des donnees
# --------------------------------------------------------------------------- #
def _write_raw_prefix(corpus_dir, n_chars, path):
    """Ecrit exactement raw_train_text(n_chars) de tokexp, livre par livre."""
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    written = 0
    total = 0
    used = []
    first = True
    with open(tmp, "w", encoding="utf-8") as f:
        for i in TRAIN_IDS:
            with open(os.path.join(corpus_dir, f"{i}.txt"), encoding="utf-8") as bf:
                t = bf.read()
            used.append(i)
            total += len(t)
            if written < n_chars:
                piece = t if first else "\n" + t
                take = piece[:max(0, n_chars - written)]
                f.write(take)
                written += len(take)
                first = False
            if total >= n_chars:
                break
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    ckpt.fsync_dir(os.path.dirname(path))
    return used, written, os.path.getsize(path)


def prep_train(ctx):
    a = ctx["args"]
    corpus_dir = a["corpus_dir"]
    chars = int(a["chars"])
    tokchars = int(a.get("tokchars") or chars)
    if tokchars <= 0:
        tokchars = chars
    t0 = time.time()
    d = ctx["out_dir"]
    train_path = os.path.join(d, "train.txt")
    tok_path = os.path.join(d, "toktext.txt")
    info = _disk_report(ctx["run_dir"], 4 * (chars + tokchars) + 4096, a)
    used, written, nb = _write_raw_prefix(corpus_dir, chars, train_path)
    if tokchars == chars:
        shutil.copyfile(train_path, tok_path + ".tmp")
        _replace_tmp(tok_path + ".tmp", tok_path)
        used_tok, written_tok = used, written
    else:
        used_tok, written_tok, _ = _write_raw_prefix(corpus_dir, tokchars, tok_path)
    compute = time.time() - t0
    return {
        "metrics": {
            "chars_requested": chars, "chars_written": written,
            "tokchars_requested": tokchars, "tokchars_written": written_tok,
            "train_bytes": nb, "toktext_bytes": os.path.getsize(tok_path),
            "books_used": len(used), "last_book": used[-1],
            "sha256_train": ckpt.sha256_file(train_path),
            "sha256_toktext": ckpt.sha256_file(tok_path),
            "compute_s": compute, "rss_after": rss_bytes(),
            **info,
        },
        "alloc_bytes": 2 * max(chars, tokchars),
        "outputs": ["train.txt", "toktext.txt"],
        "note": "livres Gutenberg joints dans l'ordre TRAIN_IDS, prefixes en flux",
    }


def prep_valid(ctx):
    a = ctx["args"]
    corpus_dir = a["corpus_dir"]
    t0 = time.time()
    info = _disk_report(ctx["run_dir"], 2 * N_VALID + 4096, a)
    with open(os.path.join(corpus_dir, f"{VALID_ID}.txt"), encoding="utf-8") as f:
        full = f.read()
    vtext = full[:N_VALID]
    out = os.path.join(ctx["out_dir"], "valid.txt")
    ckpt.save_bytes(out, vtext.encode("utf-8"))
    compute = time.time() - t0
    return {
        "metrics": {
            "valid_chars": len(vtext), "bytes": os.path.getsize(out),
            "sha256_valid": ckpt.sha256_file(out),
            "compute_s": compute, "rss_after": rss_bytes(), **info,
        },
        "alloc_bytes": len(vtext.encode("utf-8")),
        "outputs": ["valid.txt"],
        "note": "validation 100 000 caracteres des Miserables I (livre 17489)",
    }


# --------------------------------------------------------------------------- #
# BPE
# --------------------------------------------------------------------------- #
def train_bpe(ctx):
    from tokenizers import ByteLevelBPETokenizer

    a = ctx["args"]
    V = int(a["vocab_size"])
    t0 = time.time()
    tok_path = ctx["inputs"]["toktext"]
    with open(tok_path, encoding="utf-8") as f:
        text = f.read()
    info = _disk_report(ctx["run_dir"], 8_000_000, a)
    tk = ByteLevelBPETokenizer()
    # Memes arguments que tokexp.get_tokenizer (aucun changement de reglage).
    tk.train_from_iterator([text], vocab_size=V, min_frequency=2, show_progress=False)
    tmpdir = os.path.join(ctx["out_dir"], "_bpe_tmp")
    os.makedirs(tmpdir, exist_ok=True)
    base = os.path.join(tmpdir, "bpe")
    # tokenizers 0.23.3 : save(path) ecrit UN fichier JSON (pas -vocab/-merges).
    tk.save(base)
    with open(base, "rb") as f:
        blob = f.read()
    out_tk = os.path.join(ctx["out_dir"], "bpe.json")
    ckpt.save_bytes(out_tk, blob)
    shutil.rmtree(tmpdir, ignore_errors=True)
    Vv = tk.get_vocab_size()
    meta = {
        "vocab_requested": V, "vocab": Vv,
        "base_vocab": len(set(text)),
        "merges": Vv - len(set(text)),
        "min_frequency": 2, "chars_trained": len(text),
        "sha256_tokenizer": _sha256_bytes(blob), "tokenizer_bytes": len(blob),
    }
    ckpt.save_json(os.path.join(ctx["out_dir"], "bpe_meta.json"), meta)
    compute = time.time() - t0
    return {
        "metrics": {**meta, "compute_s": compute, "rss_after": rss_bytes(), **info},
        "alloc_bytes": len(text) * 2,
        "outputs": ["bpe.json", "bpe_meta.json"],
        "note": "BPE ByteLevel appris sur toktext, tokenizer JSON sur disque",
    }


# --------------------------------------------------------------------------- #
# Encodage par paquets
# --------------------------------------------------------------------------- #
def encode_packet(ctx):
    from tokenizers import Tokenizer

    a = ctx["args"]
    index = int(a["index"])
    start = int(a["start"])
    end = int(a["end"])
    t0 = time.time()
    info = _disk_report(ctx["run_dir"], 4 * (end - start) + 4096, a)
    with open(ctx["inputs"]["text"], encoding="utf-8") as f:
        full = f.read()
    piece = full[start:end]
    tk = Tokenizer.from_file(ctx["inputs"]["tokenizer"])
    ids = tk.encode(piece, add_special_tokens=False).ids
    arr = np.asarray(ids, dtype=np.int64)
    out = os.path.join(ctx["out_dir"], "ids.npy")
    ckpt.save_npy(out, arr)
    compute = time.time() - t0
    return {
        "metrics": {
            "index": index, "start": start, "end": end,
            "chars": len(piece), "tokens": int(arr.size),
            "dtype": str(arr.dtype), "bytes": int(arr.nbytes),
            "sha256_array": _sha256_bytes(arr.tobytes()),
            "sha256_file": ckpt.sha256_file(out),
            "first_tokens": [int(x) for x in arr[:8]],
            "last_tokens": [int(x) for x in arr[-8:]],
            "compute_s": compute, "rss_after": rss_bytes(), **info,
        },
        "alloc_bytes": int(arr.nbytes + len(ids) * 8),
        "outputs": ["ids.npy"],
        "note": f"encodage BPE du paquet {index} ({start}..{end}), ids int64",
    }


def concat_train(ctx):
    a = ctx["args"]
    t0 = time.time()
    keys = sorted(k for k in ctx["inputs"] if k.startswith("packet_"))
    paths = [ctx["inputs"][k] for k in keys]
    # Ordre exact des additions : indices 0..N-1 dans l'ordre croissant.
    indices = [int(k.split("_")[-1]) for k in keys]
    if indices != list(range(len(indices))):
        raise RuntimeError(f"ordre des paquets invalide: {indices}")
    shapes = [np.load(p, mmap_mode="r").shape for p in paths]
    lengths = [int(s[0]) for s in shapes]
    total = 0
    for n in lengths:          # additions entieres dans l'ordre des paquets
        total += n
    info = _disk_report(ctx["run_dir"], 8 * total + 4096, a)
    out = os.path.join(ctx["out_dir"], "train_ids.npy")
    tmp = out + ".tmp"
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.int64, shape=(total,))
    h = hashlib.sha256()
    offset = 0
    for p, n in zip(paths, lengths):
        arr = np.load(p, mmap_mode="r")
        mm[offset:offset + n] = arr
        h.update(np.asarray(arr).tobytes())
        offset += n
    mm.flush()
    del mm
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, out)
    ckpt.fsync_dir(os.path.dirname(out))
    compute = time.time() - t0
    return {
        "metrics": {
            "packets": len(paths), "packet_indices": indices,
            "packet_token_counts": lengths, "tokens": total,
            "dtype": "int64", "bytes": int(total * 8),
            "sha256_data": h.hexdigest(),
            "sha256_file": ckpt.sha256_file(out),
            "compute_s": compute, "rss_after": rss_bytes(), **info,
        },
        "alloc_bytes": 4_000_000,
        "outputs": ["train_ids.npy"],
        "note": "concatenation des paquets dans l'ordre, memmap disque",
    }


def encode_valid(ctx):
    from tokenizers import Tokenizer

    a = ctx["args"]
    t0 = time.time()
    info = _disk_report(ctx["run_dir"], 32 * N_VALID + 4096, a)
    with open(ctx["inputs"]["text"], encoding="utf-8") as f:
        vtext = f.read()
    tk = Tokenizer.from_file(ctx["inputs"]["tokenizer"])
    # Meme decoupage que tokexp : tranches de SLICE, concatenees dans l'ordre.
    parts = []
    for i in range(0, max(1, len(vtext)), SLICE):
        parts.append(np.asarray(tk.encode(vtext[i:i + SLICE],
                                          add_special_tokens=False).ids,
                                dtype=np.int64))
    arr = np.concatenate(parts)
    out = os.path.join(ctx["out_dir"], "valid_ids.npy")
    ckpt.save_npy(out, arr)
    compute = time.time() - t0
    return {
        "metrics": {
            "chars": len(vtext), "tokens": int(arr.size),
            "dtype": str(arr.dtype), "bytes": int(arr.nbytes),
            "sha256_array": _sha256_bytes(arr.tobytes()),
            "sha256_file": ckpt.sha256_file(out),
            "first_tokens": [int(x) for x in arr[:8]],
            "last_tokens": [int(x) for x in arr[-8:]],
            "compute_s": compute, "rss_after": rss_bytes(), **info,
        },
        "alloc_bytes": int(arr.nbytes + sum(len(p) for p in parts) * 8),
        "outputs": ["valid_ids.npy"],
        "note": "encodage BPE de la validation (100 k), ids int64",
    }


def manifest(ctx):
    a = ctx["args"]
    entries = {}
    for name, path in ctx["inputs"].items():
        entries[name] = {
            "file": os.path.relpath(path, ctx["run_dir"]),
            "bytes": os.path.getsize(path),
            "sha256": ckpt.sha256_file(path),
        }
    tr = np.load(ctx["inputs"]["train_ids"], mmap_mode="r")
    va = np.load(ctx["inputs"]["valid_ids"], mmap_mode="r")
    obj = {
        "vocab_requested": a.get("vocab_size"),
        "chars": a.get("chars"), "tokchars": a.get("tokchars"),
        "train_tokens": int(tr.shape[0]), "train_dtype": str(tr.dtype),
        "valid_tokens": int(va.shape[0]), "valid_dtype": str(va.dtype),
        "chars_per_tok": a.get("chars", 0) / max(1, int(tr.shape[0])),
        "files": entries,
    }
    ckpt.save_json(os.path.join(ctx["out_dir"], "manifest.json"), obj)
    return {
        "metrics": {"train_tokens": obj["train_tokens"],
                    "valid_tokens": obj["valid_tokens"],
                    "chars_per_tok": obj["chars_per_tok"],
                    "files_hashed": len(entries)},
        "alloc_bytes": 0,
        "outputs": ["manifest.json"],
        "note": "manifeste SHA-256 de tous les fichiers R1 sur disque",
    }


# --------------------------------------------------------------------------- #
# Etapes de test des gardes (petits plans, pas la production)
# --------------------------------------------------------------------------- #
def alloc_stage(ctx):
    """Alloue progressivement pour prouver que la garde memoire tue avant l'OOM."""
    a = ctx["args"]
    n = int(a["bytes"])
    step = int(a.get("step_bytes", 4_000_000))
    arr = np.zeros(n, dtype=np.uint8)
    touched = 0
    while touched < n:
        hi = min(n, touched + step)
        arr[touched:hi] = 1
        touched = hi
        time.sleep(0.02)
    return {"metrics": {"allocated": touched}, "alloc_bytes": n, "outputs": [],
            "note": "allocation progressive de test"}


def disk_probe(ctx):
    """Ecriture minuscule : echoue si la garde disque refuse (test)."""
    a = ctx["args"]
    info = disk_check(ctx["run_dir"], int(a.get("need_bytes", 1_000_000)), args=a)
    arr = np.ones(int(a.get("bytes", 1024)), dtype=np.uint8)
    out = os.path.join(ctx["out_dir"], "probe.npy")
    ckpt.save_npy(out, arr)
    return {"metrics": {"bytes": int(arr.size), **info}, "alloc_bytes": arr.nbytes,
            "outputs": ["probe.npy"], "note": "sonde de garde disque"}
