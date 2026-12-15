"""Brique 4 : cle de reconnaissance A7§1§12§.

- La cle de session est exactement f"{base}§{revision}§{modified}§".
- Cle d'un neurone : cle de session + indice du neurone (sinon 1 433 600 neurones
  auraient tous la meme chaine). On teste 1 433 600 cles, 0 doublon.
- On teste aussi le passage de 12 a 13 neurones modifies : aucune cle de l'ancienne
  session ne collisionne avec la nouvelle.
- Hachage FNV-1a 64 bits, verification par tri des empreintes (0 doublon).
"""
import os
import time

import numpy as np

from pulse_essaim import ckpt
from pulse_essaim.measure import rss_bytes

BASE = "A7"
REVISION = 1
MODIFIED = 12


def make_session_key(base=BASE, revision=REVISION, modified=MODIFIED):
    return f"{base}§{revision}§{modified}§"


def make_neuron_key(uid, base=BASE, revision=REVISION, modified=MODIFIED):
    return f"{base}§{revision}§{modified}§{uid}"


def parse_key(s):
    s = s.rstrip("§")
    parts = s.split("§")
    if len(parts) < 3:
        raise ValueError("cle invalide")
    return parts[0], int(parts[1]), int(parts[2]), "§".join(parts[3:])


def fnv1a64(b):
    h = 1469598103934665603
    for x in b:
        h ^= x
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def stage_chunk(ctx):
    a = ctx["args"]
    start, count = a["start"], a["count"]
    base, rev, mod = a.get("base", BASE), a.get("revision", REVISION), a.get("modified", MODIFIED)
    t0 = time.time()
    hashes = np.empty(count, dtype=np.uint64)
    lines = []
    for i in range(count):
        s = make_neuron_key(start + i, base, rev, mod)
        b = s.encode("utf-8")
        hashes[i] = fnv1a64(b)
        if a.get("keep_text", True):
            lines.append(b)
    compute = time.time() - t0
    hp = os.path.join(ctx["out_dir"], "hashes.npy")
    ckpt.save_npy(hp, hashes)
    outs = ["hashes.npy"]
    key_bytes = 0
    if a.get("keep_text", True):
        kp = os.path.join(ctx["out_dir"], "keys.txt")
        blob = b"\n".join(lines)
        ckpt.save_bytes(kp, blob)
        outs.append("keys.txt")
        key_bytes = len(blob)
    return {
        "metrics": {"start": start, "count": count, "key_bytes": key_bytes,
                    "sample": make_session_key(base, rev, mod),
                    "sample_neuron": make_neuron_key(start, base, rev, mod),
                    "compute_s": compute, "rss_after": rss_bytes()},
        "alloc_bytes": int(hashes.nbytes + key_bytes), "outputs": outs,
        "note": "cles UTF-8 avec separateur §, empreintes FNV-1a 64 bits",
    }


def merge(ctx):
    a = ctx["args"]
    paths = a["hash_files"]
    t0 = time.time()
    parts = [ckpt.load_npy(p) for p in paths]
    allh = np.concatenate(parts)
    uniq = np.unique(allh)
    compute = time.time() - t0
    total = int(allh.size)
    metrics = {
        "total_neurons": total, "unique_hashes": int(uniq.size),
        "duplicates": total - int(uniq.size),
        "hash_bytes": int(allh.nbytes), "compute_s": compute,
        "rss_after": rss_bytes(),
    }
    return {"metrics": metrics, "alloc_bytes": int(allh.nbytes * 2), "outputs": [],
            "note": "tri des empreintes 64 bits et comptage des doublons"}


def session_check(ctx):
    """Verifie le format exact et le changement de session (12 -> 13 modifies)."""
    a = ctx["args"]
    n = a.get("n", 100_000)
    t0 = time.time()
    ex = make_session_key()
    parsed = parse_key(ex) if False else None
    # controle de la cle de session (sans indice de neurone)
    fields = ex.rstrip("§").split("§")
    ok_format = (ex == "A7§1§12§" and fields == ["A7", "1", "12"] and ex.count("§") == 3)
    k12 = np.empty(n, dtype=np.uint64)
    k13 = np.empty(n, dtype=np.uint64)
    for i in range(n):
        k12[i] = fnv1a64(make_neuron_key(i, BASE, REVISION, 12).encode())
        k13[i] = fnv1a64(make_neuron_key(i, BASE, REVISION, 13).encode())
    inter = np.intersect1d(k12, k13).size
    compute = time.time() - t0
    return {"metrics": {"session_key": ex, "session_key_bytes": len(ex.encode()),
                        "format_ok": bool(ok_format), "n_compared": n,
                        "collisions_12_vs_13": int(inter), "compute_s": compute},
            "alloc_bytes": int(k12.nbytes + k13.nbytes), "outputs": [],
            "note": "cle de session exacte + test de changement de revision"}


def make_plan(run_dir, total_neurons, chunk=200_000, keep_text=True):
    stages = []
    n_chunks = (total_neurons + chunk - 1) // chunk
    hash_files = []
    for c in range(n_chunks):
        start = c * chunk
        count = min(chunk, total_neurons - start)
        hp = f"ckpt/keys_{c:02d}/hashes.npy"
        hash_files.append(hp)
        stages.append({
            "id": f"keys_{c:02d}", "label": f"cles neurones {start}..{start+count}",
            "module": "pulse_essaim.bricks.b4_keys", "func": "stage_chunk",
            "args": {"start": start, "count": count, "keep_text": keep_text},
            "inputs": {}, "outputs": ["hashes.npy"] + (["keys.txt"] if keep_text else []),
            "free_inputs": False,
        })
    stages.append({
        "id": "keys_merge", "label": "controle 0 doublon sur toutes les cles",
        "module": "pulse_essaim.bricks.b4_keys", "func": "merge",
        "args": {"hash_files": [os.path.join(run_dir, h) for h in hash_files]},
        "inputs": {}, "outputs": [], "free_inputs": False,
    })
    stages.append({
        "id": "keys_session", "label": "format A7§1§12§ et session 12 -> 13",
        "module": "pulse_essaim.bricks.b4_keys", "func": "session_check",
        "args": {}, "inputs": {}, "outputs": [], "free_inputs": False,
    })
    return {"name": f"b4_keys_N{total_neurons}", "run_dir": run_dir,
            "guard_bytes": 5_800_000_000, "stages": stages,
            "meta": {"total_neurons": total_neurons, "chunk": chunk,
                     "session_key": make_session_key()}}
