"""Brique 3 : selection par proximite (25 % de reference, 50 voisins), compteurs
(n, s) par case dans une table de cles hachee de 4 Mio.

Table : 2^19 cases x 8 octets = 4 194 304 octets (4 Mio), entier 64 bits :
  bits 63..48 : cle de case (16 bits, signes des 16 coordonnees du signal)
  bits 47..24 : compteur n (24 bits)
  bits 23..0  : somme s (24 bits, quantifiee)
Sondage lineaire en cas de collision de cle.

Chaque etape traite un bloc de signaux, reprend la table du checkpoint precedent
et ecrit la table mise a jour. Le pic RSS ne depend pas du nombre total de signaux.
"""
import os
import time

import numpy as np

from pulse_essaim import ckpt
from pulse_essaim.measure import rss_bytes

D = 16
N_REFS = 2048
K = 50
K25 = 13  # 25 % de 50 voisins
SLOTS = 1 << 19
TABLE_BYTES = SLOTS * 8  # 4 194 304


def make_refs(seed=3000):
    rng = np.random.default_rng(seed)
    # 8 grappes reelles dans R^16
    centers = rng.standard_normal((8, D)).astype(np.float32) * 2.0
    labels = rng.integers(0, 8, size=N_REFS)
    refs = centers[labels] + rng.standard_normal((N_REFS, D)).astype(np.float32)
    return refs.astype(np.float32)


def _ensure_refs(run_dir):
    p = os.path.join(run_dir, "shared", "refs.npy")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        ckpt.save_npy(p, make_refs())
    return p


def stage_block(ctx):
    a = ctx["args"]
    n_queries = a["n_queries"]
    seed = a["seed"]
    batch = a.get("batch", 1024)
    refs_path = os.path.join(ctx["run_dir"], "shared", "refs.npy")
    refs = ckpt.load_npy(refs_path)
    refs_sq = np.einsum("ij,ij->i", refs, refs).astype(np.float32)

    if "table" in ctx["inputs"] and os.path.exists(ctx["inputs"]["table"]):
        table = ckpt.load_npy(ctx["inputs"]["table"]).astype(np.uint64).copy()
        input_table_bytes = os.path.getsize(ctx["inputs"]["table"])
    else:
        table = np.zeros(SLOTS, dtype=np.uint64)
        input_table_bytes = 0
    assert table.nbytes == TABLE_BYTES, table.nbytes

    # acces scalaire rapide sans objet numpy par element
    tv = memoryview(table.view(np.uint8)).cast("Q")
    rng = np.random.default_rng(seed)
    t0 = time.time()
    probes = 0
    updates = 0
    done = 0
    sum_d50 = 0.0
    sum_d13 = 0.0
    hits_table = 0
    mask23 = (1 << 24) - 1
    while done < n_queries:
        b = min(batch, n_queries - done)
        q = rng.standard_normal((b, D), dtype=np.float32)
        # distances carrees (b, N_REFS)
        d2 = (q * q).sum(axis=1, keepdims=True) - 2.0 * (q @ refs.T) + refs_sq[None, :]
        idx = np.argpartition(d2, K, axis=1)[:, :K]
        dsel = np.take_along_axis(d2, idx, axis=1)
        dsel.sort(axis=1)
        dsel = np.maximum(dsel, 0.0)
        sum_d50 += float(dsel[:, K - 1].mean()) * b
        sum_d13 += float(dsel[:, K25 - 1].mean()) * b
        # score par signal : moyenne des distances des 50 voisins quantifiee
        s_add = np.clip((dsel.mean(axis=1) * 1e4), 0, mask23).astype(np.uint64)
        # cle de case : signes des 16 coordonnees
        key = ((q > 0).astype(np.uint64) * (np.uint64(1) << np.arange(D, dtype=np.uint64))).sum(axis=1)
        # mise a jour de la table hachee
        for j in range(b):
            k = int(key[j])
            slot = int(((k * 2654435761) >> 13) & (SLOTS - 1))
            sa = int(s_add[j])
            while True:
                probes += 1
                v = tv[slot]
                if v == 0:
                    tv[slot] = (k << 48) | (1 << 24) | (sa & mask23)
                    updates += 1
                    break
                vk = v >> 48
                if vk == k:
                    n = (v >> 24) & mask23
                    s = v & mask23
                    n2 = min(n + 1, mask23)
                    s2 = min(s + sa, mask23)
                    tv[slot] = (k << 48) | (n2 << 24) | s2
                    updates += 1
                    break
                slot = (slot + 1) & (SLOTS - 1)
        done += b
    compute = time.time() - t0
    occupied = int(np.count_nonzero(table))
    out = os.path.join(ctx["out_dir"], "table.npy")
    out_bytes = ckpt.save_npy(out, table)
    alloc = int(table.nbytes + batch * N_REFS * 4 + batch * K * 4 + batch * D * 4)
    metrics = {
        "n_queries": n_queries, "table_bytes": int(table.nbytes), "table_slots": SLOTS,
        "occupied_slots": occupied, "updates": updates, "probes": probes,
        "probes_per_query": probes / max(1, n_queries),
        "compute_s": compute, "us_per_signal": compute * 1e6 / max(1, n_queries),
        "mean_d50": sum_d50 / max(1, n_queries), "mean_d13": sum_d13 / max(1, n_queries),
        "rss_after": rss_bytes(),
    }
    return {"metrics": metrics, "alloc_bytes": alloc, "outputs": ["table.npy"],
            "note": "table de 4 Mio reprise et reecrite a chaque bloc"}


def finalize(ctx):
    """Relit la table finale et verifie les compteurs (etape de controle)."""
    a = ctx["args"]
    table = ckpt.load_npy(ctx["inputs"]["table"]).astype(np.uint64)
    occupied = int(np.count_nonzero(table))
    n_tot = 0
    s_tot = 0
    max_n = 0
    for i in range(SLOTS):
        v = int(table[i])
        if v:
            n = (v >> 24) & ((1 << 24) - 1)
            s = v & ((1 << 24) - 1)
            n_tot += n
            s_tot += s
            if n > max_n:
                max_n = n
    metrics = {"table_bytes": int(table.nbytes), "occupied_slots": occupied,
               "sum_n": n_tot, "sum_s": s_tot, "max_n": max_n,
               "mean_n_per_occupied": n_tot / max(1, occupied)}
    return {"metrics": metrics, "alloc_bytes": int(table.nbytes), "outputs": [],
            "note": "controle final des compteurs (n, s)"}


def make_plan(run_dir, total_queries, block_queries=250_000, seed=3100):
    refs_path = os.path.join(run_dir, "shared", "refs.npy")
    if not os.path.exists(refs_path):
        os.makedirs(os.path.dirname(refs_path), exist_ok=True)
        ckpt.save_npy(refs_path, make_refs())
    stages = []
    n_blocks = (total_queries + block_queries - 1) // block_queries
    for b in range(n_blocks):
        start = b * block_queries
        n = min(block_queries, total_queries - start)
        inputs = {"table": f"ckpt/sel_{b-1:02d}/table.npy"} if b > 0 else {}
        stages.append({
            "id": f"sel_{b:02d}", "label": f"selection signaux {start}..{start+n}",
            "module": "pulse_essaim.bricks.b3_selection", "func": "stage_block",
            "args": {"n_queries": n, "seed": seed + b, "batch": 1024},
            "inputs": inputs, "outputs": ["table.npy"], "free_inputs": True,
        })
    last = f"ckpt/sel_{n_blocks-1:02d}/table.npy"
    stages.append({
        "id": "sel_final", "label": "controle des compteurs (n, s)",
        "module": "pulse_essaim.bricks.b3_selection", "func": "finalize",
        "args": {}, "inputs": {"table": last}, "outputs": [], "free_inputs": True,
    })
    return {"name": f"b3_selection_Q{total_queries}", "run_dir": run_dir,
            "guard_bytes": 5_800_000_000, "stages": stages,
            "meta": {"total_queries": total_queries, "block_queries": block_queries,
                     "table_bytes": TABLE_BYTES, "refs": N_REFS, "k": K}}
