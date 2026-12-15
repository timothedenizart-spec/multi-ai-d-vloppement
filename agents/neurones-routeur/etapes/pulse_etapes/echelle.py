"""Passage a l'echelle du nombre de neurones tagues, par paquets.

La brique a l'echelle utilise les formules reelles de PulseNet :
- hidden = relu(x @ W_in.T) (biais initial nul), moyenne sur 512 exemples ;
- etiquettes dures T1-<id> pour chaque neurone servi, coeur K=8 ;
- logits de sortie = hidden_test @ W_out.T sur les 256 exemples de test.
Les poids sont tires de facon deterministe par neurone (splitmix64), donc
independants du decoupage en paquets. Le pic memoire est borne par le paquet
choisi par le gouverneur, pas par le nombre total de neurones.
"""
import hashlib
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from pulse_etapes.common import (
    cpu_only, load_json, new_packet_engine, packet_summary, save_json,
    sha256_bytes,
)

MASK64 = (1 << 64) - 1
C1 = np.uint64(0x9E3779B97F4A7C15)
C2 = np.uint64(0xBF58476D1CE4E5B9)
C3 = np.uint64(0x94D049BB133111EB)
N_CAL = 512
N_EVAL = 256
N_OUT = 36
LOGIT_BYTES = N_EVAL * N_OUT * 4
EST_BPU = 2300  # octets reellement alloues par neurone dans un paquet


def _sm64(x):
    x = (x + C1) & MASK64
    z = x
    z = ((z ^ (z >> np.uint64(30))) * C2) & MASK64
    z = ((z ^ (z >> np.uint64(27))) * C3) & MASK64
    return z ^ (z >> np.uint64(31))


def gen_weights(ids, cols, seed, scale, chunk=65536):
    """Poids float32 deterministes par (id, colonne), en morceaux bornes."""
    n = len(ids)
    out = np.empty((n, cols), dtype=np.float32)
    base = np.arange(cols, dtype=np.uint64)[None, :]
    mul = np.uint64(0xD6E8FEB86659FD93) ^ (np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15))
    off = np.uint64(seed + 1) * np.uint64(0xD1B54A32D192ED03)
    for s in range(0, n, chunk):
        ids_c = ids[s:s + chunk][:, None].astype(np.uint64)
        x = (ids_c * C1) ^ (base * mul) ^ off
        u = ((_sm64(x) >> np.uint64(40)).astype(np.float32) / np.float32(16777216.0)) * 2.0 - 1.0
        out[s:s + chunk] = u * np.float32(scale)
    return out


def _topk_merge(core, means, offset, k=8):
    """Garde les k meilleurs (score decroissant, id croissant) sans tout trier."""
    if len(means) <= k:
        cand = [(float(means[j]), int(offset + j)) for j in range(len(means))]
    else:
        # tri stable : a egalite, l'indice le plus petit gagne
        idx = np.argsort(-means, kind="stable")[:k]
        cand = [(float(means[int(j)]), int(offset + int(j))) for j in idx]
    allc = sorted(core + cand, key=lambda t: (-t[0], t[1]))[:k]
    return allc


def _labels_sha(n, start_id=0):
    h = hashlib.sha256()
    block = 100000
    for s in range(0, n, block):
        e = min(n, s + block)
        text = "".join(f"T1-{start_id + i:06d}\n" for i in range(s, e))
        h.update(text.encode("ascii"))
    return h.hexdigest()


def stage_echelle_paquets(ctx):
    """Une etape = un banc de H neurones tagues, calcule et evalue par paquets."""
    t0 = time.time()
    cpu_only()
    a = ctx["args"]
    H = int(a["neurons"])
    seed = int(a.get("seed", 0))
    out_dir = ctx["out_dir"]

    g = torch.Generator().manual_seed(1000 + seed)
    X_cal = torch.randn(N_CAL, 16, generator=g)
    X_ev = torch.randn(N_EVAL, 16, generator=g)
    workdir = os.path.join(out_dir, "paquets_echelle")
    eng = new_packet_engine(workdir)
    work_t0 = time.time()

    try:
        def compute(ids):
            start, stop = int(ids.start), int(ids.stop)
            n = stop - start
            ids_np = np.arange(start, stop, dtype=np.uint64)
            w_in = gen_weights(ids_np, 16, seed=seed + 11, scale=1.0 / 4.0)
            w_out = gen_weights(ids_np, N_OUT, seed=seed + 29, scale=0.05)
            W_in = torch.from_numpy(w_in)
            W_out = torch.from_numpy(w_out)
            with torch.no_grad():
                h = X_cal @ W_in.T
                h.relu_()
                mean_act = h.mean(0).contiguous()
                del h
                he = X_ev @ W_in.T
                he.relu_()
                partial = he @ W_out
                del he
            mb = mean_act.numpy().astype("<f4", copy=False).tobytes()
            lb = partial.numpy().astype("<f4", copy=False).tobytes()
            del W_in, W_out, mean_act, partial, w_in, w_out
            return mb + lb

        res = eng.run("echelle_neurones", range(H), compute, bytes_per_unit=EST_BPU,
                      destination=os.path.join(out_dir, "brut.bin"),
                      disk_bytes_per_unit=5, keep_parts=True)
        engine_s = time.time() - work_t0
        summary = packet_summary(res)
        # Relecture ordonnee des parties, une par paquet.
        rows = eng.conn.execute(
            "SELECT path, offset, n_units, nbytes FROM parts ORDER BY id").fetchall()
        core = []
        labels_h = hashlib.sha256()
        means_h = hashlib.sha256()
        acc = np.zeros(N_EVAL * N_OUT, dtype=np.float32)
        flat = acc.reshape(-1)
        offset = 0
        parts_info = []
        for path, off, nunits, nbytes in rows:
            with open(path, "rb") as f:
                f.seek(int(off))
                blob = f.read(int(nbytes))
            mb_n = 4 * int(nunits)
            if len(blob) != mb_n + LOGIT_BYTES:
                raise RuntimeError(f"format de partie inattendu: {len(blob)}")
            mean_bytes = blob[:mb_n]
            means = np.frombuffer(mean_bytes, dtype="<f4")
            labels_h.update("".join(f"T1-{offset + i:06d}\n"
                                    for i in range(int(nunits))).encode("ascii"))
            means_h.update(mean_bytes)
            core = _topk_merge(core, means, offset, 8)
            partial = np.frombuffer(blob[mb_n:], dtype="<f4")
            # Ordre exact des additions : chaque valeur de la partie, dans l'ordre.
            for k in range(flat.size):
                flat[k] = np.float32(flat[k] + partial[k])
            parts_info.append({"units": int(nunits), "bytes": len(blob)})
            offset += int(nunits)
        if offset != H:
            raise RuntimeError(f"neurones relus {offset} != {H}")
        logits = acc.reshape(N_EVAL, N_OUT)
        pred = logits.argmax(1).astype(np.int32)
        np.save(os.path.join(out_dir, "predictions.npy"), pred)
        core_ids = [int(i) for _, i in core]
        total_s = time.time() - t0
        out = {
            "neurons": H,
            "n_tags": H,
            "core_k": 8,
            "core_ids": core_ids,
            "labels_sample": [f"T1-{i:06d}" for i in core_ids[:3]],
            "labels_sha": labels_h.hexdigest(),
            "means_sha": means_h.hexdigest(),
            "logits_sha": sha256_bytes(acc.tobytes()),
            "predictions_sha": sha256_bytes(pred.tobytes()),
            "prediction_counts": {int(k): int(v) for k, v in
                                  zip(*np.unique(pred, return_counts=True))},
            "parts_info": parts_info,
            "packets": summary["packets"],
            "max_packet_units": summary["max_packet_units"],
            "packet_units": summary["packet_units"],
            "engine_compute_s": summary["compute_s"],
            "engine_total_s": summary["total_s"],
            "engine_s": engine_s,
            "stage_s": total_s,
            "vmhwm": summary["vmhwm"],
            "rss_peak_sampled": summary["rss_peak_sampled"],
            "disk_output_bytes": summary["disk_output_bytes"],
            "oom_retries": summary["oom_retries"],
            "est_bpu": EST_BPU,
            "guard_bytes": 5_800_000_000,
            "cap_bytes": 6_210_000_000,
            "safety_fraction": 0.80,
            "status": "ok",
        }
        save_json(os.path.join(out_dir, "summary.json"), out)
        return {
            "metrics": {k: out[k] for k in (
                "neurons", "packets", "max_packet_units", "packet_units",
                "engine_compute_s", "stage_s", "vmhwm", "rss_peak_sampled",
                "disk_output_bytes", "labels_sha", "predictions_sha", "core_ids")},
            "outputs": ["summary.json", "predictions.npy"],
            "note": "tous les neurones tagues: moyenne d'activation + logits eval, par paquets",
        }
    finally:
        eng.close()


def stage_echelle_direct(ctx):
    """Meme banc en memoire directe (sans paquets), pour la comparaison avant."""
    t0 = time.time()
    cpu_only()
    a = ctx["args"]
    H = int(a["neurons"])
    seed = int(a.get("seed", 0))
    out_dir = ctx["out_dir"]
    g = torch.Generator().manual_seed(1000 + seed)
    X_cal = torch.randn(N_CAL, 16, generator=g)
    X_ev = torch.randn(N_EVAL, 16, generator=g)
    ids = np.arange(0, H, dtype=np.uint64)
    w_in = gen_weights(ids, 16, seed=seed + 11, scale=1.0 / 4.0)
    w_out = gen_weights(ids, N_OUT, seed=seed + 29, scale=0.05)
    W_in = torch.from_numpy(w_in)
    W_out = torch.from_numpy(w_out)
    with torch.no_grad():
        h = X_cal @ W_in.T
        h.relu_()
        mean_act = h.mean(0).contiguous()
        del h
        he = X_ev @ W_in.T
        he.relu_()
        logits = he @ W_out
        del he
    means = mean_act.numpy()
    core = _topk_merge([], means, 0, 8)
    core_ids = [int(i) for _, i in core]
    pred = logits.numpy().argmax(1).astype(np.int32)
    np.save(os.path.join(out_dir, "predictions.npy"), pred)
    labels_sha = _labels_sha(H)
    out = {
        "neurons": H, "status": "ok", "mode": "direct",
        "core_ids": core_ids, "labels_sha": labels_sha,
        "means_sha": sha256_bytes(means.astype("<f4", copy=False).tobytes()),
        "logits_sha": sha256_bytes(logits.numpy().astype("<f4", copy=False).tobytes()),
        "predictions_sha": sha256_bytes(pred.tobytes()),
        "stage_s": time.time() - t0,
        "peak_rss_from_proc": None,
    }
    save_json(os.path.join(out_dir, "summary.json"), out)
    return {
        "metrics": {k: out[k] for k in ("neurons", "stage_s", "labels_sha",
                                        "predictions_sha", "core_ids")},
        "outputs": ["summary.json", "predictions.npy"],
        "note": "banc complet en RAM directe (sans paquets), garde 5,80 Go",
    }
