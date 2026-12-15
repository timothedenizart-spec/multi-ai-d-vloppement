#!/usr/bin/env python3
"""Etapes R5 executees par le moteur pulse_essaim (un processus par etape).

  stage_regles   : construit les regles symboliques (cache 5-grammes + magasin
                   de motifs) sur TRAIN, sans gradient, et les ecrit sur disque.
  stage_eval     : relit les regles du disque, puis evalue chaque texte par
                   PAQUETS (file SQLite disque, gouverneur RAM, garde disque,
                   reduction ordonnee). Deux modes : gros paquets (le gouverneur
                   choisit) et petits paquets forces (7 unites) pour le test
                   d'invariance multi-paquets.
"""
import hashlib
import json
import os
import shutil
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
PAQ = os.path.join(HERE, "paquets")
if PAQ not in sys.path:
    sys.path.insert(0, PAQ)

import engine as PEngine  # noqa: E402  (paquets/engine.py, importe resources)
import r5_sym as R  # noqa: E402

CHUNK = 2048


# ---------------------------------------------------------------- etape 1
def stage_regles(ctx):
    a = ctx["args"]
    sp = R.splits_dir(a.get("data_dir"))
    train = R.load_set("train", sp)
    t0 = time.time()
    cache = R.C.NGramCache(train, max_order=int(a.get("order", 5)))
    t_cache = time.time() - t0
    t1 = time.time()
    store = R.S.WordStore(order=1, keep=int(a.get("keep", 5)), min_count=int(a.get("min_count", 3)))
    store.build(train)
    t_store = time.time() - t1
    R.save_rules(ctx["out_dir"], cache, store)
    alloc = int(sum(v[0].nbytes + v[1].nbytes for v in cache.tables.values()))
    return {
        "metrics": {
            "train_bytes": int(len(train)),
            "cache_build_s": round(t_cache, 4),
            "magasin_build_s": round(t_store, 4),
            "n_motifs": int(store.n_entries()),
            "n_entrees_ngram": {str(k): int(len(v[0])) for k, v in cache.tables.items()},
        },
        "alloc_bytes": alloc,
        "outputs": ["regles.npz", "magasin.json"],
        "note": "regles symboliques, aucune descente de gradient",
    }


# ---------------------------------------------------------------- etape 2
def _seq_step(st, chunk):
    buf = st["buf"] + chunk
    m = len(buf) - (len(buf) % 8)
    if m:
        arr = np.frombuffer(buf[:m], dtype="<f8")
        losses = -np.log2(arr + 1e-12)
        for x in losses:
            st["acc"] += float(x)
        st["n"] += len(arr)
        st["h"].update(buf[:m])
    st["buf"] = buf[m:]
    return st


def stage_eval(ctx):
    a = ctx["args"]
    sp = R.splits_dir(a.get("data_dir"))
    cache, store = R.load_rules(ctx["inputs"]["regles"], ctx["inputs"]["magasin"])
    chunk = int(a.get("chunk", CHUNK))
    forced = int(a.get("forced_units", 7))
    delay = float(a.get("delay_s", 0.0))
    cap = int(a.get("cap_bytes", PEngine.DEFAULT_MEASURED_CAP_BYTES))
    results = {}
    paquet_rows = []
    for name in R.SETS:
        v = R.load_set(name, sp)
        n = len(v)
        units = [(s, min(n, s + chunk)) for s in range(0, n, chunk)]
        row = {"n_pos": int(n), "n_units": len(units)}
        for mode, mpu in (("gros", None), ("petits_forces", forced)):
            pdir = os.path.join(ctx["run_dir"], "paquets", name, mode)
            if os.path.isdir(pdir):
                shutil.rmtree(pdir)  # une etape interrompue est refaite depuis zero
            cfg = PEngine.EngineConfig(measured_cap_bytes=cap, max_packet_units=mpu)
            eng = PEngine.PacketEngine(pdir, cfg)
            res = eng.run(
                f"{name}|{mode}", units, R.make_compute(cache, v, order=5, delay=delay),
                bytes_per_unit=chunk * 8,
                destination=os.path.join(pdir, "p.bin"), keep_parts=True,
                log_events=False, disk_bytes_per_unit=chunk * 8,
            )
            st = eng.ordered_reduce({"buf": b"", "acc": 0.0, "n": 0, "h": hashlib.sha256()}, _seq_step)
            eng.close()
            if st["buf"]:
                raise RuntimeError("flux non aligne sur 8 octets")
            bpc = st["acc"] / st["n"]
            row[mode] = {
                "bpc": bpc,
                "bpc_hex": struct.pack("<d", bpc).hex(),
                "p_sha256": st["h"].hexdigest(),
                "n_pos_sommes": int(st["n"]),
                "packets": int(res.packets),
                "max_packet_units": int(res.max_packet_units),
                "min_packet_units": int(res.min_packet_units),
                "rss_peak_sampled": int(res.rss_peak_sampled),
                "vmhwm": int(res.vmhwm),
                "compute_s": round(res.compute_s, 4),
                "total_s": round(res.total_s, 4),
                "spool_s": round(res.spool_s, 4),
                "disk_output_bytes": int(res.disk_output_bytes),
                "disk_peak_bytes": int(res.disk_peak_bytes),
                "queue_db_bytes": int(res.queue_db_bytes),
                "part_files": len(res.part_files_written),
                "pending_final": int(res.pending_final),
                "oom_retries": int(res.oom_retries),
                "cpu_throttles": int(res.cpu_throttles),
                "mem_throttles": int(res.mem_throttles),
                "disk_guard_enabled": bool(res.disk_guard_enabled),
                "disk_bytes_per_unit": int(res.disk_bytes_per_unit),
                "disk_checked_available_start": int(res.disk_checked_available_start),
            }
            paquet_rows.append({"set": name, "mode": mode, **row[mode]})
        row["magasin"] = R.store_metrics(v, store)
        results[name] = row
    out = {"sets": results, "chunk": chunk, "order": 5}
    with open(os.path.join(ctx["out_dir"], "eval_paquets.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(ctx["out_dir"], "paquets.csv"), "w", encoding="utf-8") as f:
        cols = ["set", "mode", "n_units", "packets", "max_packet_units", "min_packet_units",
                "vmhwm", "compute_s", "total_s", "spool_s", "disk_output_bytes",
                "disk_peak_bytes", "queue_db_bytes", "part_files", "pending_final",
                "oom_retries", "cpu_throttles", "mem_throttles", "bpc", "p_sha256"]
        f.write(",".join(cols) + "\n")
        for r in paquet_rows:
            r = dict(r, n_units=results[r["set"]]["n_units"])
            f.write(",".join(str(r[c]) for c in cols) + "\n")
    return {
        "metrics": {"sets": list(R.SETS), "chunk": chunk},
        "outputs": ["eval_paquets.json", "paquets.csv"],
        "note": "evaluation par paquets, reduction ordonnee",
    }
