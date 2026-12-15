#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Traitements S1 par PAQUETS DE CALCUL (moteur paquets-calcul).

Deux usages :
  1. encodage BPE d'un split long : unite = une ligne ; les paquets de lignes
     sont choisis par le gouverneur (gros paquets par defaut), les resultats
     sont ajoutes dans l'ordre exact dans les parties disque, garde-fou disque
     actif, puis fusionnes en un fichier d'identifiants int64.
  2. evaluation val/test : unite = un lot (batch) de blocs ; chaque paquet
     renvoie les statistiques de CHAQUE lot (pas de somme par paquet), et
     ordered_reduce additionne les pertes lot par lot dans l'ordre exact.
     La somme flottante est donc accumulee dans le meme ordre que l'execution
     directe (identiques au bit pres).
"""

from __future__ import annotations

import os
import shutil
import struct
import time

import numpy as np

from .packet_engine import EngineConfig, PacketEngine

REC = struct.Struct("<d5Q")  # loss_sum (float64), tok_n, top1, top5, e4hits, e4pos


def _fresh_engine(workdir: str, cfg: EngineConfig | None = None) -> PacketEngine:
    shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir, exist_ok=True)
    return PacketEngine(workdir, cfg or EngineConfig())


def encode_split_packets(workdir: str, lines: list[str], tok, bos_id: int,
                         eos_id: int, destination: str) -> dict:
    """Encode toutes les lignes en identifiants int64 little-endian.

    Memes appels que encode_stream() : pour chaque ligne [BOS] + ids + [EOS].
    """
    n_lines = len(lines)
    max_utf8 = max((len(l.encode("utf-8")) for l in lines), default=0)
    # Borne haute du format de sortie : au plus (octets UTF-8 + 3) jetons par
    # ligne, 8 octets par jeton (int64). Sert au garde-fou disque.
    disk_bpu = (max_utf8 + 8) * 8
    # Estimation memoire par ligne (octets) ; le gouverneur choisit le plus
    # grand paquet qui tient sous son plafond.
    mem_bpu = 4096

    engine = _fresh_engine(workdir)

    def compute(unit_range) -> bytes:
        out = bytearray()
        for i in unit_range:
            ids = [bos_id]
            ids.extend(tok.encode(lines[i]).ids)
            ids.append(eos_id)
            out += np.asarray(ids, dtype="<i8").tobytes()
        return bytes(out)

    t0 = time.time()
    res = engine.run(
        f"encode_{os.path.basename(destination)}",
        range(0, n_lines),
        compute,
        bytes_per_unit=mem_bpu,
        destination=destination,
        keep_parts=False,
        log_events=False,
        disk_bytes_per_unit=disk_bpu,
    )
    engine.close()
    wall = time.time() - t0
    return {
        "lines": n_lines,
        "tokens": os.path.getsize(destination) // 8,
        "packets": res.packets,
        "max_packet_units": res.max_packet_units,
        "min_packet_units": res.min_packet_units,
        "part_files_written": len(res.part_files_written),
        "disk_output_bytes": res.disk_output_bytes,
        "disk_peak_bytes": res.disk_peak_bytes,
        "disk_bytes_per_unit": disk_bpu,
        "bytes_per_unit_declared": mem_bpu,
        "bytes_per_unit_effective": res.bytes_per_unit_effective,
        "rss_start": res.rss_start,
        "rss_peak_sampled": res.rss_peak_sampled,
        "vmhwm": res.vmhwm,
        "oom_retries": res.oom_retries,
        "pending_final": res.pending_final,
        "output_sha256": res.output_sha256,
        "packet_wall_s": wall,
        "packet_compute_s": res.compute_s,
        "destination_bytes": os.path.getsize(destination),
    }


def eval_split_packets(workdir: str, model, ids: np.ndarray, seq: int,
                       batch: int) -> tuple[dict, dict]:
    """Evaluation par paquets avec reduction ordonnee exacte."""
    from .s1_core import eval_prepare, eval_one_batch

    xs, ys = eval_prepare(ids, seq)
    n_blocks = xs.shape[0]
    n_batches = (n_blocks + batch - 1) // batch
    # Estimation memoire par lot : logits + activations (lot x seq x vocab).
    mem_bpu = max(8 * 1024 * 1024, batch * seq * 1024 * 4 * 2)
    engine = _fresh_engine(workdir)

    def compute(unit_range) -> bytes:
        out = bytearray()
        for b in unit_range:
            i = b * batch
            rec = eval_one_batch(model, xs, ys, i, batch, seq)
            out += REC.pack(*rec)
        return bytes(out)

    t0 = time.time()
    res = engine.run(
        f"eval_{n_batches}lots",
        range(0, n_batches),
        compute,
        bytes_per_unit=mem_bpu,
        keep_parts=True,
        log_events=False,
        disk_bytes_per_unit=REC.size,
    )

    def step(acc: dict, chunk: bytes) -> dict:
        if len(chunk) % REC.size:
            raise RuntimeError("partie d'evaluation non alignee sur un enregistrement")
        for (ls, tn, t1, t5, e4h, e4p) in REC.iter_unpack(chunk):
            # Ordre exact des additions flottantes : un lot apres l'autre.
            acc["loss_sum"] += ls
            acc["tok_n"] += tn
            acc["top1"] += t1
            acc["top5"] += t5
            acc["exact4_hits"] += e4h
            acc["exact4_pos"] += e4p
        return acc

    acc = engine.ordered_reduce(
        {"loss_sum": 0.0, "tok_n": 0, "top1": 0, "top5": 0,
         "exact4_hits": 0, "exact4_pos": 0}, step)
    engine.close()
    wall = time.time() - t0
    info = {
        "n_blocks": int(n_blocks),
        "batch": batch,
        "n_batches": int(n_batches),
        "packets": res.packets,
        "max_packet_units": res.max_packet_units,
        "part_files_written": len(res.part_files_written),
        "disk_output_bytes": res.disk_output_bytes,
        "disk_bytes_per_unit": REC.size,
        "bytes_per_unit_declared": mem_bpu,
        "bytes_per_unit_effective": res.bytes_per_unit_effective,
        "rss_peak_sampled": res.rss_peak_sampled,
        "vmhwm": res.vmhwm,
        "oom_retries": res.oom_retries,
        "pending_final": res.pending_final,
        "packet_wall_s": wall,
        "packet_compute_s": res.compute_s,
    }
    acc_out = dict(acc)
    acc_out["loss_sum_hex"] = struct.pack("<d", acc["loss_sum"]).hex()
    return acc_out, info
