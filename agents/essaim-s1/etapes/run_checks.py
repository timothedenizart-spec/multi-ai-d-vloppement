#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verifications ciblees des corrections connues du moteur paquets :
  - ordre exact des additions flottantes (reduction ordonnee) ;
  - gros paquets (un seul paquet par defaut) ;
  - garde-fou disque (refus avant calcul, file intacte, puis acceptation) ;
  - egalite de l'encodage par paquets avec l'encodage direct.

Usage : .venv/bin/python run_checks.py [--data-root ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim import s1_packets, s1_token  # noqa: E402
from pulse_essaim.packet_engine import (  # noqa: E402
    DiskLimitExceeded, EngineConfig, PacketEngine,
)

DEFAULT_DATA_ROOT = os.path.abspath(os.path.join(ROOT, "..", "..", ".."))
OUT_DIR = os.path.join(ROOT, "mesures")


def check_ordered() -> dict:
    """1025 termes : [1.0] + 1024 x 1e-16, paquets de 4 forces."""
    workdir = os.path.join(ROOT, "runs", "checks", "ordered")
    shutil.rmtree(workdir, ignore_errors=True)
    terms = [1.0] + [1e-16] * 1024
    cfg = EngineConfig(max_packet_units=4)
    engine = PacketEngine(workdir, cfg)

    def compute(units) -> bytes:
        return b"".join(struct.pack("<d", float(v)) for v in units)

    res = engine.run("ordered_1025", terms, compute, bytes_per_unit=8,
                     keep_parts=True, log_events=False)

    def step(acc: float, chunk: bytes) -> float:
        for (v,) in struct.iter_unpack("<d", chunk):
            acc += v  # ajout sequentiel, dans l'ordre exact des parties
        return acc

    ordered = engine.ordered_reduce(0.0, step)

    # Reduction naive interdite : somme de chaque paquet puis somme des paquets.
    naive = 0.0
    for chunk in engine.iter_parts():
        s = 0.0
        for (v,) in struct.iter_unpack("<d", chunk):
            s += v
        naive += s
    engine.close()

    direct = 0.0
    for v in terms:
        direct += v

    def hx(x: float) -> str:
        return struct.pack("<d", x).hex()

    return {
        "termes": len(terms),
        "paquets_forces": res.packets,
        "part_files": len(res.part_files_written),
        "direct_hex": hx(direct),
        "ordonne_hex": hx(ordered),
        "naif_groupe_hex": hx(naive),
        "direct_egal_ordonne": hx(direct) == hx(ordered),
        "direct_egal_naif_groupe": hx(direct) == hx(naive),
        "naif_groupe_different": hx(direct) != hx(naive),
    }


def _encode_compute(tok, lines, bos_id, eos_id):
    def compute(unit_range) -> bytes:
        out = bytearray()
        for i in unit_range:
            ids = [bos_id]
            ids.extend(tok.encode(lines[i]).ids)
            ids.append(eos_id)
            out += np.asarray(ids, dtype="<i8").tobytes()
        return bytes(out)
    return compute


def check_disk_guard(data_root: str) -> dict:
    corpus = os.path.join(data_root, "data", "corpus", "s1_long")
    tok_path = os.path.join(data_root, "data", "tok", "bpe1024_s1_long.json")
    lines = s1_token.load_lines(os.path.join(corpus, "val.txt"))
    tok = s1_token.get_tokenizer(tok_path, None)
    bos_id, eos_id = tok.token_to_id("[BOS]"), tok.token_to_id("[EOS]")
    max_utf8 = max(len(l.encode("utf-8")) for l in lines)
    disk_bpu = (max_utf8 + 8) * 8
    required = len(lines) * disk_bpu
    compute = _encode_compute(tok, lines, bos_id, eos_id)

    # 1) Quota insuffisant : refus AVANT calcul, file intacte, 0 partie.
    workdir = os.path.join(ROOT, "runs", "checks", "disk_refus")
    shutil.rmtree(workdir, ignore_errors=True)
    cfg = EngineConfig(disk_quota_bytes=required // 2, disk_reserve_bytes=0)
    engine = PacketEngine(workdir, cfg)
    refusal = {}
    try:
        engine.run("val_refus", range(len(lines)), compute, bytes_per_unit=4096,
                   keep_parts=True, log_events=False, disk_bytes_per_unit=disk_bpu)
        refusal["raised"] = False
    except DiskLimitExceeded as e:
        refusal = {
            "raised": True,
            "message": str(e),
            "required_bytes": e.required_bytes,
            "available_bytes": e.available_bytes,
            "max_units": e.max_units,
            "units_requested": e.units_requested,
            "pending_units": e.pending_units,
            "pending_after": engine.pending_units(),
            "parts_after": engine.part_count(),
            "part_files_after": engine.part_file_count(),
        }
    engine.close()
    refusal["quota_bytes"] = required // 2
    refusal["disk_bytes_per_unit"] = disk_bpu
    refusal["units"] = len(lines)

    # 2) Quota suffisant : accepte, gros paquet, sortie identique au direct.
    workdir_ok = os.path.join(ROOT, "runs", "checks", "disk_ok")
    shutil.rmtree(workdir_ok, ignore_errors=True)
    dest = os.path.join(ROOT, "runs", "checks", "val_guard_ok.bin")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    cfg_ok = EngineConfig(disk_quota_bytes=required, disk_reserve_bytes=0)
    engine_ok = PacketEngine(workdir_ok, cfg_ok)
    res = engine_ok.run("val_ok", range(len(lines)), compute, bytes_per_unit=4096,
                        destination=dest, keep_parts=False, log_events=False,
                        disk_bytes_per_unit=disk_bpu)
    engine_ok.close()
    direct = s1_token.encode_stream(tok, lines, tok.token_to_id("[PAD]"),
                                    bos_id, eos_id)
    direct_sha = hashlib.sha256(direct.tobytes()).hexdigest()
    accepted = {
        "quota_bytes": required,
        "disk_bytes_per_unit": disk_bpu,
        "packets": res.packets,
        "max_packet_units": res.max_packet_units,
        "part_files": len(res.part_files_written),
        "disk_output_bytes": res.disk_output_bytes,
        "pending_final": res.pending_final,
        "oom_retries": res.oom_retries,
        "sha256": res.output_sha256,
        "direct_sha256": direct_sha,
        "identique_au_direct": res.output_sha256 == direct_sha,
        "vmhwm": res.vmhwm,
    }
    return {"refus": refusal, "accepte": accepted}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.environ.get("S1_DATA_ROOT", DEFAULT_DATA_ROOT))
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    report = {
        "ordre_des_additions": check_ordered(),
        "garde_fou_disque_s1": check_disk_guard(os.path.abspath(args.data_root)),
    }
    out = os.path.join(OUT_DIR, "corrections.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
