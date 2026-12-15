"""Vérifications ciblées du moteur appliqué à la brique.

- ordre exact des additions flottantes (direct == ordonné, groupé diffère) ;
- garde-fou disque (refus avant calcul, file intacte) ;
- gros paquets (le gouverneur met tout dans un seul paquet) ;
- capacité : combien de contextes par paquet sous la garde 5,80 Go ;
- équivalence des fonctions d'étape avec les fonctions d'origine de la brique.

Usage : python tests_etapes.py --out mesures/verifs.json
"""
import argparse
import json
import math
import os
import shutil
import struct
import sys

import numpy as np
import torch

import bootstrap
from bootstrap import RUNS_ROOT
from brique_etapes import (DECL_MEM_BPU, GUARD_BYTES, REC_MEM, SEED, STEPS_R, VOCAB,
                           init_runtime, load_data, make_bufA, make_bufB, make_opt_A,
                           make_opt_B, step_A, step_B, step_C)
from engine_paquets import DiskLimitExceeded, EngineConfig, PacketEngine
import resources as res
from pulse.model import build
from pulse.train import set_seed


def bits(x):
    return struct.pack("<d", float(x)).hex()


def test_ordered_reduce(work):
    wd = os.path.join(work, "ordre")
    shutil.rmtree(wd, ignore_errors=True)
    cfg = EngineConfig(measured_cap_bytes=GUARD_BYTES, safety_fraction=0.80,
                       max_packet_units=4)
    eng = PacketEngine(wd, cfg)
    vals = [1.0] + [1e-16] * 1024

    def compute(packet):
        return b"".join(struct.pack("<d", vals[u]) for u in packet)

    eng.run("ordre", range(0, len(vals)), compute, 8, keep_parts=True,
            disk_bytes_per_unit=8)
    pending = bytearray()
    count = 0

    def step(acc, chunk):
        nonlocal count
        pending.extend(chunk)
        full = (len(pending) // 8) * 8
        if full:
            block = bytes(pending[:full])
            del pending[:full]
            for off in range(0, full, 8):
                acc = acc + struct.unpack_from("<d", block, off)[0]
                count += 1
        return acc

    ordered = eng.ordered_reduce(0.0, step)
    direct = 0.0
    for v in vals:
        direct += v
    # somme naïve groupée par paquet (4 valeurs par paquet)
    grouped = 0.0
    for i in range(0, len(vals), 4):
        sub = 0.0
        for v in vals[i:i + 4]:
            sub += v
        grouped += sub
    nb = eng.conn.execute("SELECT COUNT(*) FROM parts").fetchone()[0]
    eng.close()
    return {
        "paquets": int(nb), "unites": len(vals), "valeurs_additionnees": count,
        "direct_bits": bits(direct), "ordonne_bits": bits(ordered),
        "groupe_bits": bits(grouped),
        "ordonne_egal_direct": bits(ordered) == bits(direct),
        "groupe_egal_direct": bits(grouped) == bits(direct),
    }


def test_disk_guard(work):
    wd = os.path.join(work, "disque")
    shutil.rmtree(wd, ignore_errors=True)
    cfg = EngineConfig(measured_cap_bytes=GUARD_BYTES, safety_fraction=0.80,
                       disk_quota_bytes=2000, disk_reserve_bytes=1000)
    eng = PacketEngine(wd, cfg)
    called = {"n": 0}

    def compute(packet):
        called["n"] += 1
        return b"".join(struct.pack("<d", float(u)) for u in packet)

    err = None
    try:
        eng.run("disque", range(0, 200), compute, 8, keep_parts=True,
                disk_bytes_per_unit=8)
    except DiskLimitExceeded as e:
        err = e
    out = {
        "refuse": err is not None,
        "compute_appele": called["n"] > 0,
        "unites_en_attente": eng.pending_units(),
        "parties_ecrites": eng.part_count(),
    }
    if err is not None:
        out.update({
            "requis_octets": err.required_bytes, "disponible_octets": err.available_bytes,
            "max_unites": err.max_units, "demande": err.units_requested,
        })
    eng.close()
    return out


def test_big_packet(work):
    wd = os.path.join(work, "gros")
    shutil.rmtree(wd, ignore_errors=True)
    cfg = EngineConfig(measured_cap_bytes=GUARD_BYTES, safety_fraction=0.80)
    eng = PacketEngine(wd, cfg)

    def compute(packet):
        return b"".join(struct.pack("<I", u) for u in packet)

    units = 5000
    r = eng.run("gros", range(0, units), compute, 1000, keep_parts=True,
                disk_bytes_per_unit=4)
    # capacité sous la garde pour un contexte de la brique
    fit, info = eng.choose_packet_units(pending=10 ** 9, est_bpu=DECL_MEM_BPU,
                                        rss_now=res.current_rss_bytes(),
                                        mem_avail=res.mem_available_bytes(), cpu_pct=0.0)
    out = {
        "unites": units, "paquets": r.packets, "max_paquet_unites": r.max_packet_units,
        "min_paquet_unites": r.min_packet_units,
        "fichiers_de_parties": eng.part_file_count(),
        "pic_rss_Mo": r.rss_peak_sampled / 1e6,
        "capacite_contextes_par_paquet": fit,
        "capacite_info": info,
        "decl_mem_bpu": DECL_MEM_BPU,
    }
    eng.close()
    return out


def _same_state(a, b):
    ka, kb = a.state_dict(), b.state_dict()
    same = set(ka) == set(kb)
    max_diff = 0.0
    if same:
        for k in ka:
            if not torch.equal(ka[k], kb[k]):
                same = False
            max_diff = max(max_diff, float((ka[k].float() - kb[k].float()).abs().max().item()))
    return same, max_diff


def test_helpers_vs_original(work, steps=8):
    init_runtime()
    tr, va, te, nch, vocab = load_data()
    from bench.retention3 import phase_B, phase_C, train_A
    from pulse.remedies import QuotaReplay, ReplayBuffer
    out = {}
    # phase A
    set_seed(SEED)
    m1 = build("titans", vocab)
    set_seed(SEED)
    m2 = build("titans", vocab)
    train_A(m1, tr, steps, seed=SEED)
    opt = make_opt_A(m2)
    gen = np.random.default_rng(SEED)
    for s in range(steps):
        step_A(m2, opt, tr, gen, s, steps)
    same, md = _same_state(m1, m2)
    out["A"] = {"identique": same, "max_abs_diff": md}
    # phase B
    bufA1 = ReplayBuffer(48, 128).fill(tr, np.random.default_rng(SEED + 1))
    bufA2 = make_bufA(tr)
    phase_B(m1, steps, 0.10, bufA1, seed=4242)
    optB = make_opt_B(m2)
    genB = np.random.default_rng(4242)
    for s in range(steps):
        step_B(m2, optB, bufA2, genB, s, steps, 0.10)
    same, md = _same_state(m1, m2)
    out["B"] = {"identique": same, "max_abs_diff": md}
    # phase C
    bufB1 = QuotaReplay(48, 128).add_episodes("B", np.random.default_rng(SEED + 2)).ep["B"]
    bufB2 = make_bufB()
    phase_C(m1, steps, 0.10, bufA1, bufB1, seed=5151)
    optC = make_opt_B(m2)
    genC = np.random.default_rng(5151)
    for s in range(steps):
        step_C(m2, optC, bufA2, bufB2, genC, s, steps, 0.10)
    same, md = _same_state(m1, m2)
    out["C"] = {"identique": same, "max_abs_diff": md}
    out["steps"] = steps
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    work = os.path.join(RUNS_ROOT, "verifs")
    os.makedirs(work, exist_ok=True)
    init_runtime()
    out = {
        "ordre_reduction": test_ordered_reduce(work),
        "garde_disque": test_disk_guard(work),
        "gros_paquet": test_big_packet(work),
        "fonctions_etape_vs_origine": test_helpers_vs_original(work),
        "garde_octets": GUARD_BYTES,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
