"""Application du moteur de paquets (freebuff/paquets-calcul) à la brique liquide.

Objet : accumulation des gradients d'un pas read4 sur N micro-lots, calculée par
paquets sur disque, puis réduction dans l'ordre exact. On vérifie :
  1. invariance : mêmes gradients (bit à bit) et mêmes poids après pas d'optimiseur
     que l'accumulation normale mono-processus ;
  2. découpage : 1 gros paquet (gouverneur) contre paquets forcés de 2 unités :
     sortie fusionnée et gradients identiques au bit près ;
  3. ordre exact des additions flottantes (test [1.0] + 1e-16 x 1024) ;
  4. garde-fou disque (préflight avant calcul, DiskLimitExceeded) ;
  5. mesures : pic RSS, temps, paquets, parties, taille disque.

Usage :
  .venv/bin/python agents/liquid-lnn/etapes/run_paquets.py \
      --out agents/liquid-lnn/etapes/mesures/paquets_resultats.json --work /tmp/liq_paquets
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import struct
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "moteur"))
from liq_stages import ARMS, PROJECT_ROOT, batch_from, load_data, weight_hash  # noqa: E402
from pulse_lnn.model import ModelConfig, TinyLM, lm_loss  # noqa: E402
from pulse_lnn.utils import set_seed  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "paquets"))
from engine import DiskLimitExceeded, EngineConfig, PacketEngine  # noqa: E402


def _flat_grads(params) -> torch.Tensor:
    return torch.cat([p.grad.detach().reshape(-1) for p in params])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "mesures", "paquets_resultats.json"))
    ap.add_argument("--work", default="/tmp/liq_paquets")
    ap.add_argument("--units", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seqlen", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch-seed", type=int, default=77)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d-emb", type=int, default=64)
    ap.add_argument("--d-hidden", type=int, default=96)
    a = ap.parse_args()
    shutil.rmtree(a.work, ignore_errors=True)
    os.makedirs(a.work, exist_ok=True)
    torch.set_num_threads(a.threads)

    t_load = time.perf_counter()
    data = load_data()
    V = data["tok"].vocab_size
    mode, liq_units = ARMS["read4"]
    set_seed(a.seed)
    cfg = dict(vocab_size=V, mode=mode, liquid_units=liq_units,
               d_emb=a.d_emb, d_hidden=a.d_hidden)
    model0 = TinyLM(ModelConfig(**cfg))
    init_state = {k: v.detach().clone() for k, v in model0.state_dict().items()}
    init_hash = weight_hash(model0)
    params0 = list(model0.parameters())
    P = sum(p.numel() for p in params0)

    # Lots identiques pour toutes les variantes (tirage unique).
    gen = torch.Generator().manual_seed(a.batch_seed)
    batches = [batch_from(data["ids"]["train"], a.batch, a.seqlen, gen)
               for _ in range(a.units)]
    data_load_s = time.perf_counter() - t_load

    # ---------------- 1. référence : accumulation normale ----------------
    m = TinyLM(ModelConfig(**cfg))
    m.load_state_dict(copy.deepcopy(init_state))
    params = list(m.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    opt.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    for xb in batches:
        loss = lm_loss(m(xb), xb)
        loss.backward()
    normal_grad = _flat_grads(params).clone()
    gn_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    t_acc = time.perf_counter() - t0
    opt.step()
    normal_hash = weight_hash(m)
    normal_grad_np = normal_grad.numpy().copy()

    def run_packets(tag: str, max_packet_units=None, config_extra=None):
        work = os.path.join(a.work, tag)
        os.makedirs(work, exist_ok=True)
        mm = TinyLM(ModelConfig(**cfg))
        mm.load_state_dict(copy.deepcopy(init_state))
        pp = list(mm.parameters())
        oo = torch.optim.AdamW(pp, lr=a.lr, weight_decay=0.01)
        cfg_engine = EngineConfig(**({"max_packet_units": max_packet_units}
                                     if max_packet_units else {}))
        if config_extra:
            for k, v in config_extra.items():
                setattr(cfg_engine, k, v)
        eng = PacketEngine(work, cfg_engine)

        def compute(units):
            idxs = list(units)
            outs = []
            for i in idxs:
                mm.zero_grad(set_to_none=True)
                loss = lm_loss(mm(batches[int(i)]), batches[int(i)])
                loss.backward()
                g = torch.cat([p.grad.detach().reshape(-1) for p in pp])
                outs.append(g.contiguous().numpy().astype(np.float32).tobytes())
            return b"".join(outs)

        t0p = time.perf_counter()
        dest = os.path.join(work, "grads.bin")
        res = eng.run(name=f"grads_{tag}", units=list(range(a.units)),
                      compute=compute, bytes_per_unit=P * 4,
                      destination=dest, keep_parts=True,
                      disk_bytes_per_unit=P * 4)
        # Réduction ordonnée : chaque vecteur unité est ajouté dans l'ordre exact.
        unit_bytes = P * 4

        def step(state, chunk):
            buf = state["buf"] + chunk
            n = len(buf) // unit_bytes
            acc = state["acc"]
            for i in range(n):
                row = np.frombuffer(buf, dtype=np.float32, count=P, offset=i * unit_bytes)
                acc = acc + row
            return {"acc": acc, "buf": buf[n * unit_bytes:]}

        state = eng.ordered_reduce({"acc": np.zeros(P, dtype=np.float32), "buf": b""}, step)
        red = state["acc"]
        leftover = len(state["buf"])
        wall_p = time.perf_counter() - t0p
        # pas d'optimiseur identique sur le gradient réduit
        for p, piece in zip(pp, torch.from_numpy(red).split([x.numel() for x in pp])):
            p.grad = piece.reshape(p.shape).clone()
        gn = float(torch.nn.utils.clip_grad_norm_(pp, 1.0))
        oo.step()
        h = weight_hash(mm)
        max_grad_diff = float(np.max(np.abs(red - normal_grad_np)))
        exact_grad = bool(np.array_equal(red, normal_grad_np))
        part_files = eng.part_file_count()
        out = {
            "tag": tag, "max_packet_units_setting": max_packet_units,
            "packets": res.packets, "max_packet_units": res.max_packet_units,
            "min_packet_units": res.min_packet_units,
            "part_files": part_files,
            "disk_output_bytes": res.disk_output_bytes,
            "disk_peak_bytes": res.disk_peak_bytes,
            "queue_db_bytes": res.queue_db_bytes,
            "rss_start": res.rss_start, "rss_peak_sampled": res.rss_peak_sampled,
            "vmhwm": res.vmhwm, "peak_under_5_80GB": res.vmhwm < 5_800_000_000,
            "compute_s": res.compute_s, "total_s": res.total_s,
            "throughput_units_s": res.throughput_units_s,
            "cpu_throttles": res.cpu_throttles, "mem_throttles": res.mem_throttles,
            "oom_retries": res.oom_retries, "pending_final": res.pending_final,
            "output_sha256": res.output_sha256,
            "leftover_bytes_after_reduce": leftover,
            "exact_grad_equal_normal": exact_grad,
            "max_abs_grad_diff": max_grad_diff,
            "grad_norm_after_clip": gn,
            "grad_norm_normal": gn_norm,
            "weight_hash": h, "weights_equal_normal": h == normal_hash,
            "wall_s": wall_p,
        }
        eng.close()
        return out

    big = run_packets("gros_paquet")
    small = run_packets("paquets_de_2", max_packet_units=2)
    small["same_sha_as_big"] = small["output_sha256"] == big["output_sha256"]

    # ---------------- 2. ordre exact des additions flottantes ----------------
    def ordre_exact():
        work = os.path.join(a.work, "ordre")
        os.makedirs(work, exist_ok=True)
        cfg_e = EngineConfig(max_packet_units=4)
        eng = PacketEngine(work, cfg_e)
        vals = [1.0] + [1e-16] * 1024

        def compute(units):
            return b"".join(struct.pack("<d", vals[int(u)]) for u in units)

        res = eng.run(name="ordre", units=list(range(len(vals))), compute=compute,
                      bytes_per_unit=8, keep_parts=True, log_events=False)
        # direct séquentiel
        acc = 0.0
        for v in vals:
            acc += v
        direct_hex = struct.pack("<d", acc).hex()
        # réduction ordonnée via le moteur, un terme à la fois
        def step(state, chunk):
            buf = state["buf"] + chunk
            n = len(buf) // 8
            acc2 = state["acc"]
            for i in range(n):
                (val,) = struct.unpack_from("<d", buf, i * 8)
                acc2 += val
            return {"acc": acc2, "buf": buf[n * 8:]}

        st = eng.ordered_reduce({"acc": 0.0, "buf": b""}, step)
        ordered_hex = struct.pack("<d", st["acc"]).hex()
        # naïf : somme de chaque paquet puis somme des paquets
        grouped = [sum(vals[i:i + 4]) for i in range(0, len(vals), 4)]
        naive_hex = struct.pack("<d", sum(grouped)).hex()
        eng.close()
        return {"direct_hex": direct_hex, "ordered_hex": ordered_hex,
                "naive_grouped_hex": naive_hex,
                "ordered_equals_direct": ordered_hex == direct_hex,
                "naive_differs": naive_hex != direct_hex,
                "packets": res.packets, "packet_units_max": res.max_packet_units}

    ordre = ordre_exact()

    # ---------------- 3. garde-fou disque ----------------
    def garde_disque():
        # 5 unités de 100 octets ; quota 400 octets, réserve 0 -> refus avant calcul
        calls = {"n": 0}

        def compute(units):
            calls["n"] += 1
            return b"x" * 100 * len(list(units))

        refused = None
        work2 = os.path.join(a.work, "garde_disque_refus")
        os.makedirs(work2, exist_ok=True)
        cfg2 = EngineConfig(disk_quota_bytes=400, disk_reserve_bytes=0)
        eng2 = PacketEngine(work2, cfg2)
        calls["n"] = 0
        try:
            eng2.run(name="refus", units=list(range(5)), compute=compute,
                     bytes_per_unit=100, disk_bytes_per_unit=100)
            refused = {"raised": False}
        except DiskLimitExceeded as e:
            refused = {"raised": True, "required_bytes": e.required_bytes,
                       "available_bytes": e.available_bytes, "max_units": e.max_units,
                       "units_requested": e.units_requested,
                       "pending_units": e.pending_units, "message": str(e)}
        refused["compute_calls"] = calls["n"]
        refused["parts_written"] = eng2.part_file_count()
        refused["pending_after_refus"] = eng2.pending_units()
        eng2.close()
        # quota suffisant : 500 octets pour 5 unités
        work3 = os.path.join(a.work, "garde_disque_ok")
        os.makedirs(work3, exist_ok=True)
        eng3 = PacketEngine(work3, EngineConfig(disk_quota_bytes=500, disk_reserve_bytes=0))
        calls["n"] = 0
        res_ok = eng3.run(name="ok", units=list(range(5)), compute=compute,
                          bytes_per_unit=100, disk_bytes_per_unit=100)
        accepted = {"raised": False, "packets": res_ok.packets,
                    "disk_output_bytes": res_ok.disk_output_bytes,
                    "disk_guard_enabled": res_ok.disk_guard_enabled,
                    "compute_calls": calls["n"], "output_sha256": res_ok.output_sha256}
        eng3.close()
        return {"refused": refused, "accepted": accepted}

    garde = garde_disque()

    result = {
        "config": {"arm": "read4", "params": P, "units": a.units, "batch": a.batch,
                   "seqlen": a.seqlen, "seed": a.seed, "batch_seed": a.batch_seed,
                   "lr": a.lr, "threads": a.threads, "d_emb": a.d_emb,
                   "d_hidden": a.d_hidden, "bytes_per_unit_grad": P * 4,
                   "data_load_s": data_load_s, "init_weight_hash": init_hash},
        "normal": {"grad_norm_after_clip": gn_norm, "weight_hash": normal_hash,
                   "accumulate_s": t_acc},
        "gros_paquet": big,
        "paquets_de_2": small,
        "ordre_exact": ordre,
        "garde_disque": garde,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps({
        "normal_weight_hash": normal_hash,
        "big": {k: big[k] for k in ("packets", "part_files", "vmhwm", "compute_s",
                                    "exact_grad_equal_normal", "weights_equal_normal")},
        "small": {k: small[k] for k in ("packets", "part_files", "vmhwm", "compute_s",
                                        "exact_grad_equal_normal", "weights_equal_normal",
                                        "same_sha_as_big")},
        "ordre": ordre,
        "garde": {"refused": garde["refused"], "accepted": garde["accepted"]["packets"]},
    }, indent=1))


if __name__ == "__main__":
    main()
