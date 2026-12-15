"""Réseau pulse-essaim : banque de neurones, routeur 50 voisins, compteurs (n, s).

Représentations réelles :
- 350 couches actives x 4096 = 1 433 600 neurones, chacun avec un état dense de
  512 float32 => 2 936 012 800 octets (2,9 Go).
- Capacité compacte : 727 couches x 4096 + 1 000 000 de spécialistes = 3 977 792
  enregistrements de 99 octets (liens creux « direction + exécution »).
- Routeur : table de 50 voisins par signal, compteurs (n, s) par neurone.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .keys import key_parts


# 99 octets exactement : métadonnées 10 o + 8 liens x 8 o + proto 16 o + 5 o.
NEURON_DTYPE = np.dtype(
    [
        ("layer", "<u2"),
        ("slot", "<u2"),
        ("task", "u1"),
        ("revision", "<u2"),
        ("session", "<u2"),
        ("symbol", "u1"),
        ("target", "<u4", (8,)),
        ("src", "u1", (8,)),
        ("dst", "u1", (8,)),
        ("weight", "i1", (8,)),
        ("gate", "i1", (8,)),
        ("proto", "i1", (16,)),
        ("bias", "<i2"),
        ("flags", "u1"),
        ("checksum", "<u4"),
        ("pad", "u1", (2,)),
    ],
    align=False,
)
assert NEURON_DTYPE.itemsize == 99, NEURON_DTYPE.itemsize


def make_neuron_records(
    n: int,
    seed: int,
    width: int = 4096,
    active_layers: int = 350,
    hidden_dim: int = 48,
    chunk: int = 250_000,
) -> np.ndarray:
    """Construit n enregistrements compacts déterministes de 99 octets."""
    rec = np.zeros(n, dtype=NEURON_DTYPE)
    idx = np.arange(n, dtype=np.int64)
    base_idx = idx % 260
    rec["layer"] = (idx // width).astype(np.uint16)
    rec["slot"] = (idx % width).astype(np.uint16)
    rec["task"] = (base_idx % 10).astype(np.uint8)
    rec["revision"] = (idx // 260 + 1).astype(np.uint16)
    rec["session"] = (idx % 4096 + 1).astype(np.uint16)
    rec["symbol"] = (base_idx // 10).astype(np.uint8)

    layer = rec["layer"].astype(np.int64)
    slot = rec["slot"].astype(np.int64)
    active_n = active_layers * width
    for j in range(8):
        tslot = (slot + 137 * (j + 1) + 17 * j * j) % width
        rec["target"][:, j] = ((layer * width + tslot) % active_n).astype(np.uint32)
        rec["src"][:, j] = ((idx * (2 * j + 3) + 7 * j + 1) % hidden_dim).astype(np.uint8)
        rec["dst"][:, j] = ((idx * (5 * j + 7) + 11 * j + 3) % hidden_dim).astype(np.uint8)
        w = ((idx * (13 * (j + 1)) + 29 * j + 41) % 254) - 127
        w = np.where(w == 0, 1, w)
        rec["weight"][:, j] = w.astype(np.int8)
        rec["gate"][:, j] = np.where((idx + j) % 2 == 0, 1, -1).astype(np.int8)

    rng = np.random.default_rng(seed)
    signs = np.array([-127, 127], dtype=np.int8)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        m = end - start
        rec["proto"][start:end] = rng.choice(signs, size=(m, 16))
        rec["bias"][start:end] = rng.integers(-64, 65, size=m, dtype=np.int16)
        rec["flags"][start:end] = rng.integers(0, 256, size=m, dtype=np.uint8)
        rec["checksum"][start:end] = (
            (idx[start:end].astype(np.uint32) * np.uint32(2654435761))
            ^ (rec["task"][start:end].astype(np.uint32) * np.uint32(2246822519))
        ).astype(np.uint32)
    return rec


def create_dense_bank(active_n: int = 1_433_600, dim: int = 512, seed: int = 0) -> np.ndarray:
    """Alloue et touche réellement la banque d'états : active_n x dim float32 (2,9 Go)."""
    dense = np.empty((active_n, dim), dtype=np.float32)
    rng = np.random.default_rng(seed + 100_003)
    chunk = 65_536
    for start in range(0, active_n, chunk):
        end = min(active_n, start + chunk)
        m = end - start
        dense[start:end, :16] = rng.uniform(-1.0, 1.0, size=(m, 16)).astype(np.float32)
        dense[start:end, 16:] = 0.0
    return dense


@dataclass
class SwarmTables:
    inject_layers: list[int]
    buckets: list[int]
    tables: np.ndarray          # (n_inject, 256, 50) slots locaux 0..4095
    proto: np.ndarray           # (n_inject, 4096, 16) float32
    link_src: np.ndarray        # (n_inject, 4096, 8) uint8
    link_dst: np.ndarray        # (n_inject, 4096, 8) uint8
    link_w: np.ndarray          # (n_inject, 4096, 8) float32 poids /127
    task: np.ndarray            # (n_inject, 4096) uint8
    dense_coef: float = 0.5
    hash_bits: int = 8
    neighbors: int = 50
    proximity_fraction: float = 0.25


def _popcount_bytes() -> np.ndarray:
    pc = np.zeros(256, dtype=np.uint8)
    for x in range(256):
        pc[x] = bin(x).count("1")
    return pc


def build_swarm_tables(
    records: np.ndarray,
    config: dict,
    seed: int = 0,
    inject_layers: Optional[list[int]] = None,
) -> SwarmTables:
    sw = config["swarm"]
    lm = config["language"]
    width = sw["layer_width"]
    active_layers = sw["active_layers"]
    n_neighbors = sw["neighbors"]
    hash_bits = sw["hash_bits"]
    if inject_layers is None:
        inject_layers = config["pulse"]["inject_layers"]
    buckets = []
    for layer_idx in inject_layers:
        b = min(active_layers - 1, int(layer_idx * active_layers / lm["n_layers"]))
        buckets.append(b)
    if len(set(buckets)) != len(buckets):
        raise ValueError(f"buckets de couches non uniques: {buckets}")

    tables = np.zeros((len(inject_layers), 256, n_neighbors), dtype=np.int32)
    protos = np.zeros((len(inject_layers), width, 16), dtype=np.float32)
    link_src = np.zeros((len(inject_layers), width, 8), dtype=np.uint8)
    link_dst = np.zeros((len(inject_layers), width, 8), dtype=np.uint8)
    link_w = np.zeros((len(inject_layers), width, 8), dtype=np.float32)
    tasks = np.zeros((len(inject_layers), width), dtype=np.uint8)

    pc = _popcount_bytes()
    code_values = np.arange(256, dtype=np.uint8)
    for ii, bucket in enumerate(buckets):
        base = bucket * width
        sl = records[base : base + width]
        proto = sl["proto"].astype(np.float32) / 127.0
        protos[ii] = proto
        link_src[ii] = sl["src"]
        link_dst[ii] = sl["dst"]
        link_w[ii] = sl["weight"].astype(np.float32) / 127.0
        tasks[ii] = sl["task"]
        signs = (proto[:, :hash_bits] > 0).astype(np.uint8)
        codes = (signs * (1 << np.arange(hash_bits, dtype=np.uint16))).sum(axis=1).astype(np.uint8)
        # Tri des 4096 neurones autour du code du signal : distance de Hamming puis alignement.
        for code in range(256):
            d = pc[codes ^ np.uint8(code)]
            bits = ((code >> np.arange(hash_bits)) & 1).astype(np.float32) * 2 - 1
            align = proto[:, :hash_bits] @ bits
            order = np.lexsort((-align, d))[:n_neighbors]
            tables[ii, code] = order.astype(np.int32)
    return SwarmTables(
        inject_layers=list(inject_layers),
        buckets=buckets,
        tables=tables,
        proto=protos,
        link_src=link_src,
        link_dst=link_dst,
        link_w=link_w,
        task=tasks,
        dense_coef=sw.get("dense_coef", 0.5),
        hash_bits=hash_bits,
        neighbors=n_neighbors,
        proximity_fraction=sw["proximity_fraction"],
    )


def make_projection(dim: int = 48, qdim: int = 16, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed + 7001)
    p = rng.normal(0.0, 1.0 / math.sqrt(dim), size=(dim, qdim)).astype(np.float32)
    return p


def query_batch(
    h: np.ndarray,
    proj: np.ndarray,
    tables: SwarmTables,
    inj_idx: int,
    counters_n: np.ndarray,
    counters_s: np.ndarray,
):
    """Calcule candidats, proximité et sélection par compteurs pour un lot de signaux."""
    h = h.astype(np.float32, copy=False)
    q = h @ proj
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-8
    bits = (q[:, : tables.hash_bits] > 0).astype(np.uint16)
    codes = (bits * (1 << np.arange(tables.hash_bits, dtype=np.uint16))).sum(axis=1)
    cands = tables.tables[inj_idx][codes]  # (N, 50) slots locaux
    proto_c = tables.proto[inj_idx][cands]  # (N, 50, 16)
    prox = np.einsum("ni,nki->nk", q, proto_c)
    order = np.argsort(-prox, axis=1)
    cands = np.take_along_axis(cands, order, axis=1)
    prox = np.take_along_axis(prox, order, axis=1)
    base = tables.buckets[inj_idx] * tables.proto.shape[1]
    g = cands.astype(np.int64) + base
    n = counters_n[g].astype(np.float32)
    s = counters_s[g].astype(np.float32)
    p = (s + 1.0) / (n + 2.0) + 1e-4 * prox
    pick = np.argmax(p, axis=1)
    chosen = cands[np.arange(len(cands)), pick]
    return cands, prox, g, chosen


def collect_signals(
    model,
    data_ids: np.ndarray,
    injection_layers: list[int],
    config: dict,
    n_batches: int = 2,
    seed: int = 0,
):
    """Collecte de vrais états cachés du LM sur des lots d'entraînement."""
    torch.manual_seed(seed)
    lm = config["language"]
    T = lm["seq_len"]
    B = config["train"]["batch_size"]
    data = torch.tensor(data_ids, dtype=torch.long)
    hs = {l: [] for l in injection_layers}
    ys = []
    model.eval()
    with torch.no_grad():
        for _ in range(n_batches):
            starts = torch.randint(0, len(data) - T - 1, (B,))
            x = torch.stack([data[i : i + T] for i in starts])
            y = torch.stack([data[i + 1 : i + T + 1] for i in starts])
            _, hidden = model(x, return_hidden=True)
            for l in injection_layers:
                hs[l].append(hidden[l].reshape(-1, lm["dim"]).cpu().numpy())
            ys.append(y.reshape(-1).cpu().numpy())
    out_h = {l: np.concatenate(hs[l], axis=0).astype(np.float32) for l in injection_layers}
    out_y = np.concatenate(ys, axis=0).astype(np.int64)
    model.train()
    return out_h, out_y


def calibrate_counters(
    hs: dict[int, np.ndarray],
    targets: np.ndarray,
    proj: np.ndarray,
    tables: SwarmTables,
    active_n: int,
    seed: int = 0,
    exploration: float = 0.1,
    max_per_neuron: int = 65535,
):
    """Apprentissage en ligne des compteurs (n, s) : récompense = bonne étiquette de tâche."""
    rng = np.random.default_rng(seed + 31337)
    n_count = np.zeros(active_n, dtype=np.uint16)
    s_count = np.zeros(active_n, dtype=np.uint16)
    target_tasks = (targets % 10).astype(np.uint8)
    total = 0
    rewards = 0
    for inj_idx, layer_idx in enumerate(tables.inject_layers):
        h = hs[layer_idx]
        cands, prox, g, _ = query_batch(
            h, proj, tables, inj_idx, n_count, s_count
        )
        base = tables.buckets[inj_idx] * tables.proto.shape[1]
        tasks = tables.task[inj_idx]
        for i in range(len(h)):
            if rng.random() < exploration:
                pick = int(rng.integers(0, tables.neighbors))
            else:
                c = cands[i]
                gg = g[i]
                p = (s_count[gg].astype(np.float32) + 1.0) / (
                    n_count[gg].astype(np.float32) + 2.0
                )
                pick = int(np.argmax(p))
            local = int(cands[i, pick])
            gid = base + local
            ok = int(tasks[local] == target_tasks[i])
            nv = int(n_count[gid]) + 1
            sv = int(s_count[gid]) + ok
            n_count[gid] = min(nv, max_per_neuron)
            s_count[gid] = min(sv, max_per_neuron)
            total += 1
            rewards += ok
    return n_count, s_count, {"signals": total, "train_reward_rate": rewards / max(total, 1)}


def evaluate_selection(
    hs: dict[int, np.ndarray],
    targets: np.ndarray,
    proj: np.ndarray,
    tables: SwarmTables,
    counters_n: np.ndarray,
    counters_s: np.ndarray,
    proximity_fraction: float = 0.25,
):
    """Exactitude de sélection sur des signaux réels : routeur compteurs vs proximité 25 %."""
    target_tasks = (targets % 10).astype(np.uint8)
    total = 0
    counter_hits = 0
    prox_expected = 0.0
    oracle_hits = 0
    task_match_50 = 0
    per_layer = {}
    for inj_idx, layer_idx in enumerate(tables.inject_layers):
        h = hs[layer_idx]
        cands, prox, g, chosen = query_batch(
            h, proj, tables, inj_idx, counters_n, counters_s
        )
        tasks_c = tables.task[inj_idx][cands]  # (N,50)
        match = tasks_c == target_tasks[:, None]
        topk = max(1, int(round(tables.neighbors * proximity_fraction)))
        c_acc = float(np.mean(tables.task[inj_idx][chosen] == target_tasks))
        p_acc = float(np.mean(match[:, :topk]))
        o_acc = float(np.mean(np.any(match, axis=1)))
        n_signals = len(h)
        counter_hits += c_acc * n_signals
        prox_expected += p_acc * n_signals
        oracle_hits += o_acc * n_signals
        task_match_50 += float(np.mean(match)) * n_signals
        total += n_signals
        per_layer[str(layer_idx)] = {
            "bucket": tables.buckets[inj_idx],
            "signals": n_signals,
            "counter_acc": c_acc,
            "proximity25_acc": p_acc,
            "oracle50_acc": o_acc,
        }
    return {
        "signals": total,
        "counter_acc": counter_hits / max(total, 1),
        "proximity25_acc": prox_expected / max(total, 1),
        "oracle50_acc": oracle_hits / max(total, 1),
        "mean_task_match_in_50": task_match_50 / max(total, 1),
        "proximity_topk": max(1, int(round(tables.neighbors * proximity_fraction))),
        "per_layer": per_layer,
    }


def measure_router_latency(
    h: np.ndarray,
    proj: np.ndarray,
    tables: SwarmTables,
    counters_n: np.ndarray,
    counters_s: np.ndarray,
    repeats: int = 5,
):
    """Temps par signal du routeur (projection + 50 voisins + compteurs), hors exécution."""
    n = len(h)
    query_batch(h, proj, tables, 0, counters_n, counters_s)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        query_batch(h, proj, tables, 0, counters_n, counters_s)
        times.append((time.perf_counter() - t0) / n * 1e6)
    times.sort()
    return {"us_per_signal": times[len(times) // 2], "signals": n, "repeats": repeats}
