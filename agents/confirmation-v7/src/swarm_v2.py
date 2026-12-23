"""Briques compactes partagées v2 : 350 couches x 4096, liens 8, banque dense.

Reprend le format exact de l'assemblage v1 :
- capacité compacte 3 977 792 enregistrements de 99 octets ;
- banque active 350 x 4096 = 1 433 600 neurones ;
- état dense 512 float32 par neurone = 2 936 012 800 octets (2,936 Go) ;
- table de routage : 350 couches x 256 codes x 50 voisins ;
- 8 liens creux (src, dst, poids) par neurone.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WIDTH = 4096
ACTIVE_LAYERS = 350
ACTIVE_N = ACTIVE_LAYERS * WIDTH
CAPACITY = 3_977_792
DENSE_DIM = 512
HASH_BITS = 8
NEIGHBORS = 50
DENSE_COEF = 0.5

NEURON_DTYPE = np.dtype(
    [
        ("layer", "<u2"), ("slot", "<u2"), ("task", "u1"), ("revision", "<u2"),
        ("session", "<u2"), ("symbol", "u1"), ("target", "<u4", (8,)),
        ("src", "u1", (8,)), ("dst", "u1", (8,)), ("weight", "i1", (8,)),
        ("gate", "i1", (8,)), ("proto", "i1", (16,)), ("bias", "<i2"),
        ("flags", "u1"), ("checksum", "<u4"), ("pad", "u1", (2,)),
    ],
    align=False,
)
assert NEURON_DTYPE.itemsize == 99, NEURON_DTYPE.itemsize


def make_neuron_records(n: int = CAPACITY, seed: int = 0, chunk: int = 250_000) -> np.ndarray:
    rec = np.zeros(n, dtype=NEURON_DTYPE)
    idx = np.arange(n, dtype=np.int64)
    base_idx = idx % 260
    rec["layer"] = (idx // WIDTH).astype(np.uint16)
    rec["slot"] = (idx % WIDTH).astype(np.uint16)
    rec["task"] = (base_idx % 10).astype(np.uint8)
    rec["revision"] = (idx // 260 + 1).astype(np.uint16)
    rec["session"] = (idx % 4096 + 1).astype(np.uint16)
    rec["symbol"] = (base_idx // 10).astype(np.uint8)
    layer = rec["layer"].astype(np.int64)
    slot = rec["slot"].astype(np.int64)
    body_n = ACTIVE_LAYERS * WIDTH
    for j in range(8):
        tslot = (slot + 137 * (j + 1) + 17 * j * j) % WIDTH
        rec["target"][:, j] = ((layer * WIDTH + tslot) % body_n).astype(np.uint32)
        rec["src"][:, j] = ((idx * (2 * j + 3) + 7 * j + 1) % 48).astype(np.uint8)
        rec["dst"][:, j] = ((idx * (5 * j + 7) + 11 * j + 3) % 48).astype(np.uint8)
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


def create_dense_bank(seed: int = 0) -> np.ndarray:
    """Alloue et touche la banque dense 1 433 600 x 512 float32 = 2,936 Go."""
    dense = np.empty((ACTIVE_N, DENSE_DIM), dtype=np.float32)
    rng = np.random.default_rng(seed + 100_003)
    chunk = 65_536
    for start in range(0, ACTIVE_N, chunk):
        end = min(ACTIVE_N, start + chunk)
        m = end - start
        dense[start:end, :16] = rng.uniform(-1.0, 1.0, size=(m, 16)).astype(np.float32)
        dense[start:end, 16:] = 0.0
    return dense


@dataclass
class SwarmStatic:
    proto: np.ndarray        # (ACTIVE_N, 16) float32
    link_src: np.ndarray     # (ACTIVE_N, 8) uint8
    link_dst: np.ndarray     # (ACTIVE_N, 8) uint8
    link_w: np.ndarray       # (ACTIVE_N, 8) float32
    tables: np.ndarray       # (ACTIVE_LAYERS, 256, 50) int32


def _popcount_bytes() -> np.ndarray:
    pc = np.zeros(256, dtype=np.uint8)
    for x in range(256):
        pc[x] = bin(x).count("1")
    return pc


def build_static(seed: int = 0, verbose: bool = True) -> SwarmStatic:
    t0 = time.time()
    if verbose:
        print("[swarm] génération des enregistrements 99 o ...", flush=True)
    rec = make_neuron_records(CAPACITY, seed=seed)
    sl = rec[:ACTIVE_N]
    proto = sl["proto"].astype(np.float32) / 127.0
    link_src = sl["src"].copy()
    link_dst = sl["dst"].copy()
    link_w = sl["weight"].astype(np.float32) / 127.0
    del rec, sl
    if verbose:
        print(f"[swarm] records prêts {time.time()-t0:.1f}s ; tables 350x256x50 ...", flush=True)
    tables = np.zeros((ACTIVE_LAYERS, 256, NEIGHBORS), dtype=np.int32)
    pc = _popcount_bytes()
    code_rows = np.arange(256, dtype=np.uint8)[:, None]
    bit_rows = ((np.arange(256, dtype=np.uint16)[:, None] >> np.arange(8, dtype=np.uint16)) & 1).astype(np.float32) * 2.0 - 1.0
    for b in range(ACTIVE_LAYERS):
        off = b * WIDTH
        p = proto[off : off + WIDTH]
        low = p[:, 8:16]  # bits 8..15 = code de table
        signs = (low > 0).astype(np.uint8)
        codes = (signs * (1 << np.arange(8, dtype=np.uint8))).sum(axis=1).astype(np.uint8)
        align = low @ bit_rows.T  # (4096, 256), valeurs -8..8 par pas de 2
        rank = np.rint((8.0 - align.T) / 2.0).astype(np.uint16)  # (256,4096), 0 = meilleur
        d = pc[codes[None, :] ^ code_rows]  # (256,4096)
        key = d.astype(np.uint16) * np.uint16(16) + rank
        part = np.argpartition(key, NEIGHBORS, axis=1)[:, :NEIGHBORS]
        pv = np.take_along_axis(key, part, axis=1)
        order = np.argsort(pv, axis=1)
        tables[b] = np.take_along_axis(part, order, axis=1).astype(np.int32)
        if verbose and (b + 1) % 50 == 0:
            print(f"[swarm] tables {b+1}/350 {time.time()-t0:.1f}s", flush=True)
    if verbose:
        print(f"[swarm] static prêt {time.time()-t0:.1f}s", flush=True)
    return SwarmStatic(proto=proto, link_src=link_src, link_dst=link_dst, link_w=link_w, tables=tables)


def ensure_static(cache_path: Path | None = None, verbose: bool = True) -> SwarmStatic:
    if cache_path is None:
        cache_path = Path(__file__).resolve().parents[1] / "work" / "swarm_static_v2.npz"
    if cache_path.exists():
        t0 = time.time()
        z = np.load(cache_path)
        st = SwarmStatic(proto=z["proto"], link_src=z["link_src"], link_dst=z["link_dst"],
                         link_w=z["link_w"], tables=z["tables"])
        if verbose:
            print(f"[swarm] cache chargé {cache_path.name} {time.time()-t0:.1f}s", flush=True)
        return st
    st = build_static(seed=0, verbose=verbose)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, proto=st.proto, link_src=st.link_src, link_dst=st.link_dst,
             link_w=st.link_w, tables=st.tables)
    if verbose:
        print(f"[swarm] cache écrit {cache_path}", flush=True)
    return st


def main() -> int:
    st = ensure_static(verbose=True)
    print(json.dumps({
        "proto": list(st.proto.shape), "link_src": list(st.link_src.shape),
        "link_w": list(st.link_w.shape), "tables": list(st.tables.shape),
        "bytes_proto": int(st.proto.nbytes), "bytes_links": int(st.link_w.nbytes),
        "bytes_tables": int(st.tables.nbytes), "records_bytes": CAPACITY * 99,
        "dense_bytes": ACTIVE_N * DENSE_DIM * 4,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
