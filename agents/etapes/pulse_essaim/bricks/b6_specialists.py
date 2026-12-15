"""Brique 6 : specialistes compacts « direction + execution ».

Chaque neurone : 8 liens creux + poids + metadonnees = 99 octets exactement.
1 000 000 neurones = 99 000 000 octets. Capacite testee : 3 977 792 neurones.
Le dense (4096 liens) ferait 1 000 000 x 4096 x 4 = 16,384 Go : on montre que la
garde l'arrete avant l'OOM.
"""
import os
import time

import numpy as np

from pulse_essaim import ckpt
from pulse_essaim.measure import rss_bytes, touch_pages

N_LINKS = 8
DIM = 512

SPEC_DTYPE = np.dtype([
    ("links", "<u4", (N_LINKS,)),      # 32 octets
    ("weights", "<i2", (N_LINKS,)),    # 16 octets
    ("scale", "<f2"),                  # 2
    ("tag", "<u2"),                    # 2
    ("birth", "<u4"),                  # 4
    ("checksum", "<u4"),               # 4
    ("meta", "u1", (39,)),             # 39 -> total 99
], align=False)
assert SPEC_DTYPE.itemsize == 99, SPEC_DTYPE.itemsize
BYTES_PER_NEURON = SPEC_DTYPE.itemsize


def _make_block(start_id, count, seed, dim=DIM):
    rng = np.random.default_rng(seed)
    arr = np.zeros(count, dtype=SPEC_DTYPE)
    links = rng.integers(0, dim, size=(count, N_LINKS), dtype=np.uint32)
    weights = rng.integers(-32768, 32768, size=(count, N_LINKS), dtype=np.int16)
    arr["links"] = links
    arr["weights"] = weights
    arr["scale"] = (rng.random(count, dtype=np.float32) * np.float32(0.01)).astype(np.float16)
    arr["tag"] = (np.arange(count, dtype=np.uint64) + start_id).astype(np.uint16)
    arr["birth"] = (np.arange(count, dtype=np.uint64) + start_id).astype(np.uint32)
    # checksum reel : replie les liens et les poids
    cs = np.zeros(count, dtype=np.uint32)
    for k in range(N_LINKS):
        cs ^= (links[:, k] * np.uint32(2654435761)).astype(np.uint32)
        cs ^= (weights[:, k].astype(np.int32).astype(np.uint32) * np.uint32(40503))
    arr["checksum"] = cs
    arr["meta"][:, :4] = np.frombuffer(b"PE10", dtype=np.uint8)
    return arr


def build_block(ctx):
    a = ctx["args"]
    start_id, count, seed = a["start_id"], a["count"], a["seed"]
    t0 = time.time()
    arr = _make_block(start_id, count, seed)
    path = os.path.join(ctx["out_dir"], "block.bin")
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        arr.tofile(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    compute = time.time() - t0
    return {
        "metrics": {
            "start_id": start_id, "count": count, "bytes_per_neuron": BYTES_PER_NEURON,
            "block_bytes": int(arr.nbytes), "checksum_xor": int(np.bitwise_xor.reduce(arr["checksum"])),
            "compute_s": compute, "rss_after": rss_bytes(),
        },
        "alloc_bytes": int(arr.nbytes), "outputs": ["block.bin"],
        "note": "bloc de specialistes ecrit sur disque, puis processus termine",
    }


def infer_block(ctx):
    """Passe d'inference sur un bloc : 8 liens par neurone, lot de signaux."""
    a = ctx["args"]
    batch = a.get("batch", 8)
    seed = a["seed"]
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((batch, DIM), dtype=np.float32)
    t0 = time.time()
    block_path = ctx["inputs"]["block"]
    arr = np.memmap(block_path, dtype=SPEC_DTYPE, mode="r")
    n = arr.shape[0]
    sub = a.get("sub", 32768)
    out_sum = np.zeros(batch, dtype=np.float64)
    out_sq = np.zeros(batch, dtype=np.float64)
    out_max = np.zeros(batch, dtype=np.float32)
    argmax_id = np.zeros(batch, dtype=np.int64)
    n_proc = 0
    for s in range(0, n, sub):
        sl = arr[s:s + sub]
        links = np.asarray(sl["links"], dtype=np.int64)         # (m,8)
        w = np.asarray(sl["weights"], dtype=np.float32) / 32768.0
        sc = np.asarray(sl["scale"], dtype=np.float32)
        # (batch, m, 8) -> accumulation
        vals = x[:, links] * w[None, :, :]
        y = vals.sum(axis=2) * sc[None, :]
        out_sum += y.sum(axis=1, dtype=np.float64)
        out_sq += (y.astype(np.float64) ** 2).sum(axis=1)
        m = y.max(axis=1)
        idx = y.argmax(axis=1) + s
        upd = m > out_max
        out_max = np.where(upd, m, out_max)
        argmax_id = np.where(upd, idx, argmax_id)
        n_proc += y.shape[0] * y.shape[1]
        del vals, y
    compute = time.time() - t0
    out = os.path.join(ctx["out_dir"], "out.npz")
    np.savez(out, sum=out_sum, sumsq=out_sq, max=out_max, argmax=argmax_id)
    alloc = int(batch * min(n, sub) * N_LINKS * 8 + min(n, sub) * N_LINKS * 8)
    return {
        "metrics": {"neurons": int(n), "batch": batch, "macs": int(n * batch * N_LINKS),
                    "compute_s": compute, "us_per_neuron": compute * 1e6 / max(1, n),
                    "sum": [float(v) for v in out_sum], "rss_after": rss_bytes()},
        "alloc_bytes": alloc, "outputs": ["out.npz"],
        "note": "lecture memmap du bloc, sous-blocs de 32768 neurones",
    }


def naive_dense(ctx):
    """Allocation dense 1M x 4096 float32 = 16,384 Go, touchee par blocs : la garde arrete."""
    a = ctx["args"]
    neurons = a.get("neurons", 1_000_000)
    links = a.get("links", 4096)
    total = neurons * links * 4
    # table dense materialisee en morceaux contigus (aucun morceau libere) : 16,384 Go
    chunk_bytes = 64 * 1024 * 1024
    n_elems = chunk_bytes // 4
    keep = []
    touched = 0
    while touched < total:
        c = np.ones(n_elems, dtype=np.float32)
        c[::4096] = 1.0  # deja touche par np.ones
        keep.append(c)
        touched += c.nbytes
        _ = rss_bytes()
    out = os.path.join(ctx["out_dir"], "dense.npy")
    ckpt.save_npy(out, np.array([touched], dtype=np.int64))
    return {"metrics": {"requested_bytes": total, "touched_bytes": touched},
            "alloc_bytes": total, "outputs": ["dense.npy"], "note": "dense"}


def make_store_plan(run_dir, total_neurons, block_size=250_000, seed=600, infer=True):
    stages = []
    n_blocks = (total_neurons + block_size - 1) // block_size
    for b in range(n_blocks):
        start = b * block_size
        count = min(block_size, total_neurons - start)
        stages.append({
            "id": f"build_{b:03d}", "label": f"bloc specialistes {b+1}/{n_blocks}",
            "module": "pulse_essaim.bricks.b6_specialists", "func": "build_block",
            "args": {"start_id": start, "count": count, "seed": seed + b},
            "inputs": {}, "outputs": ["block.bin"], "free_inputs": False,
        })
    if infer:
        for b in range(n_blocks):
            inputs = {"block": f"ckpt/build_{b:03d}/block.bin"}
            stages.append({
                "id": f"infer_{b:03d}", "label": f"inference bloc {b+1}/{n_blocks}",
                "module": "pulse_essaim.bricks.b6_specialists", "func": "infer_block",
                "args": {"seed": 9000 + b, "batch": 8, "sub": 32768},
                "inputs": inputs, "outputs": ["out.npz"], "free_inputs": False,
            })
    return {
        "name": f"b6_store_{total_neurons}", "run_dir": run_dir,
        "guard_bytes": 5_800_000_000, "stages": stages,
        "meta": {"total_neurons": total_neurons, "bytes_per_neuron": BYTES_PER_NEURON,
                 "expected_store_bytes": total_neurons * BYTES_PER_NEURON, "block_size": block_size},
    }


def make_dense_plan(run_dir, neurons=1_000_000, links=4096):
    return {
        "name": "b6_dense_interdit", "run_dir": run_dir, "guard_bytes": 5_800_000_000,
        "stages": [{
            "id": "dense_4096", "label": "specialiste dense 4096 liens",
            "module": "pulse_essaim.bricks.b6_specialists", "func": "naive_dense",
            "args": {"neurons": neurons, "links": links},
            "inputs": {}, "outputs": ["dense.npy"], "free_inputs": False,
        }],
        "meta": {"neurons": neurons, "links": links, "bytes": neurons * links * 4},
    }
