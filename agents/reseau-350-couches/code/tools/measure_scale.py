"""Measure the machine, then measure which N (neurons per layer) fits under 3 GB.

Every number printed here comes from a real allocation or a real timed loop.
No estimate is written into the report unless the command produced it.
"""
import gc
import json
import os
import time

import numpy as np

LAYERS = 350
DIM = 350
K_JOINT = 44          # joint output classes: 34 chars + 6 vowel buckets + 4 genres
POS_DIM = 8           # position in the neuronal space
GROWTH_RESERVE = 0.25  # spec: growth must remain possible above N


def meminfo() -> dict:
    out = {}
    with open("/proc/meminfo") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            out[key] = rest.strip()
    return out


def rss_kb() -> int:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    return 0


def hwm_kb() -> int:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    return 0


def footprint_bytes(n: int, cap: int) -> dict:
    """Byte cost of the whole network at initial size n with capacity cap."""
    reps = LAYERS * cap * DIM * 4          # neuron representations, the owner's 490 GB term
    out_w = LAYERS * cap * K_JOINT * 4     # per-neuron class weights
    pos = LAYERS * cap * POS_DIM * 4       # position in neuronal space
    hist = LAYERS * cap * 4 * 4            # contribution history, load, age, activation counts
    conn = LAYERS * cap * 8 * 4            # 8 stored communication partners
    active = LAYERS * n * DIM * 4
    total = reps + out_w + pos + hist + conn
    return {"reps": reps, "out_w": out_w, "pos": pos, "hist": hist, "conn": conn,
            "total": total, "active_reps": active}


def gb(x: int) -> float:
    return x / 1e9


def main() -> None:
    mi = meminfo()
    report = {
        "machine": {
            "memtotal_kb": int(mi["MemTotal"].split()[0]),
            "memavailable_kb": int(mi["MemAvailable"].split()[0]),
            "memfree_kb": int(mi["MemFree"].split()[0]),
            "swaptotal_kb": int(mi["SwapTotal"].split()[0]),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "layers": LAYERS,
            "dim_internal": DIM,
        },
        "owner_scale_calculation": {
            "neurons_requested": LAYERS * 1_000_000,
            "bytes_reps_only": LAYERS * 1_000_000 * DIM * 4,
            "gigabytes_reps_only": LAYERS * 1_000_000 * DIM * 4 / 1e9,
        },
    }
    print("MemTotal      kB:", report["machine"]["memtotal_kb"])
    print("MemAvailable  kB:", report["machine"]["memavailable_kb"])
    print("CPU count        :", report["machine"]["cpu_count"])
    print("owner scale    GB:", report["owner_scale_calculation"]["gigabytes_reps_only"])

    # --- candidate scan: real allocation, real RSS ---
    base = rss_kb()
    scan = []
    for n in (6144, 5120, 4608, 4096, 3584, 3072, 2560, 2048):
        cap = int(n * (1 + GROWTH_RESERVE))
        fp = footprint_bytes(n, cap)
        before = rss_kb()
        t0 = time.perf_counter()
        reps = np.empty((LAYERS, cap, DIM), dtype=np.float32)
        reps.fill(0.03125)                      # touch every page: real commitment
        out_w = np.empty((LAYERS, cap, K_JOINT), dtype=np.float32)
        out_w.fill(0.015625)
        pos = np.empty((LAYERS, cap, POS_DIM), dtype=np.float32)
        pos.fill(0.5)
        hist = np.empty((LAYERS, cap, 4), dtype=np.float32)
        hist.fill(0.125)
        conn = np.empty((LAYERS, cap, 8), dtype=np.int32)
        conn.fill(-1)
        alloc_s = time.perf_counter() - t0
        after = rss_kb()
        scan.append({
            "n": n, "cap": cap,
            "footprint_gb": round(gb(fp["total"]), 3),
            "reps_gb": round(gb(fp["reps"]), 3),
            "rss_delta_gb": round((after - before) / 1e6, 3),
            "alloc_seconds": round(alloc_s, 2),
            "fits_3gb": bool(fp["total"] <= 3e9),
        })
        print(f"N={n:5d} cap={cap:5d} footprint={gb(fp['total']):6.3f} GB "
              f"rss_delta={(after - before) / 1e6:6.3f} GB fits3GB={fp['total'] <= 3e9} alloc={alloc_s:.2f}s")
        del reps, out_w, pos, hist, conn
        gc.collect()
    report["candidate_scan"] = scan

    # --- pick the largest N whose whole footprint (with growth reserve) fits 3 GB ---
    ok = [c for c in scan if c["fits_3gb"]]
    chosen = max(ok, key=lambda c: c["n"])
    n = chosen["n"]
    cap = chosen["cap"]
    report["chosen"] = chosen
    print("CHOSEN N =", n, "capacity =", cap, "total neurons =", n * LAYERS,
          "footprint GB =", chosen["footprint_gb"])

    # --- timing of one real layer-cycle at that N ---
    rng = np.random.default_rng(7)
    reps = np.empty((LAYERS, cap, DIM), dtype=np.float32)
    reps.fill(0.0)
    out_w = rng.standard_normal((LAYERS, cap, K_JOINT), dtype=np.float32) * 0.02
    b = np.zeros((LAYERS, K_JOINT), dtype=np.float32)
    B = 16
    X = rng.standard_normal((B, DIM), dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)

    def one_cycle(layer_idx: int) -> None:
        W = reps[layer_idx, :n]
        O = out_w[layer_idx, :n]
        z = X @ W.T
        a = np.maximum(z, 0.0)
        logits = a @ O + b[layer_idx]
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        dl = p
        dl[np.arange(B), p.argmax(1)] -= 1.0
        dl /= B
        dO = a.T @ dl
        da = dl @ O.T
        dz = da * (z > 0)
        dW = dz.T @ X
        np.add(reps[layer_idx, :n], -0.001 * dW, out=reps[layer_idx, :n])
        np.add(O, -0.001 * dO, out=O)

    one_cycle(0)  # warm up
    reps[0, :, :] = 0.0
    t0 = time.perf_counter()
    R = 20
    for i in range(R):
        one_cycle(i)
    per_layer_cycle = (time.perf_counter() - t0) / R
    total_cycles = LAYERS * 30
    report["timing"] = {
        "seconds_per_layer_cycle": round(per_layer_cycle, 5),
        "phase1_layer_cycles": total_cycles,
        "phase1_seconds_projected": round(per_layer_cycle * total_cycles, 1),
        "batch": B,
    }
    print(f"one layer-cycle = {per_layer_cycle * 1000:.2f} ms ; "
          f"350x30 = {total_cycles} layer-cycles -> {per_layer_cycle * total_cycles:.1f} s")
    report["machine"]["rss_after_allocation_kb"] = rss_kb()
    report["machine"]["vmhwm_kb"] = hwm_kb()
    print("VmHWM kB:", hwm_kb())

    os.makedirs("reports", exist_ok=True)
    with open("reports/scale_measurement.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print("written reports/scale_measurement.json")


if __name__ == "__main__":
    main()
