"""R4 stages executed by the pulse_essaim step engine (one worker process per stage).

Stages:
  teacher_init, teacher_train_*, cache_build_*, cache_merge,
  student_init, student_train_*, student_eval, student_export, guard_alloc.

Cache generation, evaluation reduction and export use the paquets-calcul
PacketEngine: big packets, ordered additions, disk guard, memory governor.
"""
import json
import math
import os
import shutil
import struct
import time

import numpy as np
import torch

import r4lib as R
from paquets.engine import PacketEngine, EngineConfig
from pulse_essaim import ckpt


def _vocab(data_dir):
    return R.load_vocab(os.path.join(data_dir, "vocab.json"))


def _metrics_out(out_dir, name, obj):
    ckpt.save_json(os.path.join(out_dir, name), obj)
    return os.path.getsize(os.path.join(out_dir, name))


def teacher_init(ctx):
    a = ctx["args"]
    vocab = _vocab(a["data_dir"])
    cfg = a.get("cfg") or dict(R.TEACHER_CFG)
    st = R.init_state(cfg, vocab, seed=int(a.get("seed", 0)),
                      lr=float(a.get("lr", 8e-4)),
                      total_steps=int(a.get("total_steps", 12)),
                      threads=int(a.get("threads", 1)))
    path = os.path.join(ctx["out_dir"], "state.pt")
    sz = R.save_state(path, st)
    return {
        "metrics": {"params": int(sum(p.numel() for p in st["model"].parameters())),
                    "total_steps": int(st["total_steps"]),
                    "cfg": st["cfg"], "seed": int(a.get("seed", 0))},
        "alloc_bytes": R.param_bytes(st["model"]),
        "note": f"state {sz} bytes",
    }


def teacher_train(ctx):
    a = ctx["args"]
    vocab = _vocab(a["data_dir"])
    stoi = R.stoi_from(vocab)
    st = R.load_state(ctx["inputs"]["state"], vocab,
                      threads=int(a.get("threads", 1)))
    train_file = a.get("train_file") or os.path.join(a["data_dir"], "train.txt")
    arr = R.load_ids(train_file, stoi)
    t0 = time.time()
    met = R.train_block(st, arr, None, n_steps=int(a["steps"]),
                        ctx=st["cfg"]["ctx"], batch=int(a.get("batch", 32)))
    met["compute_s"] = time.time() - t0
    path = os.path.join(ctx["out_dir"], "state.pt")
    sz = R.save_state(path, st)
    return {
        "metrics": met,
        "alloc_bytes": R.param_bytes(st["model"]),
        "note": f"state {sz} bytes",
    }


def cache_build(ctx):
    """Build one cache chunk through PacketEngine (one unit = win_batch windows)."""
    a = ctx["args"]
    vocab = _vocab(a["data_dir"])
    stoi = R.stoi_from(vocab)
    st = R.load_state(ctx["inputs"]["teacher"], vocab,
                      threads=int(a.get("threads", 1)))
    model = st["model"].eval()
    train_file = a.get("train_file") or os.path.join(a["data_dir"], "train.txt")
    arr = R.load_ids(train_file, stoi)
    stride = int(a.get("stride", R.STRIDE))
    win_batch = int(a.get("win_batch", R.WIN_BATCH))
    rows = int(a.get("rows", 8192))
    arr_p = R.pad_train_ids(arr, stride, stoi["\n"])
    V = len(vocab)
    g_lo, g_hi = int(a["group_lo"]), int(a["group_hi"])
    group_bytes = R.cache_group_nbytes(V, stride, win_batch)
    workdir = os.path.join(ctx["out_dir"], "packets")
    if os.path.exists(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir, exist_ok=True)
    cfg = EngineConfig(measured_cap_bytes=int(a.get("measured_cap_bytes", 6_210_000_000)),
                       safety_fraction=float(a.get("safety_fraction", 0.80)),
                       disk_reserve_bytes=int(a.get("disk_reserve_bytes", 64 * 1024 * 1024)))
    if a.get("packet_max_units") is not None:
        cfg.max_packet_units = int(a["packet_max_units"])
    if a.get("disk_quota_bytes") is not None:
        cfg.disk_quota_bytes = int(a["disk_quota_bytes"])
        cfg.disk_reserve_bytes = int(a.get("disk_reserve_bytes", 0))
    out_raw = os.path.join(ctx["out_dir"], "chunk.raw")
    t0 = time.time()
    eng = PacketEngine(workdir, cfg)
    try:
        res = eng.run(
            "cache",
            range(g_lo, g_hi),
            lambda units: R.cache_compute_units(model, arr_p, units, stride,
                                                win_batch, vocab_size=V, rows=rows),
            bytes_per_unit=int(a.get("bytes_per_unit", 8_000_000)),
            destination=out_raw,
            keep_parts=bool(a.get("keep_parts", False)),
            disk_bytes_per_unit=group_bytes,
        )
    finally:
        eng.close()
    wall = time.time() - t0
    meta = {
        "sha256": R.sha256_file(out_raw),
        "output_sha256": res.output_sha256,
        "bytes": os.path.getsize(out_raw),
        "rows": (g_hi - g_lo) * stride * win_batch,
        "groups": g_hi - g_lo,
        "group_bytes": group_bytes,
        "packets": res.packets,
        "max_packet_units": res.max_packet_units,
        "min_packet_units": res.min_packet_units,
        "disk_guard_enabled": res.disk_guard_enabled,
        "disk_bytes_per_unit": res.disk_bytes_per_unit,
        "disk_available_start": res.disk_checked_available_start,
        "disk_peak_bytes": res.disk_peak_bytes,
        "output_bytes": res.disk_output_bytes,
        "rss_start": res.rss_start,
        "rss_peak_sampled": res.rss_peak_sampled,
        "vmhwm": res.vmhwm,
        "partial_files": res.part_files_written,
        "pending_final": res.pending_final,
        "wall_s": wall,
        "group_lo": g_lo,
        "group_hi": g_hi,
    }
    _metrics_out(ctx["out_dir"], "chunk.json", meta)
    return {
        "metrics": {k: meta[k] for k in (
            "rows", "groups", "bytes", "packets", "max_packet_units",
            "min_packet_units", "disk_guard_enabled", "disk_bytes_per_unit",
            "output_sha256", "pending_final", "wall_s")},
        "alloc_bytes": int(res.disk_output_bytes),
        "note": f"packets={res.packets} max_units={res.max_packet_units}",
    }


def cache_merge(ctx):
    a = ctx["args"]
    rows = int(a["rows"])
    vocab_size = int(a["vocab_size"])
    chunk_paths = list(ctx["inputs"].values())
    out_npy = os.path.join(ctx["out_dir"], "cache.npy")
    nbytes = R.write_cache_from_chunks(chunk_paths, out_npy, rows, vocab_size)
    meta = {"sha256": R.sha256_file(out_npy), "rows": rows, "dim": vocab_size,
            "dtype": "float16", "bytes": nbytes, "chunks": len(chunk_paths),
            "chunk_bytes": [os.path.getsize(p) for p in chunk_paths]}
    _metrics_out(ctx["out_dir"], "cache.json", meta)
    return {"metrics": meta, "alloc_bytes": 0}


def student_init(ctx):
    a = ctx["args"]
    vocab = _vocab(a["data_dir"])
    cfg = a.get("cfg") or dict(R.STUDENT_CFG)
    st = R.init_state(cfg, vocab, seed=int(a.get("seed", 0)),
                      lr=float(a.get("lr", 3e-3)),
                      total_steps=int(a.get("total_steps", 120)),
                      threads=int(a.get("threads", 1)))
    path = os.path.join(ctx["out_dir"], "state.pt")
    sz = R.save_state(path, st)
    return {
        "metrics": {"params": int(sum(p.numel() for p in st["model"].parameters())),
                    "total_steps": int(st["total_steps"]), "cfg": st["cfg"],
                    "seed": int(a.get("seed", 0))},
        "alloc_bytes": R.param_bytes(st["model"]),
        "note": f"state {sz} bytes",
    }


def student_train(ctx):
    a = ctx["args"]
    vocab = _vocab(a["data_dir"])
    stoi = R.stoi_from(vocab)
    st = R.load_state(ctx["inputs"]["state"], vocab,
                      threads=int(a.get("threads", 1)))
    train_file = a.get("train_file") or os.path.join(a["data_dir"], "train.txt")
    arr = R.load_ids(train_file, stoi)
    cache_path = ctx["inputs"]["cache"]
    if a.get("cache_full_float32", False):
        cache = np.load(cache_path).astype(np.float32)
        cache_mode = "full_float32"
    else:
        cache = np.load(cache_path, mmap_mode="r")
        cache_mode = "memmap_fp16"
    t0 = time.time()
    met = R.train_block(st, arr, cache, n_steps=int(a["steps"]),
                        ctx=st["cfg"]["ctx"], batch=int(a.get("batch", 32)),
                        temp=float(a.get("temp", 1.0)),
                        lam=float(a.get("lam", 1.0)))
    met["compute_s"] = time.time() - t0
    path = os.path.join(ctx["out_dir"], "state.pt")
    sz = R.save_state(path, st)
    return {
        "metrics": met,
        "alloc_bytes": R.param_bytes(st["model"]),
        "note": f"cache {cache_mode} {os.path.getsize(cache_path)} bytes; state {sz} bytes",
    }


def student_eval(ctx):
    """Evaluate on val.txt with PacketEngine ordered reduction."""
    a = ctx["args"]
    vocab = _vocab(a["data_dir"])
    stoi = R.stoi_from(vocab)
    st = R.load_state(ctx["inputs"]["state"], vocab,
                      threads=int(a.get("threads", 1)))
    model = st["model"]
    val = R.load_ids(os.path.join(a["data_dir"], "val.txt"), stoi)
    ctx_len = int(st["cfg"]["ctx"])
    batch = int(a.get("batch", 64))
    batches = R.eval_batches(len(val), ctx_len, batch)
    workdir = os.path.join(ctx["out_dir"], "packets")
    if os.path.exists(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir, exist_ok=True)
    cfg = EngineConfig(measured_cap_bytes=int(a.get("measured_cap_bytes", 6_210_000_000)),
                       safety_fraction=float(a.get("safety_fraction", 0.80)),
                       disk_reserve_bytes=int(a.get("disk_reserve_bytes", 0)))
    if a.get("packet_max_units") is not None:
        cfg.max_packet_units = int(a["packet_max_units"])
    model.eval()

    def compute(units):
        out = bytearray()
        for idx in units:
            aa, bb = R.eval_batch_values(model, val, ctx_len, batches[int(idx)])
            out += R.pack_eval_record(aa, bb)
        return bytes(out)

    t0 = time.time()
    eng = PacketEngine(workdir, cfg)
    try:
        res = eng.run("eval", range(0, len(batches)), compute,
                      bytes_per_unit=int(a.get("bytes_per_unit", 100_000)),
                      destination=os.path.join(ctx["out_dir"], "sum.bin"),
                      keep_parts=True,
                      disk_bytes_per_unit=16)
        total_a, total_n = eng.ordered_reduce(
            (0.0, 0),
            lambda acc, chunk: R.unpack_eval_chunk(chunk, acc[0], acc[1]))
    finally:
        eng.close()
    bpc = R.bpc_from_totals(total_a, total_n)
    wall = time.time() - t0
    meta = {
        "bpc": bpc, "nats_sum": total_a, "tokens": total_n, "batches": len(batches),
        "packets": res.packets, "max_packet_units": res.max_packet_units,
        "ordered_reduction": "parts read in id order, each value added sequentially",
        "wall_s": wall,
    }
    _metrics_out(ctx["out_dir"], "eval.json", meta)
    return {"metrics": meta, "alloc_bytes": 0,
            "note": f"ordered_reduce over {res.packets} packet(s)"}


def student_export(ctx):
    """Export model weights as a raw binary file through PacketEngine."""
    a = ctx["args"]
    vocab = _vocab(a["data_dir"])
    st = R.load_state(ctx["inputs"]["state"], vocab,
                      threads=int(a.get("threads", 1)))
    model = st["model"]
    sd = model.state_dict()
    names = list(sd.keys())
    out_bin = os.path.join(ctx["out_dir"], "model.bin")
    workdir = os.path.join(ctx["out_dir"], "packets")
    if os.path.exists(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir, exist_ok=True)
    cfg = EngineConfig(measured_cap_bytes=int(a.get("measured_cap_bytes", 6_210_000_000)),
                       safety_fraction=float(a.get("safety_fraction", 0.80)),
                       disk_reserve_bytes=int(a.get("disk_reserve_bytes", 0)))
    if a.get("packet_max_units") is not None:
        cfg.max_packet_units = int(a["packet_max_units"])

    def compute(units):
        out = bytearray()
        for idx in units:
            out += R.tensor_raw_bytes(sd[names[int(idx)]])
        return bytes(out)

    max_tensor = max(t.numel() * t.element_size() for t in sd.values())
    t0 = time.time()
    eng = PacketEngine(workdir, cfg)
    try:
        res = eng.run("export", range(0, len(names)), compute,
                      bytes_per_unit=int(a.get("bytes_per_unit", 1_000_000)),
                      destination=out_bin, keep_parts=False,
                      disk_bytes_per_unit=max_tensor)
    finally:
        eng.close()
    wall = time.time() - t0
    index, sha, nbytes = R.build_export_index(sd, out_bin)
    ckpt.save_json(os.path.join(ctx["out_dir"], "index.json"), index)
    meta = {
        "sha256": sha, "output_sha256": res.output_sha256, "bytes": nbytes,
        "tensor_count": int(index["tensor_count"]), "packets": res.packets,
        "max_packet_units": res.max_packet_units,
        "min_packet_units": res.min_packet_units,
        "disk_guard_enabled": res.disk_guard_enabled,
        "disk_bytes_per_unit": res.disk_bytes_per_unit,
        "wall_s": wall,
    }
    _metrics_out(ctx["out_dir"], "export.json", meta)
    return {"metrics": meta, "alloc_bytes": int(res.disk_output_bytes),
            "note": f"packets={res.packets} tensors={len(names)}"}


def guard_alloc(ctx):
    """Controlled allocation to check the 5.80 GB guard stops before the kernel OOM."""
    a = ctx["args"]
    target = int(a.get("target_bytes", 6_400_000_000))
    chunk = int(a.get("chunk_bytes", 64 * 1024 * 1024))
    sleep_s = float(a.get("sleep_s", 0.002))
    held = []
    while True:
        arr = np.ones(chunk // 8, dtype=np.float64)
        arr[::4096] = 2.0
        held.append(arr)
        used = len(held) * chunk
        if used >= target:
            break
        time.sleep(sleep_s)
    return {"metrics": {"target_bytes": target, "allocated_bytes": used,
                        "chunks": len(held)},
            "alloc_bytes": used, "note": "should have been stopped by the guard"}
