"""Expériences réelles pulse-essaim: workers isolés, suite complète, synthèse."""

from __future__ import annotations

import argparse
import array
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bricks
import kernels
import resources as res
from engine import (
    DEFAULT_MEASURED_CAP_BYTES,
    DiskLimitExceeded,
    EngineConfig,
    PacketEngine,
    cleanup_workdir,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"
VERIFY = RESULTS / "verify"
WORK = RESULTS / "work"
SCALES = [1, 2, 4, 8]
THREADS_DEFAULT = min(4, os.cpu_count() or 1)
SAFETY = 0.80
QUEUE_N = 120_000
QUEUE_CAP_BYTES = 96_000_000
QUEUE_BPU = 1024
QUEUE_TEXT_BODY = "pulse-essaim-queue-" + ("0123456789abcdef" * 8)


def _write_json(path: str | Path, obj: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _write_bytes_atomic(path: str | Path, data: bytes) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, p)


def _file_sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ============================ workers isolés ============================
def worker_direct(args: argparse.Namespace) -> dict[str, Any]:
    kernels.lib().pe_set_threads(args.threads)
    specs = bricks.build_specs()
    spec = specs[args.brick]
    units = spec.base_units
    rss0 = res.current_rss_bytes()
    mem0 = res.mem_available_bytes()
    sampler = res.ResourceSampler(interval_s=0.005)
    sampler.start()
    t0 = time.monotonic()
    out = bricks.run_direct(spec)
    time_s = time.monotonic() - t0
    sampler.stop()
    if args.result_file:
        _write_bytes_atomic(args.result_file, out)
    sha = hashlib.sha256(out).hexdigest()
    vmhwm = res.peak_rss_bytes()
    return {
        "brick": args.brick,
        "label": spec.label,
        "scale": 1,
        "mode": "direct",
        "exit_code": 0,
        "units_total": units,
        "unit_name": spec.unit_name,
        "packets": 1,
        "packet_sizes": [units],
        "packet_units": [units],
        "time_s": time_s,
        "compute_s": time_s,
        "throughput_units_s": units / time_s if time_s > 0 else 0.0,
        "rss_start": rss0,
        "rss_peak_sampled": max(sampler.rss_peak, rss0),
        "vmhwm": vmhwm,
        "mem_available_start": mem0,
        "mem_available_min": sampler.mem_available_min,
        "output_bytes": len(out),
        "output_sha256": sha,
        "threads": args.threads,
        "result_file": args.result_file,
    }


def _read_parts_bytes(engine: PacketEngine, limit: int | None = None) -> bytes:
    buf = bytearray()
    for chunk in engine.iter_parts():
        buf += chunk
        if limit is not None and len(buf) >= limit:
            return bytes(buf[:limit])
    return bytes(buf)


def _packet_extras(brick: str, engine: PacketEngine, res_obj: dict[str, Any], result_file: str | None, scale: int) -> dict[str, Any]:
    extras: dict[str, Any] = {}
    if brick == "cle":
        data = _read_parts_bytes(engine)
        extras["key_matches"] = int(sum(data))
        extras["key_match_index"] = int(data.find(1)) if 1 in data else -1
        if scale == 1:
            wrong = kernels.key(0, min(res_obj["units_total"], bricks.SPECIALISTS_1X), "A7§1§13§".encode("utf-8"))
            extras["wrong_key_matches"] = int(sum(wrong))
        extras["key_text"] = bricks.KEY_TEXT
    elif brick == "specialistes":
        head = _read_parts_bytes(engine, bricks.RECORD_BYTES)
        extras["record_struct_bytes"] = struct.calcsize("<HHH8i4f16s29s")
        if len(head) >= bricks.RECORD_BYTES:
            rec = struct.unpack("<HHH8i4f16s29s", head[:bricks.RECORD_BYTES])
            extras["first_record_header"] = {"layer": rec[0], "group": rec[1], "slot": rec[2]}
            extras["first_record_bytes"] = len(head[:bricks.RECORD_BYTES])
    elif brick == "generation":
        data = _read_parts_bytes(engine)
        texts = [t.decode("utf-8", errors="replace") for t in data.split(b"\x00") if t]
        extras["sample_texts"] = texts[:3]
    elif brick == "bpe" and scale == 1:
        data = _read_parts_bytes(engine)
        model, _meta, corpus, _pieces = bricks.load_bpe()
        n = len(data) // 2
        ids = list(struct.unpack(f"<{n}H", data[: n * 2]))
        extras["roundtrip_ok"] = model.decode_text(ids) == corpus
    return extras


def worker_packet(args: argparse.Namespace) -> dict[str, Any]:
    L = kernels.lib()
    L.pe_set_threads(args.threads)
    specs = bricks.build_specs()
    spec = specs[args.brick]
    scale = int(args.scale)
    units = spec.make_units(scale)
    expected_units = spec.base_units * scale
    fixed = args.fixed_overhead
    pad = args.safety_pad
    if args.cap_bytes is not None and fixed is None:
        fixed = max(4096, min(65536, int(args.cap_bytes * 0.02)))
        pad = fixed
    if args.cap_bytes is not None:
        # Plafond de travail réduit pour les tests d'invariance: le moteur
        # ajoute le RSS de base mesuré après mise en file.
        effective_cap = int(args.cap_bytes)
        cap_relative = True
    else:
        effective_cap = None  # plafond dynamique calcule par le moteur
        cap_relative = False
    cfg = EngineConfig(
        measured_cap_bytes=effective_cap,
        safety_fraction=SAFETY,
        cap_is_relative=cap_relative,
        fixed_overhead_bytes=int(fixed) if fixed is not None else 64 * 1024 * 1024,
        safety_pad_bytes=int(pad) if pad is not None else 64 * 1024 * 1024,
        max_wait_cycles=args.max_wait_cycles,
        max_packet_units=args.max_packet_units,
    )
    workdir = args.workdir
    cleanup_workdir(workdir)
    engine = PacketEngine(workdir, cfg)
    rss_start = res.current_rss_bytes()
    mem_start = res.mem_available_bytes()
    res_obj = engine.run(
        name=args.brick,
        units=units,
        compute=spec.compute,
        bytes_per_unit=spec.bpu,
        destination=args.result_file,
        keep_parts=True,
        disk_bytes_per_unit=max(1, int(math.ceil(spec.result_bytes_per_unit))),
    )
    # Hachage streaming des parties si pas de fusion demandée.
    if not args.result_file:
        h = hashlib.sha256()
        for chunk in engine.iter_parts():
            h.update(chunk)
        res_obj.output_sha256 = h.hexdigest()
    if res_obj.units_total != expected_units:
        raise RuntimeError(f"unités inattendues: {res_obj.units_total} != {expected_units}")
    extras = _packet_extras(args.brick, engine, res_obj.to_dict(), args.result_file, scale)
    pending_final_db = engine.pending_units()
    parts_on_disk = engine.part_count()
    part_files_on_disk = engine.part_file_count()
    engine.close()
    vmhwm = res.peak_rss_bytes()
    cleanup_workdir(workdir)
    out = res_obj.to_dict()
    out.update(
        {
            "brick": args.brick,
            "label": spec.label,
            "scale": scale,
            "mode": "packet",
            "exit_code": 0,
            "time_s": res_obj.total_s,
            "packet_units": [e["units"] for e in res_obj.events],
            "unit_name": spec.unit_name,
            "units_total": expected_units,
            "rss_start": rss_start,
            "mem_available_start": mem_start,
            "vmhwm": vmhwm,
            "pending_final_db": pending_final_db,
            "parts_on_disk": parts_on_disk,
            "part_files_on_disk": part_files_on_disk,
            "threads": args.threads,
            "cap_override": args.cap_bytes,
            "cap_is_relative": cfg.cap_is_relative,
            "forced_max_packet_units": args.max_packet_units,
            "fixed_overhead": cfg.fixed_overhead_bytes,
            "safety_pad": cfg.safety_pad_bytes,
            "extras": extras,
        }
    )
    return out


# ============================ stress file d'attente ============================
def _queue_unit_text(i: int) -> str:
    return f"unité-{i:06d}-{QUEUE_TEXT_BODY}"


def _queue_units_gen():
    for i in range(QUEUE_N):
        yield _queue_unit_text(i)


def _queue_compute(units: list[str]) -> bytes:
    out = bytearray()
    for u in units:
        out += hashlib.sha256(u.encode("utf-8")).digest()
    return bytes(out)


def stress_direct(args: argparse.Namespace) -> dict[str, Any]:
    kernels.lib().pe_set_threads(args.threads)
    rss0 = res.current_rss_bytes()
    mem0 = res.mem_available_bytes()
    sampler = res.ResourceSampler(interval_s=0.005)
    sampler.start()
    t0 = time.monotonic()
    units = [_queue_unit_text(i) for i in range(QUEUE_N)]
    out = _queue_compute(units)
    time_s = time.monotonic() - t0
    sampler.stop()
    if args.result_file:
        _write_bytes_atomic(args.result_file, out)
    return {
        "test": "file_attente_generique",
        "mode": "direct",
        "exit_code": 0,
        "units_total": QUEUE_N,
        "unit_name": "unités texte génériques",
        "packets": 1,
        "time_s": time_s,
        "throughput_units_s": QUEUE_N / time_s if time_s > 0 else 0.0,
        "rss_start": rss0,
        "rss_peak_sampled": sampler.rss_peak,
        "vmhwm": res.peak_rss_bytes(),
        "mem_available_start": mem0,
        "mem_available_min": sampler.mem_available_min,
        "output_bytes": len(out),
        "output_sha256": hashlib.sha256(out).hexdigest(),
        "result_file": args.result_file,
    }


def stress_packet(args: argparse.Namespace) -> dict[str, Any]:
    kernels.lib().pe_set_threads(args.threads)
    workdir = args.workdir
    cleanup_workdir(workdir)
    cfg = EngineConfig(
        measured_cap_bytes=QUEUE_CAP_BYTES,
        safety_fraction=SAFETY,
        fixed_overhead_bytes=4 * 1024 * 1024,
        safety_pad_bytes=4 * 1024 * 1024,
        payload_chunk_bytes=2 * 1024 * 1024,
        max_wait_cycles=20,
    )
    engine = PacketEngine(workdir, cfg)
    rss_start = res.current_rss_bytes()
    mem_start = res.mem_available_bytes()
    res_obj = engine.run(
        name="file_attente_generique",
        units=_queue_units_gen(),
        compute=_queue_compute,
        bytes_per_unit=QUEUE_BPU,
        destination=args.result_file,
        keep_parts=True,
        disk_bytes_per_unit=32,
    )
    events = res_obj.events
    pending_after = [e["pending_units_after"] for e in events]
    out = res_obj.to_dict()
    out.update(
        {
            "test": "file_attente_generique",
            "mode": "packet",
            "exit_code": 0,
            "unit_name": "unités texte génériques",
            "rss_start": rss_start,
            "mem_available_start": mem_start,
            "vmhwm": res.peak_rss_bytes(),
            "max_pending_units_on_disk": max(pending_after) if pending_after else 0,
            "first_pending_after_first_packet": pending_after[0] if pending_after else 0,
            "all_finished": res_obj.pending_final == 0 and engine.pending_units() == 0,
            "pending_final_db": engine.pending_units(),
            "part_files_on_disk": engine.part_file_count(),
            "workdir_after_run_bytes": res.directory_size(workdir),
            "result_file": args.result_file,
        }
    )
    engine.close()
    cleanup_workdir(workdir)
    return out


# ============================ orchestration ============================
def _run_worker(cli_args: list[str], metrics_path: Path, label: str, log) -> dict[str, Any]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(THREADS_DEFAULT)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, str(Path(__file__).resolve()), *cli_args]
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    wall = time.monotonic() - t0
    log.write(f"[{label}] rc={p.returncode} wall={wall:.2f}s metrics={metrics_path.name}\n")
    if p.returncode != 0:
        log.write("STDOUT:\n" + p.stdout[-4000:] + "\nSTDERR:\n" + p.stderr[-4000:] + "\n")
        log.flush()
        return {
            "exit_code": p.returncode,
            "error_stdout": p.stdout[-4000:],
            "error_stderr": p.stderr[-4000:],
            "wall_s": wall,
        }
    log.flush()
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _float_max_abs_diff(path_a: Path, path_b: Path) -> float | None:
    try:
        a = array.array("f")
        b = array.array("f")
        a.frombytes(path_a.read_bytes())
        b.frombytes(path_b.read_bytes())
    except Exception:
        return None
    if len(a) != len(b):
        return None
    if sys.byteorder != "little":
        a.byteswap()
        b.byteswap()
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def _compare_files(brick: str, path_a: Path, path_b: Path, float_output: bool) -> dict[str, Any]:
    exists = path_a.exists() and path_b.exists()
    if not exists:
        return {"equal": False, "sha_a": "", "sha_b": "", "max_abs_diff": None, "reason": "fichier manquant"}
    sha_a = _file_sha(path_a)
    sha_b = _file_sha(path_b)
    equal = sha_a == sha_b
    if equal:
        diff: float | None = 0.0
    elif float_output:
        diff = _float_max_abs_diff(path_a, path_b)
    else:
        diff = None
    return {"equal": equal, "sha_a": sha_a, "sha_b": sha_b, "max_abs_diff": diff}


def _mb(x: float | int | None) -> float:
    return round((x or 0) / 1e6, 3)


def _governor_probe(log) -> dict[str, Any]:
    """Sonde exécutée de la politique de paquet: RAM disponible -> taille max."""
    cfg = EngineConfig()
    work = str(WORK / "governor_probe")
    cleanup_workdir(work)
    e = PacketEngine(work, cfg)
    cases = []
    for gb in (7.0, 4.0, 2.5, 1.2):
        avail = int(gb * 1e9)
        n, info = e.choose_packet_units(10**9, 2080, 30_000_000, avail, 0.0)
        cases.append({"mem_available_Go": gb, "fit_units": n, "info": info})
    e.close()
    cleanup_workdir(work)
    log.write(f"[sonde_gouverneur] {[(c['mem_available_Go'], c['fit_units']) for c in cases]}\n")
    log.flush()
    return {"cap_bytes": cfg.measured_cap_bytes, "safety_fraction": cfg.safety_fraction, "guard_basis": res.guard_basis(), "est_bpu": 2080, "rss_now": 30_000_000, "cases": cases}


def _resilience_tests(log) -> dict[str, Any]:
    """Tests légers: reprise après arrêt brutal et réessai sur MemoryError."""
    cfg = EngineConfig(max_packet_units=2, sampler_interval_s=0.001)

    # --- 1. Arrêt brutal après le paquet 1, puis redémarrage dans le même dossier ---
    crash_dir = WORK / "resilience_crash"
    cleanup_workdir(str(crash_dir))
    engine = PacketEngine(str(crash_dir), cfg)
    calls = [0]

    def crash_compute(units):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("arrêt simulé après le paquet 1")
        return bytes(units)

    crashed = False
    try:
        engine.run("crash", range(0, 4), crash_compute, bytes_per_unit=8, log_events=False)
    except RuntimeError:
        crashed = True
    pending_after_crash = engine.pending_units()
    parts_after_crash = engine.part_count()
    parts_dir = crash_dir / "parts"
    paths_before = sorted(parts_dir.glob("part-*.bin"))
    bytes_before = {p.name: p.read_bytes() for p in paths_before}
    engine.close()

    engine2 = PacketEngine(str(crash_dir), cfg)
    resumed = engine2.run(
        "crash-reprise", [], lambda units: bytes(units), bytes_per_unit=8,
        destination=str(crash_dir / "merged.bin"), log_events=False,
    )
    merged = (crash_dir / "merged.bin").read_bytes()
    paths_after = sorted(parts_dir.glob("part-*.bin"))
    old_intact = all((parts_dir / name).exists() and (parts_dir / name).read_bytes() == data for name, data in bytes_before.items())
    crash_ok = bool(
        crashed and pending_after_crash == 2 and parts_after_crash == 1
        and resumed.packets == 1 and resumed.pending_final == 0
        and engine2.part_count() == 2 and merged == bytes(range(4))
        and old_intact and len(paths_after) == 2
    )
    resumed_parts = list(resumed.part_files_written)
    engine2.close()
    cleanup_workdir(str(crash_dir))

    # --- 2. MemoryError injectée: le paquet est réduit et réessayé sans perte ---
    oom_dir = WORK / "resilience_oom"
    cleanup_workdir(str(oom_dir))
    engine3 = PacketEngine(str(oom_dir), EngineConfig(max_packet_units=4, sampler_interval_s=0.001))
    failed_once = [False]

    def oom_compute(units):
        if len(units) > 1 and not failed_once[0]:
            failed_once[0] = True
            raise MemoryError("injection de test")
        return bytes(units)

    oom_run = engine3.run(
        "oom-injection", range(0, 4), oom_compute, bytes_per_unit=8,
        destination=str(oom_dir / "merged.bin"), log_events=False,
    )
    oom_merged = (oom_dir / "merged.bin").read_bytes()
    oom_ok = bool(
        oom_merged == bytes(range(4)) and oom_run.oom_retries == 1
        and oom_run.pending_final == 0 and oom_run.packets == 2
    )
    engine3.close()
    cleanup_workdir(str(oom_dir))

    # --- 3. Réduction flottante ordonnée (a): l'ordre exact est conservé ---
    terms = [1.0] + [1e-16] * 1024  # 1025 termes, groupes de 4
    group_size = 4
    direct_acc = 0.0
    for x in terms:
        direct_acc += x
    naive_acc = 0.0
    for g in range(0, len(terms), group_size):
        local = 0.0
        for x in terms[g:g + group_size]:
            local += x
        naive_acc += local
    red_dir = WORK / "resilience_reduction"
    cleanup_workdir(str(red_dir))
    engine4 = PacketEngine(str(red_dir), EngineConfig(max_packet_units=group_size, sampler_interval_s=0.001))

    def pack_term(units):
        return b"".join(struct.pack("<d", terms[i]) for i in units)

    red_run = engine4.run(
        "reduction-ordonnee", range(0, len(terms)), pack_term, bytes_per_unit=8,
        disk_bytes_per_unit=8, keep_parts=True, log_events=False,
    )

    def add_ordered(acc, chunk):
        for k in range(len(chunk) // 8):
            (x,) = struct.unpack_from("<d", chunk, k * 8)
            acc += x
        return acc

    ordered_acc = engine4.ordered_reduce(0.0, add_ordered)
    red_merged_path = red_dir / "merged.bin"
    red_merge_sha = engine4.merge_parts(str(red_merged_path))
    red_merge_sha_ok = red_merge_sha == hashlib.sha256(red_merged_path.read_bytes()).hexdigest()
    part_units = [int(row[0]) for row in engine4.conn.execute("SELECT n_units FROM parts ORDER BY id")]
    direct_bits = struct.pack("<d", direct_acc)
    ordered_bits = struct.pack("<d", ordered_acc)
    naive_bits = struct.pack("<d", naive_acc)
    reduction_ok = bool(
        ordered_bits == direct_bits and naive_bits != direct_bits
        and red_run.packets >= 2 and red_run.pending_final == 0
        and sum(part_units) == len(terms) and all(0 < u <= group_size for u in part_units)
        and red_merge_sha_ok
    )
    engine4.close()
    cleanup_workdir(str(red_dir))

    # --- 4. Petits paquets (b): 2000 paquets de lignes de 272 octets, un seul fichier ---
    n_small = 2000
    small_line_bytes = 272

    def small_compute(units):
        return b"".join(f"{i:0272d}".encode("ascii") for i in units)

    t0 = time.monotonic()
    direct_small = b"".join(f"{i:0272d}".encode("ascii") for i in range(n_small))
    direct_small_s = time.monotonic() - t0
    small_dir = WORK / "resilience_petits"
    cleanup_workdir(str(small_dir))
    engine5 = PacketEngine(
        str(small_dir),
        EngineConfig(max_packet_units=1, sampler_interval_s=0.001, part_rotate_bytes=64 * 1024 * 1024),
    )
    t0 = time.monotonic()
    small_run = engine5.run(
        "petits-paquets", range(0, n_small), small_compute, bytes_per_unit=small_line_bytes,
        destination=str(small_dir / "merged.bin"), log_events=False, disk_bytes_per_unit=small_line_bytes,
    )
    small_s = time.monotonic() - t0
    small_files = engine5.part_file_count()
    small_merged = (small_dir / "merged.bin").read_bytes()
    small_ok = bool(
        small_run.packets == n_small and small_files == 1
        and small_merged == direct_small and small_run.pending_final == 0
    )
    engine5.close()
    cleanup_workdir(str(small_dir))

    # --- 5. Garde-fou disque: 272 octets par ligne, 2000 lignes tiennent, 2001 refusée ---
    line_bytes = 272
    max_lines = 2000
    quota = max_lines * line_bytes  # 544 000 octets

    def line_compute(units):
        return b"".join(f"{i:0272d}".encode("ascii") for i in units)

    direct_lines = b"".join(f"{i:0272d}".encode("ascii") for i in range(max_lines))
    guard_dir = WORK / "resilience_disque_ok"
    cleanup_workdir(str(guard_dir))
    guard_cfg = EngineConfig(
        disk_quota_bytes=quota, disk_reserve_bytes=0, sampler_interval_s=0.001,
    )
    engine6 = PacketEngine(str(guard_dir), guard_cfg)
    t0 = time.monotonic()
    guard_run = engine6.run(
        "garde-fou-disque", range(0, max_lines), line_compute, bytes_per_unit=line_bytes,
        destination=str(guard_dir / "merged.bin"), log_events=False, disk_bytes_per_unit=line_bytes,
    )
    guard_time_s = time.monotonic() - t0
    guard_files = engine6.part_file_count()
    guard_merged = (guard_dir / "merged.bin").read_bytes()
    guard_pass_ok = bool(
        guard_run.packets == 1 and guard_files == 1 and guard_merged == direct_lines
        and guard_run.disk_output_bytes == quota and engine6._parts_bytes_on_disk == quota
    )
    engine6.close()
    cleanup_workdir(str(guard_dir))

    guard_dir2 = WORK / "resilience_disque_refus"
    cleanup_workdir(str(guard_dir2))
    engine7 = PacketEngine(str(guard_dir2), guard_cfg)
    disk_exc: DiskLimitExceeded | None = None
    try:
        engine7.run(
            "garde-fou-disque-refus", range(0, max_lines + 1), line_compute, bytes_per_unit=line_bytes,
            log_events=False, disk_bytes_per_unit=line_bytes,
        )
    except DiskLimitExceeded as exc:
        disk_exc = exc
    guard_pending_after_refusal = engine7.pending_units()
    guard_parts_after_refusal = engine7.part_count()
    engine7.close()
    cleanup_workdir(str(guard_dir2))
    guard_ok = bool(
        guard_pass_ok and disk_exc is not None
        and disk_exc.max_units == max_lines and disk_exc.required_bytes == (max_lines + 1) * line_bytes
        and disk_exc.available_bytes == quota and guard_pending_after_refusal == max_lines + 1
        and guard_parts_after_refusal == 0
    )

    out = {
        "crash_resume": {
            "ok": crash_ok,
            "crashed_as_expected": crashed,
            "pending_after_crash": pending_after_crash,
            "parts_after_crash": parts_after_crash,
            "resume_packets": resumed.packets,
            "total_parts_after_resume": len(paths_after),
            "old_part_intact": old_intact,
            "merged_hex": merged.hex(),
            "resumed_parts": resumed_parts,
        },
        "oom_injection": {
            "ok": oom_ok,
            "oom_retries": oom_run.oom_retries,
            "packets": oom_run.packets,
            "merged_hex": oom_merged.hex(),
            "pending_final": oom_run.pending_final,
        },
        "reduction_ordonnee": {
            "ok": reduction_ok,
            "terms": len(terms),
            "packets": red_run.packets,
            "part_units": part_units,
            "direct_hex": direct_bits.hex(),
            "ordered_hex": ordered_bits.hex(),
            "naive_grouped_hex": naive_bits.hex(),
        },
        "petits_paquets_regroupes": {
            "ok": small_ok,
            "units": n_small,
            "packets": small_run.packets,
            "part_files": small_files,
            "engine_s": round(small_s, 6),
            "direct_s": round(direct_small_s, 6),
            "engine_vs_direct": round(small_s / direct_small_s, 2) if direct_small_s > 0 else None,
            "bytes_per_part_file_limit": 64 * 1024 * 1024,
        },
        "garde_fou_disque": {
            "ok": guard_ok,
            "line_bytes": line_bytes,
            "lines_acceptees": max_lines,
            "quota_bytes": quota,
            "pass_packets": guard_run.packets,
            "pass_part_files": guard_files,
            "pass_time_s": round(guard_time_s, 6),
            "pass_bytes": guard_run.disk_output_bytes,
            "refus_lignes": max_lines + 1,
            "refus_max_lignes": disk_exc.max_units if disk_exc else None,
            "refus_requis_octets": disk_exc.required_bytes if disk_exc else None,
            "refus_disponible_octets": disk_exc.available_bytes if disk_exc else None,
            "refus_file_en_attente": guard_pending_after_refusal,
            "refus_message": str(disk_exc) if disk_exc else "",
        },
    }
    log.write(f"[resilience] crash_resume={out['crash_resume']}\n")
    log.write(f"[resilience] oom_injection={out['oom_injection']}\n")
    log.write(f"[resilience] reduction_ordonnee={out['reduction_ordonnee']}\n")
    log.write(f"[resilience] petits_paquets_regroupes={out['petits_paquets_regroupes']}\n")
    log.write(f"[resilience] garde_fou_disque={out['garde_fou_disque']}\n")
    log.flush()
    return out


def run_suite(args: argparse.Namespace) -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    for d in (RAW, VERIFY, WORK):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "suite.log"
    log = open(log_path, "w", encoding="utf-8")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    kernels.build()
    meta = bricks.ensure_artifacts()
    specs = bricks.build_specs()
    say(f"Début suite: {datetime.now(timezone.utc).isoformat()} threads={THREADS_DEFAULT}")
    say(f"RAM totale={res.mem_total_bytes()/1e9:.3f} Go, disponible={res.mem_available_bytes()/1e9:.3f} Go, plafond dynamique={res.dynamic_cap_bytes()/1e9:.2f} Go, garde dynamique={res.dynamic_guard_bytes()/1e9:.2f} Go, marge={SAFETY:.2f}")

    direct: dict[str, dict[str, Any]] = {}
    inv: dict[str, dict[str, Any]] = {}
    scale_runs: dict[str, dict[str, dict[str, Any]]] = {}
    failures: list[str] = []

    for brick in bricks.BRICK_ORDER:
        spec = specs[brick]
        say(f"\n=== {brick} ({spec.label}) ===")
        # 1) exécution directe 1x
        direct_file = VERIFY / f"{brick}_direct.bin"
        direct_metrics = RAW / f"direct_{brick}.json"
        cli = [
            "worker", "--brick", brick, "--scale", "1", "--mode", "direct",
            "--metrics", str(direct_metrics), "--result-file", str(direct_file),
            "--threads", str(THREADS_DEFAULT),
        ]
        d = _run_worker(cli, direct_metrics, f"direct {brick}", log)
        direct[brick] = d
        if d.get("exit_code") != 0:
            failures.append(f"direct:{brick}:rc={d.get('exit_code')}")
            say(f"ECHEC direct {brick}")
            continue
        say(f"direct 1x: {d['time_s']:.3f}s, pic={d['vmhwm']/1e9:.3f} Go, sortie={d['output_bytes']/1e6:.3f} Mo")

        # 2) invariance: exécution par paquets avec découpage forcé à 2 paquets
        # (test uniquement; les essais d'échelle utilisent le plafond global et
        #  le plus grand paquet possible).
        force_units = max(1, spec.base_units // 2)
        inv_file = VERIFY / f"{brick}_packet_inv.bin"
        inv_metrics = RAW / f"inv_{brick}.json"
        cli = [
            "worker", "--brick", brick, "--scale", "1", "--mode", "packet",
            "--workdir", str(WORK / f"inv_{brick}"), "--result-file", str(inv_file),
            "--metrics", str(inv_metrics), "--max-packet-units", str(force_units),
            "--max-wait-cycles", "20", "--threads", str(THREADS_DEFAULT),
        ]
        d = _run_worker(cli, inv_metrics, f"invariance {brick}", log)
        if d.get("exit_code") != 0:
            failures.append(f"inv:{brick}:rc={d.get('exit_code')}")
            inv[brick] = {"equal": False, "error": d.get("error_stderr", "")[-1000:]}
            say(f"ECHEC invariance {brick}")
        else:
            cmp = _compare_files(brick, direct_file, inv_file, spec.float_output)
            inv[brick] = {
                **cmp,
                "packets": d.get("packets"),
                "packet_units": d.get("packet_units", []),
                "forced_max_units_per_packet": force_units,
                "time_s": d.get("total_s"),
                "compute_s": d.get("compute_s"),
                "vmhwm": d.get("vmhwm"),
                "rss_peak_sampled": d.get("rss_peak_sampled"),
                "throughput_units_s": d.get("throughput_units_s"),
                "disk_output_bytes": d.get("disk_output_bytes"),
                "disk_peak_bytes": d.get("disk_peak_bytes"),
                "output_sha256": d.get("output_sha256"),
                "max_abs_diff": cmp.get("max_abs_diff"),
            }
            if not cmp["equal"]:
                failures.append(f"invariance:{brick}:different")
            if (d.get("packets") or 0) < 2:
                failures.append(f"invariance:{brick}:packets<2")
            say(f"invariance: égal={cmp['equal']} max_abs_diff={cmp['max_abs_diff']} paquets={d.get('packets')} tailles={d.get('packet_units')}")

        # 3) montée à l'échelle 1x,2x,4x,8x par paquets avec plafond global
        scale_runs[brick] = {}
        for scale in SCALES:
            mpath = RAW / f"{brick}_{scale}x.json"
            cli = [
                "worker", "--brick", brick, "--scale", str(scale), "--mode", "packet",
                "--workdir", str(WORK / f"{brick}_{scale}x"),
                "--metrics", str(mpath), "--threads", str(THREADS_DEFAULT),
            ]
            d = _run_worker(cli, mpath, f"{brick} {scale}x", log)
            scale_runs[brick][str(scale)] = d
            if d.get("exit_code") != 0:
                failures.append(f"scale:{brick}:{scale}x:rc={d.get('exit_code')}")
                say(f"ECHEC {brick} {scale}x")
                continue
            say(
                f"packet {scale}x: paquets={d['packets']} max_unites={d['max_packet_units']} "
                f"pic={d['vmhwm']/1e9:.3f} Go temps={d['total_s']:.2f}s "
                f"débit={d['throughput_units_s']:.1f} u/s disque_sortie={d['disk_output_bytes']/1e6:.3f} Mo"
            )
            # Vérifie que le 1x par paquets est aussi identique au direct 1x.
            if scale == 1:
                inv[brick]["prod_1x_sha_matches_direct"] = _file_sha(inv_file) == d.get("output_sha256") if inv_file.exists() else False

    # 4) stress file d'attente générique
    say(f"\n=== Stress file d'attente (120 000 unités, plafond {QUEUE_CAP_BYTES/1e6:.0f} Mo, marge 80 % = {SAFETY*QUEUE_CAP_BYTES/1e6:.1f} Mo) ===")
    qd_metrics = RAW / "queue_direct.json"
    qp_metrics = RAW / "queue_packet.json"
    qd_file = VERIFY / "queue_direct.bin"
    qp_file = VERIFY / "queue_packet.bin"
    d_cli = ["stress-queue", "--mode", "direct", "--metrics", str(qd_metrics), "--result-file", str(qd_file), "--threads", str(THREADS_DEFAULT)]
    p_cli = [
        "stress-queue", "--mode", "packet", "--workdir", str(WORK / "queue_stress"),
        "--metrics", str(qp_metrics), "--result-file", str(qp_file), "--threads", str(THREADS_DEFAULT),
    ]
    qd = _run_worker(d_cli, qd_metrics, "queue direct", log)
    qp = _run_worker(p_cli, qp_metrics, "queue packet", log)
    queue_test: dict[str, Any] = {"direct": qd, "packet": qp}
    if qd.get("exit_code") == 0 and qp.get("exit_code") == 0:
        cmp = _compare_files("queue", qd_file, qp_file, False)
        queue_test.update(cmp)
        queue_test["packets"] = qp.get("packets")
        queue_test["max_pending_units_on_disk"] = qp.get("max_pending_units_on_disk")
        queue_test["first_pending_after_first_packet"] = qp.get("first_pending_after_first_packet")
        queue_test["all_finished"] = qp.get("all_finished")
        queue_test["pending_units_after_each_packet"] = [e["pending_units_after"] for e in qp.get("events", [])]
        say(f"queue: égal={cmp['equal']} paquets={qp.get('packets')} en_attente_max={qp.get('max_pending_units_on_disk')} fini={qp.get('all_finished')} pic={qp.get('vmhwm',0)/1e6:.1f} Mo")
        if not cmp["equal"]:
            failures.append("queue:different")
        if not qp.get("all_finished"):
            failures.append("queue:not_finished")
        if (qp.get("packets") or 0) < 2:
            failures.append("queue:packets<2")
    else:
        failures.append("queue:worker_failed")
        queue_test["equal"] = False
        queue_test["all_finished"] = False

    resilience = _resilience_tests(log)
    governor = _governor_probe(log)

    # 5) vérifications globales
    cap = res.dynamic_cap_bytes()
    ceiling = int(SAFETY * cap)
    packet_peaks = []
    direct_peaks = []
    cpu_throttles = 0
    oom_retries = 0
    for brick, runs in scale_runs.items():
        for scale, d in runs.items():
            if d.get("exit_code") == 0:
                packet_peaks.append(d["vmhwm"])
                cpu_throttles += d.get("cpu_throttles", 0)
                oom_retries += d.get("oom_retries", 0)
    for brick, d in direct.items():
        if d.get("exit_code") == 0:
            direct_peaks.append(d["vmhwm"])
    inv_all_equal = all(v.get("equal") for v in inv.values()) and len(inv) == len(bricks.BRICK_ORDER)
    inv_all_split = all((v.get("packets") or 0) >= 2 for v in inv.values())
    max_packet_peak = max(packet_peaks) if packet_peaks else 0
    max_direct_peak = max(direct_peaks) if direct_peaks else 0
    key_true = scale_runs.get("cle", {}).get("1", {}).get("extras", {}).get("key_matches")
    key_wrong = scale_runs.get("cle", {}).get("1", {}).get("extras", {}).get("wrong_key_matches")
    if key_true != 1:
        failures.append("key:true_matches!=1")
    if key_wrong != 0:
        failures.append("key:wrong_matches!=0")
    if not resilience.get("crash_resume", {}).get("ok"):
        failures.append("resilience:crash_resume")
    if not resilience.get("oom_injection", {}).get("ok"):
        failures.append("resilience:oom_injection")
    if not resilience.get("reduction_ordonnee", {}).get("ok"):
        failures.append("resilience:reduction_ordonnee")
    if not resilience.get("petits_paquets_regroupes", {}).get("ok"):
        failures.append("resilience:petits_paquets_regroupes")
    if not resilience.get("garde_fou_disque", {}).get("ok"):
        failures.append("resilience:garde_fou_disque")
    checks = {
        "workers_all_exit_zero": len(failures) == 0,
        "invariance_all_bricks_exact": inv_all_equal,
        "invariance_all_multi_packet": inv_all_split,
        "packet_peak_below_safety_ceiling": max_packet_peak <= ceiling,
        "direct_peak_below_safety_ceiling": max_direct_peak <= ceiling,
        "direct_peak_below_measured_cap": max_direct_peak < cap,
        "queue_all_finished_on_disk": bool(queue_test.get("all_finished") and queue_test.get("equal")),
        "queue_peak_below_safety_ceiling": bool(queue_test.get("packet", {}).get("vmhwm", cap) <= int(SAFETY * QUEUE_CAP_BYTES)),
        "queue_pending_units_after_first_packet": queue_test.get("first_pending_after_first_packet"),
        "resilience_crash_resume": bool(resilience.get("crash_resume", {}).get("ok")),
        "resilience_oom_injection_retry": bool(resilience.get("oom_injection", {}).get("ok")),
        "resilience_reduction_ordonnee_exacte": bool(resilience.get("reduction_ordonnee", {}).get("ok")),
        "resilience_2000_paquets_un_fichier": bool(resilience.get("petits_paquets_regroupes", {}).get("ok")),
        "resilience_garde_fou_disque_272_octets": bool(resilience.get("garde_fou_disque", {}).get("ok")),
        "oom_retries": oom_retries,
        "no_oom_observed": len(failures) == 0 and oom_retries == 0,
        "key_true_matches": key_true,
        "key_wrong_matches": key_wrong,
    }
    for name_check in (
        "invariance_all_bricks_exact",
        "invariance_all_multi_packet",
        "packet_peak_below_safety_ceiling",
        "direct_peak_below_safety_ceiling",
        "direct_peak_below_measured_cap",
        "queue_all_finished_on_disk",
        "queue_peak_below_safety_ceiling",
        "resilience_crash_resume",
        "resilience_oom_injection_retry",
        "resilience_reduction_ordonnee_exacte",
        "resilience_2000_paquets_un_fichier",
        "resilience_garde_fou_disque_272_octets",
    ):
        if not checks.get(name_check):
            failures.append(f"check:{name_check}")
    checks["workers_all_exit_zero"] = len(failures) == 0
    checks["no_oom_observed"] = len(failures) == 0 and oom_retries == 0

    summary = {
        "meta": {
            "date_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "threads_kernels": THREADS_DEFAULT,
            "mem_total_bytes": res.mem_total_bytes(),
            "ram_total_Go": round(res.mem_total_bytes() / 1e9, 3),
            "measured_cap_bytes": cap,
            "measured_cap_Go": cap / 1e9,
            "safety_fraction": SAFETY,
            "safety_ceiling_bytes": ceiling,
            "safety_ceiling_Go": round(ceiling / 1e9, 3),
            "swap_bytes": 0,
            "results_dir": str(RESULTS),
            "note": "Workspace vide au départ: référence autonome construite depuis le cahier des charges; pas le dépôt d'origine.",
        },
        "model": {
            k: meta[k]
            for k in (
                "vocab_size", "n_merges", "corpus_chars", "corpus_pretokens", "corpus_tokens",
                "bpc_unigram", "norm_params", "socle_params_update", "network", "key",
                "recognition_index", "specialist_bytes",
            )
        },
        "direct_1x": direct,
        "invariance": inv,
        "scale": scale_runs,
        "queue_stress": queue_test,
        "resilience": resilience,
        "governor_probe": governor,
        "checks": checks,
        "failures": failures,
        "max_packet_peak_vmhwm": max_packet_peak,
        "max_direct_peak_vmhwm": max_direct_peak,
        "cpu_throttles_total_scale_runs": cpu_throttles,
    }
    _write_json(RESULTS / "summary.json", summary)
    write_csv(summary)
    write_markdown(summary)
    # Les gros binaires de vérification ne sont pas conservés; les SHA-256
    # et tous les chiffres restent dans summary.json / raw / metrics.csv.
    shutil.rmtree(VERIFY, ignore_errors=True)
    shutil.rmtree(WORK, ignore_errors=True)
    say(f"\nVérifications: {json.dumps(checks, ensure_ascii=False)}")
    say(f"Échecs: {failures}")
    say(f"Pic max paquets={max_packet_peak/1e9:.3f} Go; plafond marge={ceiling/1e9:.3f} Go; pic max direct={max_direct_peak/1e9:.3f} Go")
    log.close()
    return 0 if not failures else 2


def write_csv(summary: dict[str, Any]) -> None:
    out = RESULTS / "metrics.csv"
    rows: list[dict[str, Any]] = []
    for brick in bricks.BRICK_ORDER:
        for scale in SCALES:
            d = summary["scale"].get(brick, {}).get(str(scale), {})
            if d.get("exit_code") != 0:
                rows.append({"brique": brick, "echelle": f"{scale}x", "statut": "echec"})
                continue
            rows.append(
                {
                    "brique": brick,
                    "echelle": f"{scale}x",
                    "unites": d["units_total"],
                    "unite": d.get("unit_name", ""),
                    "paquets": d["packets"],
                    "paquet_max_unites": d["max_packet_units"],
                    "paquet_max_Mo": _mb(d["max_packet_units"] * d.get("bytes_per_unit_declared", 0)),
                    "pic_rss_Mo": _mb(d["vmhwm"]),
                    "rss_echantillonne_Mo": _mb(d["rss_peak_sampled"]),
                    "temps_total_s": round(d["total_s"], 4),
                    "temps_calcul_s": round(d["compute_s"], 4),
                    "debit_unites_s": round(d["throughput_units_s"], 3),
                    "sortie_Mo": _mb(d["disk_output_bytes"]),
                    "sortie_octets": d["disk_output_bytes"],
                    "disque_pic_Mo": _mb(d["disk_peak_bytes"]),
                    "file_finale": d["pending_final"],
                    "cpu_moy_pct": round(d["cpu_percent_avg"], 1),
                    "cpu_max_pct": round(d["cpu_percent_max"], 1),
                    "cpu_ralentissements": d["cpu_throttles"],
                    "memoire_ralentissements": d["mem_throttles"],
                    "oom_retries": d["oom_retries"],
                    "sha256": d["output_sha256"][:16],
                    "statut": "ok",
                }
            )
    fields = [
        "brique", "echelle", "statut", "unites", "unite", "paquets", "paquet_max_unites",
        "paquet_max_Mo", "pic_rss_Mo", "rss_echantillonne_Mo", "temps_total_s", "temps_calcul_s",
        "debit_unites_s", "sortie_Mo", "sortie_octets", "disque_pic_Mo", "file_finale",
        "cpu_moy_pct", "cpu_max_pct", "cpu_ralentissements", "memoire_ralentissements",
        "oom_retries", "sha256",
    ]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def write_markdown(summary: dict[str, Any]) -> None:
    lines = ["# Synthèse pulse-essaim — paquets de calcul", ""]
    m = summary["meta"]
    lines += [
        f"- Date UTC: {m['date_utc']}",
        f"- Machine: {m['cpu_count']} CPU, {m['ram_total_Go']} Go RAM, swap={m['swap_bytes']}",
        f"- Plafond mesuré: {m['measured_cap_Go']} Go; marge {m['safety_fraction']:.0%} = {m['safety_ceiling_Go']} Go",
        f"- Note: {m['note']}",
        "",
        "## Invariance (direct 1x vs paquets, découpage forcé à 2 paquets pour le test)",
        "",
        "| Brique | Égal | Diff max abs | Paquets | Tailles paquets (unités) | Pic direct (Mo) | Pic paquets (Mo) |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for brick in bricks.BRICK_ORDER:
        v = summary["invariance"].get(brick, {})
        d = summary["direct_1x"].get(brick, {})
        sizes = ", ".join(str(x) for x in v.get("packet_units", []))
        lines.append(
            f"| {brick} | {v.get('equal')} | {v.get('max_abs_diff')} | {v.get('packets')} | {sizes} | "
            f"{_mb(d.get('vmhwm'))} | {_mb(v.get('vmhwm'))} |"
        )
    lines += ["", "## Montée à l'échelle (paquets, plafond global 6,21 Go / marge 80 %)", ""]
    for brick in bricks.BRICK_ORDER:
        lines += [
            f"### {brick}",
            "",
            "| Échelle | Unités | Paquets | Paquet max (unités) | Paquet max (Mo) | Pic RSS (Mo) | Temps (s) | Débit (u/s) | Sortie (Mo) | Disque pic (Mo) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for scale in SCALES:
            d = summary["scale"].get(brick, {}).get(str(scale), {})
            if d.get("exit_code") != 0:
                lines.append(f"| {scale}x | échec | | | | | | | | |")
                continue
            lines.append(
                f"| {scale}x | {d['units_total']} | {d['packets']} | {d['max_packet_units']} | "
                f"{_mb(d['max_packet_units'] * d.get('bytes_per_unit_declared', 0))} | {_mb(d['vmhwm'])} | "
                f"{d['total_s']:.3f} | {d['throughput_units_s']:.2f} | {_mb(d['disk_output_bytes'])} | {_mb(d['disk_peak_bytes'])} |"
            )
        d1 = summary["scale"].get(brick, {}).get("1", {})
        if d1.get("exit_code") == 0:
            lines += ["", f"Note: {spec_note(brick)}", ""]
    q = summary["queue_stress"]
    lines += [
        "## Stress file d'attente générique",
        "",
        f"- Unités: {q.get('direct', {}).get('units_total')}",
        f"- Paquets: {q.get('packets')}",
        f"- Égal au direct: {q.get('equal')}",
        f"- Fini sur disque: {q.get('all_finished')}",
        f"- Unités en attente après 1er paquet: {q.get('first_pending_after_first_packet')}",
        f"- Pic d'unités en attente: {q.get('max_pending_units_on_disk')}",
        f"- Pic RSS paquets: {_mb(q.get('packet', {}).get('vmhwm'))} Mo",
        f"- Pic disque (file d'attente + parties): {_mb(q.get('packet', {}).get('disk_peak_bytes'))} Mo",
        f"- File finale en attente: {q.get('packet', {}).get('pending_final_db')} unité(s)",
        f"- Temps paquets: {q.get('packet', {}).get('total_s', 0):.3f} s",
        "",
        "## Résilience, ordre flottant, petits paquets et garde-fou disque",
        "",
        f"- Reprise après arrêt brutal: ok={summary.get('resilience', {}).get('crash_resume', {}).get('ok')}, "
        f"en attente après arrêt={summary.get('resilience', {}).get('crash_resume', {}).get('pending_after_crash')}, "
        f"parties finales={summary.get('resilience', {}).get('crash_resume', {}).get('total_parts_after_resume')}, "
        f"octets fusionnés={summary.get('resilience', {}).get('crash_resume', {}).get('merged_hex')}",
        f"- MemoryError injectée: ok={summary.get('resilience', {}).get('oom_injection', {}).get('ok')}, "
        f"réessais={summary.get('resilience', {}).get('oom_injection', {}).get('oom_retries')}, "
        f"paquets={summary.get('resilience', {}).get('oom_injection', {}).get('packets')}",
        f"- Réduction ordonnée: ok={summary.get('resilience', {}).get('reduction_ordonnee', {}).get('ok')}, "
        f"direct={summary.get('resilience', {}).get('reduction_ordonnee', {}).get('direct_hex')}, "
        f"ordonné={summary.get('resilience', {}).get('reduction_ordonnee', {}).get('ordered_hex')}, "
        f"naïf groupé={summary.get('resilience', {}).get('reduction_ordonnee', {}).get('naive_grouped_hex')}, "
        f"paquets={summary.get('resilience', {}).get('reduction_ordonnee', {}).get('packets')}",
        f"- Petits paquets regroupés: ok={summary.get('resilience', {}).get('petits_paquets_regroupes', {}).get('ok')}, "
        f"paquets={summary.get('resilience', {}).get('petits_paquets_regroupes', {}).get('packets')}, "
        f"fichiers={summary.get('resilience', {}).get('petits_paquets_regroupes', {}).get('part_files')}, "
        f"moteur={summary.get('resilience', {}).get('petits_paquets_regroupes', {}).get('engine_s')} s, "
        f"direct={summary.get('resilience', {}).get('petits_paquets_regroupes', {}).get('direct_s')} s",
        f"- Garde-fou disque 272 o/ligne: ok={summary.get('resilience', {}).get('garde_fou_disque', {}).get('ok')}, "
        f"{summary.get('resilience', {}).get('garde_fou_disque', {}).get('lines_acceptees')} lignes acceptées, "
        f"{summary.get('resilience', {}).get('garde_fou_disque', {}).get('refus_lignes')} refusée (max "
        f"{summary.get('resilience', {}).get('garde_fou_disque', {}).get('refus_max_lignes')}), "
        f"file en attente au refus={summary.get('resilience', {}).get('garde_fou_disque', {}).get('refus_file_en_attente')}",
        "",
        "## Vérifications",
        "",
        "```json",
        json.dumps(summary["checks"], ensure_ascii=False, indent=2),
        "```",
        "",
        f"Échecs: {summary['failures']}",
    ]
    (RESULTS / "synthese.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def spec_note(brick: str) -> str:
    notes = {
        "bpe": "BPE 1024: 256 octets + 768 fusions; unité = pièce de texte; sortie = identifiants uint16.",
        "normalisation": "Normalisation par vecteur 512-d avec gamma/beta (1024 paramètres).",
        "layers": "1 433 600 neurones = 350 × 4096; descripteur 512 float32 = 2048 o/neurone.",
        "proximite": "Top 1024 sur 4096 candidats par requête (25 %), score produit scalaire.",
        "voisins50": "50 plus proches voisins sur 4096 candidats, distance L2 au carré.",
        "cle": "Clé A7§1§12§: un seul enregistrement reconnu (indice 933 900); clé fausse = 0.",
        "specialistes": "1 000 000 × 99 octets = 99 Mo à 1x; 8x = 792 Mo.",
        "generation": "32 prompts × 24 jetons à 1x; bigrammes appris sur le corpus.",
        "maj_poids": "605 538 paramètres à 1x; SGD régularisée par paramètre.",
    }
    return notes.get(brick, "")


# ============================ CLI ============================
def main(argv: list[str] | None = None) -> int:
    global THREADS_DEFAULT
    parser = argparse.ArgumentParser(prog="pulse_essaim.experiments")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("worker")
    pw.add_argument("--brick", required=True, choices=bricks.BRICK_ORDER)
    pw.add_argument("--scale", type=int, default=1)
    pw.add_argument("--mode", choices=["direct", "packet"], required=True)
    pw.add_argument("--workdir", default=str(WORK / "worker"))
    pw.add_argument("--result-file", default=None)
    pw.add_argument("--metrics", required=True)
    pw.add_argument("--cap-bytes", type=int, default=None)
    pw.add_argument("--fixed-overhead", type=int, default=None)
    pw.add_argument("--safety-pad", type=int, default=None)
    pw.add_argument("--max-wait-cycles", type=int, default=200)
    pw.add_argument("--max-packet-units", type=int, default=None)
    pw.add_argument("--threads", type=int, default=THREADS_DEFAULT)

    ps = sub.add_parser("stress-queue")
    ps.add_argument("--mode", choices=["direct", "packet"], required=True)
    ps.add_argument("--workdir", default=str(WORK / "queue_stress"))
    ps.add_argument("--result-file", default=None)
    ps.add_argument("--metrics", required=True)
    ps.add_argument("--threads", type=int, default=THREADS_DEFAULT)

    pu = sub.add_parser("suite")
    pu.add_argument("--threads", type=int, default=THREADS_DEFAULT)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "worker":
            out = worker_direct(args) if args.mode == "direct" else worker_packet(args)
            _write_json(args.metrics, out)
            return 0
        if args.cmd == "stress-queue":
            out = stress_direct(args) if args.mode == "direct" else stress_packet(args)
            _write_json(args.metrics, out)
            return 0
        if args.cmd == "suite":
            THREADS_DEFAULT = args.threads
            return run_suite(args)
    except Exception:
        traceback.print_exc()
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
