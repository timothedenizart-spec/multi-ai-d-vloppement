"""Banc de mesure avant/après du système de paquets de calcul.

Chaque (cas, moteur) tourne dans un processus neuf à 1 thread et priorité
abaissée, pour un pic RSS propre. Le moteur de référence
(``agents/paquets-calcul/engine.py``) n'est pas modifié : sous Windows on lui
fournit seulement le module de mesures ``resources_nt`` (même API que
``resources.py`` qui lit ``/proc``).

La machine de mesure est partagée (d'autres agents et un entraînement long
tournent) : le temps mural est bruité par la préemption. On mesure donc les
deux : temps mural (perf_counter) et temps CPU (process_time, tous threads =
travail réellement consommé ; thread_time pour la décomposition).

Usage :
    python bench_packets.py --run-all --out mesures/packets.json
    python bench_packets.py --worker --case micro2000 --engine accel --out x.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from accel import AcceleratedPacketEngine, AccelConfig, resources_nt  # noqa: E402
from accel.baseline_loader import load_baseline_engine  # noqa: E402

CASES = {
    # nom: (kind, n_units, packet_size, bpu)
    # Charges dimensionnées pour dépasser la granularité CPU Windows (15,6 ms).
    "range_ps64": ("range", 32768, 64, 512),
    "range_ps512": ("range", 32768, 512, 512),
    "payload_ps16": ("payload", 8192, 16, 512),
    "payload_ps256": ("payload", 16384, 256, 512),
    "micro2000": ("payload", 2000, 1, 512),
}

REPS = {"range_ps64": 3, "range_ps512": 3, "payload_ps16": 3, "payload_ps256": 3, "micro2000": 3}


def unit_bytes(u) -> bytes:
    return hashlib.sha256(str(u).encode("utf-8")).digest()


def concat_units(units) -> bytes:
    return b"".join(unit_bytes(u) for u in units)


def make_units(kind: str, n: int):
    if kind == "range":
        return range(0, n)
    return [f"unite-{i:04d}" for i in range(n)]


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _TimedConn:
    def __init__(self, conn, timings: dict) -> None:
        self._conn = conn
        self._t = timings

    def execute(self, *a, **kw):
        t = time.perf_counter()
        tc = time.thread_time()
        try:
            return self._conn.execute(*a, **kw)
        finally:
            now = time.perf_counter()
            self._t["sqlite_exec"] = self._t.get("sqlite_exec", 0.0) + (now - t)
            self._t["sqlite_exec_cpu"] = self._t.get("sqlite_exec_cpu", 0.0) + (time.thread_time() - tc)
            self._t["sqlite_exec_n"] = self._t.get("sqlite_exec_n", 0) + 1

    def executemany(self, *a, **kw):
        t = time.perf_counter()
        tc = time.thread_time()
        try:
            return self._conn.executemany(*a, **kw)
        finally:
            self._t["sqlite_exec"] = self._t.get("sqlite_exec", 0.0) + (time.perf_counter() - t)
            self._t["sqlite_exec_cpu"] = self._t.get("sqlite_exec_cpu", 0.0) + (time.thread_time() - tc)
            self._t["sqlite_exec_n"] = self._t.get("sqlite_exec_n", 0) + 1

    def commit(self):
        t = time.perf_counter()
        tc = time.thread_time()
        try:
            return self._conn.commit()
        finally:
            self._t["sqlite_commit"] = self._t.get("sqlite_commit", 0.0) + (time.perf_counter() - t)
            self._t["sqlite_commit_cpu"] = self._t.get("sqlite_commit_cpu", 0.0) + (time.thread_time() - tc)

    def rollback(self):
        return self._conn.rollback()

    def close(self):
        return self._conn.close()

    def __getattr__(self, name):
        return getattr(self._conn, name)


def _record(timings: dict, key: str, t_wall: float, t_cpu: float) -> None:
    timings[key] = timings.get(key, 0.0) + (time.perf_counter() - t_wall)
    timings[key + "_cpu"] = timings.get(key + "_cpu", 0.0) + (time.thread_time() - t_cpu)


def patch_baseline(eng, timings: dict) -> None:
    cls = type(eng)

    def wrap(name: str, key: str):
        orig = getattr(cls, name)

        def wrapped(self, *a, **kw):
            t = time.perf_counter()
            tc = time.thread_time()
            try:
                return orig(self, *a, **kw)
            finally:
                _record(timings, key, t, tc)

        setattr(eng, name, wrapped.__get__(eng, cls))

    for name, key in (
        ("_load_packet", "queue_load"),
        ("_commit_packet", "queue_commit"),
        ("_append_result", "part_write"),
        ("choose_packet_units", "governor"),
    ):
        wrap(name, key)
    eng.conn = _TimedConn(eng.conn, timings)


def patch_accel(timings: dict) -> None:
    from accel import fast_engine, io_async, journal as jmod

    def wrap_cls(cls, name: str, key: str):
        orig = getattr(cls, name)

        def wrapped(self, *a, **kw):
            t = time.perf_counter()
            tc = time.thread_time()
            try:
                return orig(self, *a, **kw)
            finally:
                _record(timings, key, t, tc)

        setattr(cls, name, wrapped)

    if not getattr(jmod.JournalStore, "_accel_patched", False):
        wrap_cls(jmod.JournalStore, "plan_packet", "queue_load")
        wrap_cls(jmod.JournalStore, "apply_packet", "queue_apply")
        wrap_cls(jmod.JournalStore, "add_packet_record", "queue_commit")
        wrap_cls(jmod.JournalStore, "commit", "journal_commit")
        jmod.JournalStore._accel_patched = True
    if not getattr(io_async.AsyncPartWriter, "_accel_patched", False):
        wrap_cls(io_async.AsyncPartWriter, "submit", "part_submit")
        orig_wait = io_async.AsyncPartWriter.wait_tickets

        @staticmethod
        def wait_tickets(tickets):
            t = time.perf_counter()
            try:
                return orig_wait(tickets)
            finally:
                timings["part_wait"] = timings.get("part_wait", 0.0) + (time.perf_counter() - t)

        io_async.AsyncPartWriter.wait_tickets = wait_tickets
        io_async.AsyncPartWriter._accel_patched = True
    if not getattr(fast_engine.AcceleratedPacketEngine, "_accel_patched", False):
        wrap_cls(fast_engine.AcceleratedPacketEngine, "choose_packet_units", "governor")
        fast_engine.AcceleratedPacketEngine._accel_patched = True


def _run_one(eng, units, bpu: int, timings: dict, ctr: dict, is_baseline: bool):
    orig_enq = eng.enqueue

    def enq_timed(*a, **kw):
        tw, tc = time.perf_counter(), time.process_time()
        try:
            return orig_enq(*a, **kw)
        finally:
            ctr["spool_wall"] += time.perf_counter() - tw
            ctr["spool_cpu"] += time.process_time() - tc

    def compute_timed(us):
        tw = time.perf_counter()
        try:
            return concat_units(us)
        finally:
            ctr["compute_wall"] += time.perf_counter() - tw

    eng.enqueue = enq_timed
    w0 = time.perf_counter()
    p0 = time.process_time()
    th0 = time.thread_time()
    res = eng.run("bench", units, compute_timed, bpu, keep_parts=True, log_events=False)
    wall = time.perf_counter() - w0
    process_cpu = time.process_time() - p0
    main_cpu = time.thread_time() - th0
    return res, wall, process_cpu, main_cpu


def run_worker(case: str, engine_tag: str) -> dict:
    resources_nt.lower_priority()
    kind, n_units, psize, bpu = CASES[case]
    units = make_units(kind, n_units)
    expected = concat_units(units)
    expected_sha = hashlib.sha256(expected).hexdigest()
    # Coût CPU de référence du calcul seul (mêmes unités, même fonction), sans gestion.
    cpu_t0 = time.process_time()
    ref_reps = 0
    while ref_reps < 200:
        concat_units(units)
        ref_reps += 1
        if time.process_time() - cpu_t0 >= 0.15:
            break
    compute_cpu_ref = (time.process_time() - cpu_t0) / max(1, ref_reps)
    ctr = {"compute_wall": 0.0, "compute_cpu": compute_cpu_ref, "spool_wall": 0.0, "spool_cpu": 0.0}
    tmp = tempfile.mkdtemp(prefix=f"bench_{case}_{engine_tag}_")
    try:
        if engine_tag == "baseline":
            bl = load_baseline_engine()
            eng = bl.PacketEngine(os.path.join(tmp, "work"), bl.EngineConfig(max_packet_units=psize))
        else:
            eng = AcceleratedPacketEngine(
                os.path.join(tmp, "work"), AccelConfig(max_packet_units=psize)
            )
        res, wall, process_cpu, main_cpu = _run_one(eng, units, bpu, {}, ctr, engine_tag == "baseline")
        dest = os.path.join(tmp, "merged.bin")
        tm = time.perf_counter()
        sha = eng.merge_parts(dest)
        merge_s = time.perf_counter() - tm
        part_count = eng.part_count()
        part_files = eng.part_file_count()
        work_root = os.path.join(tmp, "work")
        disk_bytes = resources_nt.directory_size(work_root)
        parts_dir = getattr(eng, "parts_dir", os.path.join(work_root, "parts"))
        workdir_bytes_parts = sum(
            os.path.getsize(os.path.join(parts_dir, f)) for f in os.listdir(parts_dir)
        ) if os.path.isdir(parts_dir) else 0
        peak = resources_nt.peak_rss_bytes()
        eng.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    compute_cpu = ctr["compute_cpu"]
    spool_cpu = ctr["spool_cpu"]
    management_cpu = max(0.0, process_cpu - compute_cpu - spool_cpu)
    management_wall = max(0.0, wall - ctr["compute_wall"] - ctr["spool_wall"])
    out = {
        "case": case,
        "engine": engine_tag,
        "kind": kind,
        "units": n_units,
        "packet_size": psize,
        "bpu": bpu,
        "packets": int(res.packets),
        "part_count": int(part_count),
        "part_files": int(part_files),
        "total_s": wall,
        "process_cpu_s": process_cpu,
        "main_thread_cpu_s": main_cpu,
        "compute_s": float(res.compute_s),
        "compute_cpu_s": compute_cpu,
        "compute_wall_wrapped_s": ctr["compute_wall"],
        "spool_s": float(res.spool_s),
        "spool_cpu_s": spool_cpu,
        "spool_wall_wrapped_s": ctr["spool_wall"],
        "management_s": management_wall,
        "management_cpu_s": management_cpu,
        "management_fraction": management_wall / wall if wall > 0 else 0.0,
        "management_cpu_fraction": management_cpu / process_cpu if process_cpu > 0 else 0.0,
        "merge_s": merge_s,
        "throughput_units_s": n_units / wall if wall > 0 else 0.0,
        "throughput_units_s_cpu": n_units / process_cpu if process_cpu > 0 else 0.0,
        "seconds_per_packet": wall / res.packets if res.packets else 0.0,
        "peak_rss_bytes": int(peak),
        "result_rss_peak_sampled": int(res.rss_peak_sampled),
        "result_vmhwm": int(res.vmhwm),
        "disk_workdir_bytes": int(disk_bytes),
        "disk_parts_bytes": int(workdir_bytes_parts),
        "disk_queue_bytes": int(res.queue_db_bytes),
        "disk_output_bytes": int(res.disk_output_bytes),
        "part_files_written": len(res.part_files_written),
        "cpu_throttles": int(res.cpu_throttles),
        "mem_throttles": int(res.mem_throttles),
        "oom_retries": int(res.oom_retries),
        "pending_final": int(res.pending_final),
        "sha_output": sha,
        "sha_expected": expected_sha,
        "bit_identical": sha == expected_sha,
        "compute_cpu_ref_reps": ref_reps,
        "breakdown": {},
        "cpu_percent_avg": float(res.cpu_percent_avg),
    }
    return out


def aggregate_median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def run_all(out_path: Path, cases: list[str] | None = None, quick: bool = False) -> int:
    cases = cases or list(CASES)
    results = []
    for case in cases:
        reps = 1 if quick else REPS.get(case, 1)
        for rep in range(reps):
            for engine_tag in ("baseline", "accel"):
                tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
                tmp_name = tmp_out.name
                tmp_out.close()
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
                       "--case", case, "--engine", engine_tag, "--out", tmp_name]
                env = dict(os.environ)
                env.update({
                    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                    "PYTHONUNBUFFERED": "1",
                })
                t0 = time.time()
                proc = subprocess.run(
                    cmd, env=env, cwd=str(HERE),
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800,
                )
                if proc.returncode != 0:
                    sys.stderr.write(proc.stderr.decode("utf-8", "replace")[-2000:])
                    raise SystemExit(f"échec {case}/{engine_tag}: rc={proc.returncode}")
                with open(tmp_name, "r", encoding="utf-8") as f:
                    row = json.load(f)
                os.unlink(tmp_name)
                row["rep"] = rep
                row["wall_with_startup_s"] = time.time() - t0
                results.append(row)
                print(
                    f"[{case} rep{rep}] {engine_tag:8s} wall={row['total_s']:.3f}s "
                    f"cpu={row['process_cpu_s']:.3f}s comp_cpu={row['compute_cpu_s']:.3f}s "
                    f"mgmt_cpu={row['management_cpu_s']:.3f}s "
                    f"peak={row['peak_rss_bytes']/1e6:.1f}MB disk={row['disk_workdir_bytes']/1e3:.0f}kB "
                    f"sha_ok={row['bit_identical']}",
                    flush=True,
                )

    agg: dict = {}
    for case in cases:
        agg[case] = {}
        for eng_tag in ("baseline", "accel"):
            rows = [r for r in results if r["case"] == case and r["engine"] == eng_tag]
            if not rows:
                continue
            keys = sorted({k for r in rows for k in r["breakdown"]})
            entry = {
                "reps": len(rows),
                "total_s_median": aggregate_median([r["total_s"] for r in rows]),
                "total_s_min": min(r["total_s"] for r in rows),
                "process_cpu_s_median": aggregate_median([r["process_cpu_s"] for r in rows]),
                "main_thread_cpu_s_median": aggregate_median([r["main_thread_cpu_s"] for r in rows]),
                "compute_s_median": aggregate_median([r["compute_s"] for r in rows]),
                "compute_cpu_s_median": aggregate_median([r["compute_cpu_s"] for r in rows]),
                "spool_s_median": aggregate_median([r["spool_s"] for r in rows]),
                "spool_cpu_s_median": aggregate_median([r["spool_cpu_s"] for r in rows]),
                "management_s_median": aggregate_median([r["management_s"] for r in rows]),
                "management_cpu_s_median": aggregate_median([r["management_cpu_s"] for r in rows]),
                "management_fraction_median": aggregate_median([r["management_fraction"] for r in rows]),
                "management_cpu_fraction_median": aggregate_median([r["management_cpu_fraction"] for r in rows]),
                "merge_s_median": aggregate_median([r["merge_s"] for r in rows]),
                "peak_rss_bytes_max": max(r["peak_rss_bytes"] for r in rows),
                "disk_workdir_bytes": max(r["disk_workdir_bytes"] for r in rows),
                "disk_parts_bytes": max(r["disk_parts_bytes"] for r in rows),
                "disk_queue_bytes": max(r["disk_queue_bytes"] for r in rows),
                "packets": rows[0]["packets"],
                "part_files": rows[0]["part_files"],
                "unit": rows[0]["packet_size"],
                "units_total": rows[0]["units"],
                "bit_identical_all": all(r["bit_identical"] for r in rows),
                "throughput_units_s_median": aggregate_median([r["throughput_units_s"] for r in rows]),
                "throughput_units_s_cpu_median": aggregate_median([r["throughput_units_s_cpu"] for r in rows]),
                "breakdown_median": {
                    k: aggregate_median([r["breakdown"].get(k, 0.0) for r in rows]) for k in keys
                },
            }
            agg[case][eng_tag] = entry
        if "baseline" in agg[case] and "accel" in agg[case]:
            b = agg[case]["baseline"]["total_s_median"]
            a = agg[case]["accel"]["total_s_median"]
            bc = agg[case]["baseline"]["process_cpu_s_median"]
            ac = agg[case]["accel"]["process_cpu_s_median"]
            bcm = agg[case]["baseline"]["management_cpu_s_median"]
            acm = agg[case]["accel"]["management_cpu_s_median"]
            agg[case]["speedup_total_wall"] = b / a if a > 0 else None
            agg[case]["speedup_total_cpu"] = bc / ac if ac > 0 else None
            agg[case]["speedup_management_cpu"] = bcm / acm if acm > 0 else None
            agg[case]["bit_identical"] = (
                agg[case]["baseline"]["bit_identical_all"] and agg[case]["accel"]["bit_identical_all"]
            )

    summary = {
        "machine": {
            "platform": sys.platform,
            "cpu_count": os.cpu_count(),
            "total_ram_bytes": resources_nt.mem_total_bytes(),
            "available_ram_bytes_at_end": resources_nt.mem_available_bytes(),
        },
        "note": "PC partagé saturé : temps mural bruité par la préemption ; temps CPU = travail réel.",
        "cases": {k: {"kind": v[0], "units": v[1], "packet_size": v[2], "bpu": v[3]} for k, v in CASES.items()},
        "runs": results,
        "aggregate": agg,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = out_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow([
            "cas", "paquet_unites", "unites_total", "moteur", "repetitions",
            "temps_mural_s", "cpu_processus_s", "calcul_cpu_s", "gestion_cpu_s",
            "part_gestion_cpu", "calcul_mural_s", "gestion_murale_s", "fusion_s",
            "unites_par_s_mural", "unites_par_s_cpu", "pic_rss_o", "disque_total_o",
            "disque_parties_o", "disque_file_o", "paquets", "fichiers_parties", "sha_identique",
        ])
        for case in cases:
            for eng_tag in ("baseline", "accel"):
                e = agg.get(case, {}).get(eng_tag)
                if not e:
                    continue
                wr.writerow([
                    case, e["unit"], e["units_total"], eng_tag, e["reps"],
                    round(e["total_s_median"], 6), round(e["process_cpu_s_median"], 6),
                    round(e["compute_cpu_s_median"], 6), round(e["management_cpu_s_median"], 6),
                    round(e["management_cpu_fraction_median"], 4),
                    round(e["compute_s_median"], 6), round(e["management_s_median"], 6),
                    round(e["merge_s_median"], 6), round(e["throughput_units_s_median"], 3),
                    round(e["throughput_units_s_cpu_median"], 3),
                    e["peak_rss_bytes_max"], e["disk_workdir_bytes"], e["disk_parts_bytes"],
                    e["disk_queue_bytes"], e["packets"], e["part_files"], e["bit_identical_all"],
                ])
    print(json.dumps({
        "out": str(out_path), "csv": str(csv_path),
        "speedups": {
            c: {
                "speedup_total_wall": round(agg[c].get("speedup_total_wall") or 0, 2),
                "speedup_total_cpu": round(agg[c].get("speedup_total_cpu") or 0, 2),
                "speedup_mgmt_cpu": round(agg[c].get("speedup_management_cpu") or 0, 2),
                "baseline_wall_s": round(agg[c]["baseline"]["total_s_median"], 4),
                "accel_wall_s": round(agg[c]["accel"]["total_s_median"], 4),
                "baseline_cpu_s": round(agg[c]["baseline"]["process_cpu_s_median"], 4),
                "accel_cpu_s": round(agg[c]["accel"]["process_cpu_s_median"], 4),
                "bit_identical": agg[c].get("bit_identical"),
            } for c in cases
        },
    }, ensure_ascii=False, indent=2), flush=True)
    return 0 if all(agg[c].get("bit_identical", False) for c in cases) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--case", default="range_ps64")
    ap.add_argument("--engine", choices=["baseline", "accel"], default="accel")
    ap.add_argument("--out", default=str(HERE / "mesures" / "packets.json"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cases", default="")
    args = ap.parse_args()
    if args.worker:
        row = run_worker(args.case, args.engine)
        Path(args.out).write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    if args.run_all:
        cases = [c for c in args.cases.split(",") if c] or None
        return run_all(Path(args.out), cases=cases, quick=args.quick)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
