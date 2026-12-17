"""Banc d'ablation des options de l'accélérateur : ce qui gagne, ce qui ne gagne pas.

Usage : python bench_options.py [--out mesures/options.json]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from accel import AcceleratedPacketEngine, AccelConfig, resources_nt  # noqa: E402


def ub(u) -> bytes:
    return hashlib.sha256(str(u).encode("utf-8")).digest()


def concat_units(units) -> bytes:
    return b"".join(ub(u) for u in units)


def run_variant(case: str, label: str, overrides: dict, units, compute, bpu: int, psize: int) -> dict:
    tmp = tempfile.mkdtemp(prefix=f"opt_{case}_{label}_")
    try:
        cfg = AccelConfig(max_packet_units=psize)
        for k, v in overrides.items():
            setattr(cfg, k, v)
        work = os.path.join(tmp, "work")
        w0 = time.perf_counter()
        c0 = time.process_time()
        eng = AcceleratedPacketEngine(work, cfg)
        res = eng.run("opt", units, compute, bpu, keep_parts=True, log_events=False)
        wall = time.perf_counter() - w0
        cpu = time.process_time() - c0
        dest = os.path.join(tmp, "merged.bin")
        tm = time.perf_counter()
        sha = eng.merge_parts(dest)
        merge_wall = time.perf_counter() - tm
        packets = eng.part_count()
        files = eng.part_file_count()
        disk = resources_nt.directory_size(work)
        eng.close()
        return {
            "case": case, "variant": label,
            "units": len(units) if not isinstance(units, range) else len(range(units.start, units.stop, units.step)),
            "packet_size": psize,
            "wall_s": wall, "cpu_s": cpu,
            "merge_wall_s": merge_wall, "packets": packets, "part_files": files,
            "disk_workdir_bytes": disk, "sha": sha,
            "compute_s": float(res.compute_s),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def prefetch_compute(units):
    # Simule un calcul long qui rend la main (comme un noyau C/libtorch) pour
    # laisser le thread de prélecture travailler pendant le calcul.
    time.sleep(0.002)
    return b"".join(ub(str(u)) for u in units)


def mmap_probe() -> dict:
    """Compare la fusion des parties avec et sans mmap (lecture seule)."""
    tmp = tempfile.mkdtemp(prefix="opt_mmap_")
    try:
        work = os.path.join(tmp, "work")
        payload = os.urandom(16 * 1024 * 1024)
        # 4 paquets de 8 Mo (au-dessus du seuil de coalescence) -> 32 Mo de parties
        cfg = AccelConfig(max_packet_units=1, coalesce_small=False)
        eng = AcceleratedPacketEngine(work, cfg)

        def comp(_us):
            return payload

        eng.run("mmap", [0, 1, 2, 3], comp, len(payload), keep_parts=True, log_events=False)
        results = {}
        for flag in (False, True):
            eng.cfg.use_mmap_read = flag
            times = []
            for i in range(2):
                d = os.path.join(tmp, f"m_{flag}_{i}.bin")
                t0 = time.perf_counter()
                c0 = time.process_time()
                sha = eng.merge_parts(d)
                times.append((time.perf_counter() - t0, time.process_time() - c0))
                if i == 0:
                    results[f"sha_mmap_{flag}"] = sha
            results[f"mmap_{flag}"] = {
                "wall_s_best": min(t[0] for t in times),
                "cpu_s_median": sorted(t[1] for t in times)[len(times) // 2],
                "bytes": os.path.getsize(os.path.join(tmp, f"m_{flag}_0.bin")),
            }
        results["bit_identical"] = results["sha_mmap_True"] == results["sha_mmap_False"]
        eng.close()
        return results
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_median(case: str, label: str, overrides: dict, units, compute, bpu: int, psize: int, reps: int) -> dict:
    outs = [run_variant(case, label, overrides, units, compute, bpu, psize) for _ in range(reps)]
    base = dict(outs[0])
    base["reps"] = reps
    for k in ("wall_s", "cpu_s", "merge_wall_s"):
        base[k] = sorted(o[k] for o in outs)[len(outs) // 2]
    base["sha_ok"] = all(o["sha"] == outs[0]["sha"] for o in outs)
    return base


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "mesures" / "options.json"))
    args = ap.parse_args()
    resources_nt.lower_priority()
    rows = []
    # 1) Petits paquets génériques (micro2000) : asynchrone, coalescence, échantillonneur
    micro_units = [f"unite-{i:04d}" for i in range(2000)]
    for label, ov in [
        ("defaut", {}),
        ("sans_coalescence", {"coalesce_small": False}),
        ("sans_async_inline", {"use_async_writer": False}),
        ("sans_echantillonneur", {"use_sampler": False}),
        ("sans_prelecture", {"use_prefetch": False}),
        ("gouverneur_chaque_paquet", {"governor_refresh_s": 0.0}),
    ]:
        r = run_median("micro2000", label, ov, micro_units, concat_units, 512, 1, 3)
        rows.append(r)
        print(f"[opt micro2000] {label:28s} wall={r['wall_s']:.3f}s cpu={r['cpu_s']:.3f}s", flush=True)
    # 2) Grand intervalle ps64 : échantillonneur, gouverneur, hachage
    range_units = range(0, 65536)
    for label, ov in [
        ("defaut", {}),
        ("sans_echantillonneur", {"use_sampler": False}),
        ("gouverneur_chaque_paquet", {"governor_refresh_s": 0.0}),
        ("hachage_thread_principal", {"hash_in_writer": False}),
        ("sans_coalescence", {"coalesce_small": False}),
        ("mmap_desactive", {"use_mmap_read": False}),
    ]:
        r = run_median("range_ps64", label, ov, range_units, concat_units, 512, 64, 3)
        rows.append(r)
        print(f"[opt range_ps64] {label:28s} wall={r['wall_s']:.3f}s cpu={r['cpu_s']:.3f}s", flush=True)
    # 3) Prélecture : gros lots picklés, calcul qui dort 2 ms
    pref_units = [{"i": i, "v": "x" * 48, "k": [i, i + 1]} for i in range(8000)]
    for label, ov in [
        ("defaut_prelecture", {"use_prefetch": True}),
        ("sans_prelecture", {"use_prefetch": False}),
    ]:
        r = run_median("payload_prefetch", label, ov, pref_units, prefetch_compute, 512, 16, 2)
        rows.append(r)
        print(f"[opt prefetch] {label:28s} wall={r['wall_s']:.3f}s cpu={r['cpu_s']:.3f}s", flush=True)
    # 4) Fusion mmap vs lecture fichier
    mm = mmap_probe()
    print(f"[opt mmap] {json.dumps(mm)}", flush=True)
    # 5) Rotation des fichiers de parties
    rot_units = range(0, 256)
    tmp = tempfile.mkdtemp(prefix="opt_rot_")
    try:
        eng = AcceleratedPacketEngine(os.path.join(tmp, "w"), AccelConfig(max_packet_units=16, part_rotate_bytes=2048))
        res = eng.run("rot", rot_units,
                      lambda us: concat_units(us) * 4, 512, keep_parts=True, log_events=False)
        dest = os.path.join(tmp, "out.bin")
        sha = eng.merge_parts(dest)
        files = eng.part_file_count()
        blocks = [list(range(i, min(i + 16, 256))) for i in range(0, 256, 16)]
        expected = hashlib.sha256(b"".join(concat_units(b) * 4 for b in blocks)).hexdigest()
        rot = {"part_files": files, "packets": eng.part_count(), "sha_ok": sha == expected, "output_bytes": os.path.getsize(dest)}
        eng.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"[opt rotation] {json.dumps(rot)}", flush=True)
    out = {
        "machine": {
            "platform": sys.platform, "cpu_count": os.cpu_count(),
            "total_ram_bytes": resources_nt.mem_total_bytes(),
            "available_ram_at_end": resources_nt.mem_available_bytes(),
        },
        "ablation": rows,
        "mmap": mm,
        "rotation": rot,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = out_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["cas", "variante", "unites", "paquet", "mural_s", "cpu_s", "fusion_murale_s",
                     "paquets", "fichiers_parties", "disque_o"])
        for r in rows:
            wr.writerow([r["case"], r["variant"], r["units"], r["packet_size"],
                         round(r["wall_s"], 4), round(r["cpu_s"], 4), round(r["merge_wall_s"], 4),
                         r["packets"], r["part_files"], r["disk_workdir_bytes"]])
    print(json.dumps({"out": str(out_path), "csv": str(csv_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
