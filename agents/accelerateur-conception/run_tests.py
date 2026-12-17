"""Tests d'invariance bit à bit : moteur de paquets + pas réels du socle.

Usage (depuis agents/accelerateur-conception) :
    python run_tests.py [--skip-socle] [--out mesures/invariance.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from accel import AcceleratedPacketEngine, AccelConfig  # noqa: E402
from accel.baseline_loader import load_baseline_engine  # noqa: E402
from accel import resources_nt  # noqa: E402


def _sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _synthetic_unit_bytes(unit) -> bytes:
    return hashlib.sha256(str(unit).encode("utf-8")).digest()


def _concat_units(units) -> bytes:
    return b"".join(_synthetic_unit_bytes(u) for u in units)


def _run_packets(engine_cls, cfg, workdir: str, units, bpu: int, compute, dest: str):
    os.makedirs(workdir, exist_ok=True)
    eng = engine_cls(workdir, cfg)
    try:
        res = eng.run("test", units, compute, bpu, destination=dest, keep_parts=True, log_events=False)
        return res, eng.part_count(), eng.part_file_count()
    finally:
        eng.close()


def _measure_us(fn, n: int) -> tuple[float, float]:
    c0 = time.process_time()
    w0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.process_time() - c0) / n * 1e6, (time.perf_counter() - w0) / n * 1e6


def test_resources_cost() -> dict:
    rss_cpu, rss_wall = _measure_us(resources_nt.current_rss_bytes, 20000)
    mem_cpu, mem_wall = _measure_us(resources_nt.mem_available_bytes, 20000)
    peak_cpu, peak_wall = _measure_us(resources_nt.peak_rss_bytes, 20000)
    meter = resources_nt.CpuMeter()
    cpu_cpu, cpu_wall = _measure_us(meter.sample, 3000)
    ps = {}
    try:
        import psutil

        p = psutil.Process()
        pc, pw = _measure_us(lambda: p.memory_info().rss, 20000)
        ps["psutil_rss_cpu_us"] = pc
        ps["psutil_rss_wall_us"] = pw
        vc, vw = _measure_us(lambda: psutil.virtual_memory().available, 3000)
        ps["psutil_avail_cpu_us"] = vc
        ps["psutil_avail_wall_us"] = vw
    except Exception:
        pass
    return {
        "win32_rss_cpu_us": rss_cpu,
        "win32_rss_wall_us": rss_wall,
        "win32_peak_cpu_us": peak_cpu,
        "win32_peak_wall_us": peak_wall,
        "win32_avail_cpu_us": mem_cpu,
        "win32_avail_wall_us": mem_wall,
        "win32_cpu_cpu_us": cpu_cpu,
        "win32_cpu_wall_us": cpu_wall,
        **ps,
    }


def test_synthetic() -> list[dict]:
    bl = load_baseline_engine()
    rows = []
    cases = [
        # (kind, N, packet_size, scale_work)
        ("range", 300, 64, 0),
        ("range", 300, 128, 0),
        ("payload", 240, 1, 0),
        ("payload", 240, 17, 0),
    ]
    for kind, n_units, psize, _ in cases:
        if kind == "range":
            units = range(0, n_units)
            expected = _concat_units(units)
        else:
            units = [f"unite-{i:04d}" for i in range(n_units)]
            expected = _concat_units(units)
        expected_sha = hashlib.sha256(expected).hexdigest()
        bpu = 32
        tmp = tempfile.mkdtemp(prefix="accel_test_")
        try:
            # référence
            cfg_b = bl.EngineConfig(max_packet_units=psize)
            dest_b = os.path.join(tmp, "base_out.bin")
            res_b, pc_b, pf_b = _run_packets(
                bl.PacketEngine, cfg_b, os.path.join(tmp, "b"), units, bpu,
                lambda us: _concat_units(us), dest_b,
            )
            cfg_a = AccelConfig(max_packet_units=psize)
            dest_a = os.path.join(tmp, "accel_out.bin")
            res_a, pc_a, pf_a = _run_packets(
                AcceleratedPacketEngine, cfg_a, os.path.join(tmp, "a"), units, bpu,
                lambda us: _concat_units(us), dest_a,
            )
            sha_b = _sha_file(dest_b)
            sha_a = _sha_file(dest_a)
            rows.append({
                "case": f"{kind}_n{n_units}_ps{psize}",
                "units": n_units,
                "packet_units": psize,
                "packets_baseline": pc_b,
                "packets_accel": pc_a,
                "part_files_baseline": pf_b,
                "part_files_accel": pf_a,
                "sha_expected": expected_sha,
                "sha_baseline": sha_b,
                "sha_accel": sha_a,
                "bit_identical": sha_a == sha_b == expected_sha,
            })
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return rows


def test_ordered_reduce() -> dict:
    bl = load_baseline_engine()
    rng = random.Random(12345)
    n = 6000
    vals = []
    for i in range(n):
        # valeurs variées, dont de petits ajouts après de grands nombres
        if i % 97 == 0:
            vals.append(rng.uniform(-1e12, 1e12))
        else:
            vals.append(rng.uniform(-1.0, 1.0))
    raw = b"".join(struct.pack("<d", v) for v in vals)
    # somme de référence strictement séquentielle
    ref = 0.0
    for v in vals:
        ref += v
    ref_bits = struct.pack("<d", ref).hex()
    out = {"n_values": n, "reference_bits": ref_bits}
    tmp = tempfile.mkdtemp(prefix="accel_red_")
    try:
        out["engines"] = {}
        for tag, cls, cfg in (
            ("baseline", bl.PacketEngine, bl.EngineConfig(max_packet_units=37)),
            ("accel_ps37", AcceleratedPacketEngine, AccelConfig(max_packet_units=37)),
            ("accel_ps501", AcceleratedPacketEngine, AccelConfig(max_packet_units=501)),
        ):
            wd = os.path.join(tmp, tag)
            eng = cls(wd, cfg)
            eng.run("red", [raw], lambda us: b"".join(us), len(raw), keep_parts=True, log_events=False)
            # step: ajoute CHAQUE float dans l'ordre exact du flux d'octets
            def step(acc, chunk):
                for (v,) in struct.iter_unpack("<d", chunk):
                    acc += v
                return acc

            acc = eng.ordered_reduce(0.0, step)
            bits = struct.pack("<d", acc).hex()
            eng.close()
            out["engines"][tag] = {"bits": bits, "equal": bits == ref_bits}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out["all_equal"] = all(v["equal"] for v in out["engines"].values())
    return out


def test_resume_and_rotation() -> dict:
    bl = load_baseline_engine()
    out = {}
    n = 120
    units = [f"u{i}" for i in range(n)]
    expected = hashlib.sha256(_concat_units(units)).hexdigest()
    # 1) reprise après échec au 4e paquet (paquets de 5), avec rotation 2 Ko
    tmp = tempfile.mkdtemp(prefix="accel_resume_")
    try:
        wd = os.path.join(tmp, "a")
        cfg = AccelConfig(max_packet_units=5, part_rotate_bytes=2048)
        eng = AcceleratedPacketEngine(wd, cfg)
        calls = {"n": 0}

        def failing_compute(us):
            calls["n"] += 1
            if calls["n"] == 4:
                raise RuntimeError("panne simulée au 4e paquet")
            return _concat_units(us)

        try:
            eng.run("part1", units, failing_compute, 32, keep_parts=True, log_events=False)
        except RuntimeError:
            pass
        pending_after_fail = eng.pending_units()
        parts_after_fail = eng.part_count()
        eng.close()
        # réouverture neuve : reprise depuis le journal
        eng2 = AcceleratedPacketEngine(wd, cfg)
        dest = os.path.join(tmp, "out.bin")
        res2 = eng2.run("part2", [], lambda us: _concat_units(us), 32,
                        destination=dest, keep_parts=True, log_events=False)
        pending_final = eng2.pending_units()
        part_files = eng2.part_file_count()
        parts_final = eng2.part_count()
        eng2.close()
        sha = _sha_file(dest)
        out["resume_after_error"] = {
            "pending_after_fail": pending_after_fail,
            "parts_after_fail": parts_after_fail,
            "pending_final": pending_final,
            "parts_final": parts_final,
            "part_files": part_files,
            "sha": sha,
            "bit_identical": sha == expected,
        }
        # 2) queue tronquée / corrompue en fin de journal
        wd2 = os.path.join(tmp, "b")
        eng3 = AcceleratedPacketEngine(wd2, AccelConfig(max_packet_units=7))
        eng3.run("first", units[:50], lambda us: _concat_units(us), 32, keep_parts=True, log_events=False)
        eng3.close()
        with open(os.path.join(wd2, "queue.journal"), "ab") as f:
            f.write(b"ACC1\x03\x00\x00\x00\xff\xff\xff\xffpartial-junk")
        eng4 = AcceleratedPacketEngine(wd2, AccelConfig(max_packet_units=7))
        dest2 = os.path.join(tmp, "out2.bin")
        eng4.run("second", units[50:], lambda us: _concat_units(us), 32,
                 destination=dest2, keep_parts=True, log_events=False)
        eng4.close()
        sha2 = _sha_file(dest2)
        out["truncated_tail"] = {
            "sha": sha2,
            "bit_identical": sha2 == expected,
        }
        # 3) réduction flottante reprise : somme identique avant/après reprise
        vals = [random.Random(7).uniform(-1000, 1000) for _ in range(300)]
        raw = b"".join(struct.pack("<d", v) for v in vals)
        wd3 = os.path.join(tmp, "c")
        e = AcceleratedPacketEngine(wd3, AccelConfig(max_packet_units=13))
        e.run("r", [raw], lambda us: b"".join(us), len(raw), keep_parts=True, log_events=False)
        ref = 0.0
        for v in vals:
            ref += v

        def step(acc, chunk):
            for (v,) in struct.iter_unpack("<d", chunk):
                acc += v
            return acc

        a1 = e.ordered_reduce(0.0, step)
        e.close()
        e2 = AcceleratedPacketEngine(wd3, AccelConfig(max_packet_units=13))
        a2 = e2.ordered_reduce(0.0, step)
        e2.close()
        out["reduce_resume"] = {
            "equal_bits": struct.pack("<d", a1).hex() == struct.pack("<d", a2).hex() == struct.pack("<d", ref).hex()
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out["bit_identical"] = (
        out["resume_after_error"]["bit_identical"]
        and out["truncated_tail"]["bit_identical"]
        and out["reduce_resume"]["equal_bits"]
    )
    return out


def test_negative_step_refused() -> dict:
    """Une plage a pas negatif doit etre refusee proprement (pas de faux resultat)."""
    tmp = tempfile.mkdtemp(prefix="accel_neg_")
    try:
        wd = os.path.join(tmp, "a")
        eng = AcceleratedPacketEngine(wd, AccelConfig(max_packet_units=3))
        dest = os.path.join(tmp, "neg.bin")
        erreur = None
        try:
            eng.run("neg", range(10, 0, -1), lambda us: _concat_units(us), 32,
                    destination=dest, keep_parts=True, log_events=False)
        except Exception as exc:  # noqa: BLE001
            erreur = {"type": type(exc).__name__, "message": str(exc)}
        pending = eng.pending_units()
        parts = eng.part_count()
        eng.close()
        return {
            "refuse": erreur is not None and erreur["type"] == "ValueError",
            "erreur": erreur,
            "aucune_partie": parts == 0,
            "pending_zero": pending == 0,
            "fichier_absent": not os.path.exists(dest),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_corrupt_journal_merge_refused() -> dict:
    """Corruption au milieu du journal : fusion/lecture refusees, reprise complete OK."""
    tmp = tempfile.mkdtemp(prefix="accel_corrupt_")
    try:
        units = [f"u{i}" for i in range(60)]
        expected = hashlib.sha256(_concat_units(units)).hexdigest()
        wd = os.path.join(tmp, "mid")
        eng = AcceleratedPacketEngine(wd, AccelConfig(max_packet_units=5))
        eng.run("all", units, lambda us: _concat_units(us), 32,
                keep_parts=True, log_events=False)
        eng.close()
        jpath = os.path.join(wd, "queue.journal")
        raw = open(jpath, "rb").read()
        pos = 0
        seen = 0
        corrupt_at = None
        while pos + 13 <= len(raw):
            typ = raw[pos + 4]
            length = struct.unpack_from("<I", raw, pos + 5)[0]
            if typ == 3:
                seen += 1
                if seen == 2:
                    corrupt_at = pos + 13 + min(10, length - 1)
                    break
            pos += 13 + length
        b = bytearray(raw)
        b[corrupt_at] ^= 0x01
        with open(jpath, "wb") as f:
            f.write(bytes(b))

        eng2 = AcceleratedPacketEngine(wd, AccelConfig(max_packet_units=5))
        dest = os.path.join(tmp, "avant.bin")
        erreurs = {}
        for nom, fn in (
            ("merge", lambda: eng2.merge_parts(dest)),
            ("iter", lambda: list(eng2.iter_parts())),
            ("reduce", lambda: eng2.ordered_reduce(0, lambda a, c: a + len(c))),
        ):
            try:
                fn()
                erreurs[nom] = None
            except Exception as exc:  # noqa: BLE001
                erreurs[nom] = type(exc).__name__
        corruption = bool(eng2.journal.corrupted)
        pending = eng2.pending_units()
        # reprise complete : les unites restantes sont recalculees
        dest2 = os.path.join(tmp, "apres.bin")
        eng2.run("suite", [], lambda us: _concat_units(us), 32,
                 destination=dest2, keep_parts=True, log_events=False)
        pending_final = eng2.pending_units()
        eng2.close()
        sha_ok = _sha_file(dest2) == expected
        return {
            "corruption_detectee": corruption,
            "pending_apres_corruption": pending,
            "fusion_refusee": erreurs["merge"] == "RuntimeError",
            "lecture_refusee": erreurs["iter"] == "RuntimeError",
            "reduction_refusee": erreurs["reduce"] == "RuntimeError",
            "fichier_partiel_absent": not os.path.exists(dest),
            "reprise_complete_ok": sha_ok and pending_final == 0,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_linux_vmhwm_parser() -> dict:
    """Relecture du parseur VmHWM Linux sur un faux fichier status."""
    tmp = tempfile.mkdtemp(prefix="accel_vmhwm_")
    try:
        p = os.path.join(tmp, "status")
        with open(p, "w", encoding="ascii") as f:
            f.write("Name:\tpython\nVmPeak:\t 1000 kB\nVmHWM:\t 123456 kB\nVmRSS:\t 120000 kB\n")
        val = resources_nt.linux_vmhwm_bytes(p)
        return {"valeur": val, "ok": val == 123456 * 1024}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_socle_steps() -> dict:
    import torch

    torch.set_num_threads(1)
    from accel import socle_common as sc

    t0 = time.time()
    tok, data = sc.load_inputs()
    base_model, _payload = sc.load_saved_base(0)
    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    del base_model
    bl = load_baseline_engine()
    steps = [2801, 2802]
    out: dict = {"steps": steps, "runs": {}}

    def fresh_model():
        m = sc.build_model(0)
        m.load_state_dict(base_state, strict=True)
        return m

    def run_direct():
        m = fresh_model()
        opt = sc.make_optimizer(m)
        losses = []
        snaps = []
        per_step = []
        for st in steps:
            t = time.perf_counter()
            loss, gnorm, timings = sc.one_step(m, opt, data, st, seed=0)
            per_step.append({"step": st, "step_s": time.perf_counter() - t, **timings})
            losses.append(float(loss))
            snaps.append(sc.canonical_state_bytes(m))
        h, nb = sc.canonical_state_hash(m)
        merged = b"".join(snaps)
        return {
            "loss_hex": [float(x).hex() for x in losses],
            "state_sha256": h,
            "state_bytes": nb,
            "snapshots_sha256": hashlib.sha256(merged).hexdigest(),
            "merged": merged,
            "per_step": per_step,
        }

    def run_engine(engine_cls, cfg, tag, psize):
        wd = tempfile.mkdtemp(prefix=f"accel_socle_{tag}_")
        try:
            m = fresh_model()
            opt = sc.make_optimizer(m)
            losses: list[float] = []
            x_shas: list[str] = []

            def compute(units):
                parts = []
                for st in list(units):
                    loss, gnorm, _tim = sc.one_step(m, opt, data, int(st), seed=0)
                    losses.append(float(loss))
                    snap = sc.canonical_state_bytes(m)
                    x_shas.append(hashlib.sha256(snap).hexdigest())
                    parts.append(snap)
                return b"".join(parts)

            state_bytes = 605538 * 4 + 60000
            dest = os.path.join(wd, "merged.bin")
            eng = engine_cls(wd, cfg)
            try:
                t = time.perf_counter()
                res = eng.run("socle", range(steps[0], steps[-1] + 1), compute, state_bytes,
                              destination=dest, keep_parts=True, log_events=False)
                wall = time.perf_counter() - t
                pcount = eng.part_count()
                pfiles = eng.part_file_count()
            finally:
                eng.close()
            h, nb = sc.canonical_state_hash(m)
            return {
                "loss_hex": [float(x).hex() for x in losses],
                "state_sha256": h,
                "state_bytes": nb,
                "snapshots_sha256": _sha_file(dest),
                "merged": open(dest, "rb").read(),
                "packet_size": psize,
                "packets": pcount,
                "part_files": pfiles,
                "packets_measured": res.packets,
                "part_files_measured": res.part_file_count if hasattr(res, "part_file_count") else pfiles,
                "total_s": wall,
                "compute_s": res.compute_s,
            }
        finally:
            shutil.rmtree(wd, ignore_errors=True)

    ref = run_direct()
    out["runs"]["direct"] = {k: v for k, v in ref.items() if k != "merged"}
    for tag, cls, cfg, psize in [
        ("baseline_ps1", bl.PacketEngine, bl.EngineConfig(max_packet_units=1), 1),
        ("accel_ps1", AcceleratedPacketEngine, AccelConfig(max_packet_units=1), 1),
        ("accel_ps2", AcceleratedPacketEngine, AccelConfig(max_packet_units=2), 2),
    ]:
        r = run_engine(cls, cfg, tag, psize)
        equal = (
            r["state_sha256"] == ref["state_sha256"]
            and r["snapshots_sha256"] == ref["snapshots_sha256"]
            and r["merged"] == ref["merged"]
            and r["loss_hex"] == ref["loss_hex"]
        )
        out["runs"][tag] = {k: v for k, v in r.items() if k not in ("merged",)} | {"bit_identical": equal}
    out["bit_identical"] = all(
        v.get("bit_identical", True) for v in out["runs"].values() if isinstance(v, dict)
    ) and out["runs"]["direct"]["state_sha256"] == ref["state_sha256"]
    out["seconds"] = time.time() - t0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "mesures" / "invariance.json"))
    ap.add_argument("--skip-socle", action="store_true")
    args = ap.parse_args()
    torch = None
    try:
        import torch  # noqa: F401

        torch = sys.modules["torch"]
        torch.set_num_threads(1)
    except Exception:
        pass
    resources_nt.lower_priority()
    out: dict = {}
    t0 = time.time()
    out["resources_cost"] = test_resources_cost()
    print("[test] resources ok", flush=True)
    out["synthetic"] = test_synthetic()
    print("[test] synthetic ok", flush=True)
    out["ordered_reduce"] = test_ordered_reduce()
    print("[test] ordered_reduce ok", flush=True)
    out["resume"] = test_resume_and_rotation()
    print("[test] resume ok", flush=True)
    out["pas_negatif"] = test_negative_step_refused()
    print("[test] pas_negatif", out["pas_negatif"], flush=True)
    out["corruption_journal"] = test_corrupt_journal_merge_refused()
    print("[test] corruption_journal", out["corruption_journal"], flush=True)
    out["linux_vmhwm"] = test_linux_vmhwm_parser()
    print("[test] linux_vmhwm", out["linux_vmhwm"], flush=True)
    if not args.skip_socle:
        out["socle"] = test_socle_steps()
        print("[test] socle ok", flush=True)
    else:
        out["socle"] = {"skipped": True}
    out["seconds"] = time.time() - t0
    out["checks"] = {
        "synthetic": all(r["bit_identical"] for r in out["synthetic"]),
        "ordered_reduce": out["ordered_reduce"]["all_equal"],
        "resume": out["resume"]["bit_identical"],
        "pas_negatif": bool(out["pas_negatif"]["refuse"] and out["pas_negatif"]["aucune_partie"]
                            and out["pas_negatif"]["pending_zero"] and out["pas_negatif"]["fichier_absent"]),
        "corruption_journal": bool(
            out["corruption_journal"]["corruption_detectee"]
            and out["corruption_journal"]["fusion_refusee"]
            and out["corruption_journal"]["lecture_refusee"]
            and out["corruption_journal"]["reduction_refusee"]
            and out["corruption_journal"]["fichier_partiel_absent"]
            and out["corruption_journal"]["reprise_complete_ok"]),
        "linux_vmhwm": bool(out["linux_vmhwm"]["ok"]),
        "socle": out["socle"].get("bit_identical", None) if not args.skip_socle else None,
    }
    out["all_passed"] = bool(
        out["checks"]["synthetic"]
        and out["checks"]["ordered_reduce"]
        and out["checks"]["resume"]
        and out["checks"]["pas_negatif"]
        and out["checks"]["corruption_journal"]
        and out["checks"]["linux_vmhwm"]
        and (args.skip_socle or out["checks"]["socle"])
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("checks", "all_passed", "seconds")}, ensure_ascii=False, indent=2), flush=True)
    return 0 if out["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
