"""Verification independante de la couche accel/ (branche 7c1f8b4).

Tests : identite bit a bit moteur de reference vs accelerateur sur range/payload,
ordre des morceaux, reduction flottante ordonnee, reprise apres panne, queue
tronquee/corrompue, rotation, OOM, file vide, plage a pas negatif (limite),
bornes disque. Ecrit un JSON de mesures.

Usage (depuis agents/accelerateur-verif) :
    python scripts/verif_conception.py --out mesures/conception.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
WT = AGENT.parents[1]
WS = WT.parent
CONC = Path(os.environ.get("ACCEL_CONCEPTION_ROOT",
                           str(WS / "accelerateur-conception" / "agents" / "accelerateur-conception")))
sys.path.insert(0, str(CONC))

from accel import AcceleratedPacketEngine, AccelConfig  # noqa: E402
from accel import resources_nt  # noqa: E402
from accel.baseline_loader import load_baseline_engine  # noqa: E402


def ub(u) -> bytes:
    return hashlib.sha256(f"verif:{u}".encode("utf-8")).digest()


def concat_units(units) -> bytes:
    return b"".join(ub(u) for u in units)


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_engine(cls, cfg, wd: str, units, compute, bpu: int, dest: str, **kw):
    chunk_size = kw.pop("chunk_size", None)
    eng = cls(wd, cfg)
    try:
        res = eng.run("verif", units, compute, bpu, destination=dest, keep_parts=True,
                      log_events=False, **kw)
        chunks = list(eng.iter_parts(chunk_size or 1024 * 1024))
        return res, eng.part_count(), eng.part_file_count(), chunks
    finally:
        eng.close()


def test_synthetic(bl) -> dict:
    rows = []
    cases = [
        ("range", range(0, 300), 300, [1, 17, 64]),
        ("payload", [f"u{i}" for i in range(240)], 240, [1, 16, 64]),
        ("payload_dicts", [{"i": i, "s": "x" * (i % 13)} for i in range(120)], 120, [1, 33]),
    ]
    for kind, units, n_units, sizes in cases:
        expected = concat_units(units) if kind != "payload_dicts" else b"".join(
            ub(f"dict:{u['i']}:{u['s']}") for u in units)
        comp = (lambda us: concat_units(us)) if kind != "payload_dicts" else (
            lambda us: b"".join(ub(f"dict:{u['i']}:{u['s']}") for u in us))
        exp_sha = hashlib.sha256(expected).hexdigest()
        for ps in sizes:
            tmp = tempfile.mkdtemp(prefix="verif_syn_")
            try:
                bdir, adir = os.path.join(tmp, "b"), os.path.join(tmp, "a")
                bdest, adest = os.path.join(tmp, "b.bin"), os.path.join(tmp, "a.bin")
                res_b, pc_b, pf_b, ch_b = run_engine(
                    bl.PacketEngine, bl.EngineConfig(max_packet_units=ps), bdir, units, comp, 32, bdest)
                res_a, pc_a, pf_a, ch_a = run_engine(
                    AcceleratedPacketEngine, AccelConfig(max_packet_units=ps), adir, units, comp, 32, adest)
                data_b = open(bdest, "rb").read(); data_a = open(adest, "rb").read()
                # memes frontieres de morceaux avec chunk_size=101
                _, _, _, ch_b101 = run_engine(
                    bl.PacketEngine, bl.EngineConfig(max_packet_units=ps),
                    os.path.join(tmp, "b101"), units, comp, 32, os.path.join(tmp, "b101.bin"),
                    chunk_size=101)
                _, _, _, ch_a101 = run_engine(
                    AcceleratedPacketEngine, AccelConfig(max_packet_units=ps),
                    os.path.join(tmp, "a101"), units, comp, 32, os.path.join(tmp, "a101.bin"),
                    chunk_size=101)
                rows.append({
                    "cas": kind, "paquet": ps, "unites": n_units,
                    "paquets_ref": pc_b, "paquets_acc": pc_a,
                    "octets_ref": len(data_b), "octets_acc": len(data_a),
                    "sha_identique": hashlib.sha256(data_b).hexdigest() == hashlib.sha256(data_a).hexdigest(),
                    "contenu_identique": data_b == data_a,
                    "attendu_identique": hashlib.sha256(data_a).hexdigest() == exp_sha,
                    "chunks_101_identiques": ch_b101 == ch_a101,
                    "chunks_defaut_identiques": ch_b == ch_a,
                    "fichiers_parties_ref": pf_b, "fichiers_parties_acc": pf_a,
                    "pending_final_zero": res_a.pending_final == 0,
                })
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    return {"cas": rows, "tout_egal": all(
        r["contenu_identique"] and r["attendu_identique"] and r["sha_identique"]
        and r["chunks_101_identiques"] and r["chunks_defaut_identiques"]
        and r["pending_final_zero"] for r in rows)}


def test_range_pas_positif(bl) -> dict:
    """Plage a pas != 1 : le moteur de reference suppose pas=1 ; l'accelerateur, non."""
    tmp = tempfile.mkdtemp(prefix="verif_step_")
    try:
        units = range(5, 305, 3)  # 100 unites
        expected = concat_units(units)
        exp_sha = hashlib.sha256(expected).hexdigest()
        out = {"unites_demandees": 100, "attendu_sha": exp_sha}
        eng = AcceleratedPacketEngine(os.path.join(tmp, "a"), AccelConfig(max_packet_units=7))
        try:
            d = os.path.join(tmp, "a.bin")
            r = eng.run("step", units, concat_units, 32, destination=d, keep_parts=True, log_events=False)
            out["accel"] = {"units": int(r.units_total), "octets": os.path.getsize(d),
                            "sha_ok": sha_file(d) == exp_sha}
        except Exception as exc:
            out["accel"] = {"erreur": repr(exc)}
        finally:
            eng.close()
        eb = bl.PacketEngine(os.path.join(tmp, "b"), bl.EngineConfig(max_packet_units=7))
        try:
            db = os.path.join(tmp, "b.bin")
            rb = eb.run("step", units, concat_units, 32, destination=db, keep_parts=True, log_events=False)
            out["ref"] = {"units": int(rb.units_total), "octets": os.path.getsize(db),
                          "sha_ok": sha_file(db) == exp_sha}
        except Exception as exc:
            out["ref"] = {"erreur": repr(exc)}
        finally:
            eb.close()
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_reduce(bl) -> dict:
    rng = random.Random(20261217)
    vals = [rng.uniform(-1e12, 1e12) if i % 97 == 0 else rng.uniform(-1, 1) for i in range(6000)]
    raw = b"".join(struct.pack("<d", v) for v in vals)
    ref = 0.0
    for v in vals:
        ref += v
    bits_ref = struct.pack("<d", ref).hex()
    tmp = tempfile.mkdtemp(prefix="verif_red_")
    out = {}
    try:
        for tag, cls, cfg in (
            ("ref_ps37", bl.PacketEngine, bl.EngineConfig(max_packet_units=37)),
            ("acc_ps37", AcceleratedPacketEngine, AccelConfig(max_packet_units=37)),
            ("acc_ps501", AcceleratedPacketEngine, AccelConfig(max_packet_units=501)),
        ):
            wd = os.path.join(tmp, tag)
            eng = cls(wd, cfg)
            eng.run("red", [raw], lambda us: b"".join(us), len(raw), keep_parts=True, log_events=False)
            def step(acc, chunk):
                for (v,) in struct.iter_unpack("<d", chunk):
                    acc += v
                return acc
            acc = eng.ordered_reduce(0.0, step)
            out[tag] = {"bits": struct.pack("<d", acc).hex(), "egal": struct.pack("<d", acc).hex() == bits_ref}
            eng.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"bits_ref": bits_ref, **out, "tout_egal": all(v["egal"] for v in out.values())}


def test_reprise_failles(bl) -> dict:
    tmp = tempfile.mkdtemp(prefix="verif_fail_")
    out = {}
    try:
        units = [f"u{i}" for i in range(120)]
        expected = hashlib.sha256(concat_units(units)).hexdigest()
        wd = os.path.join(tmp, "fail")
        cfg = AccelConfig(max_packet_units=5, part_rotate_bytes=2048)
        eng = AcceleratedPacketEngine(wd, cfg)
        calls = {"n": 0}
        def failing(us):
            calls["n"] += 1
            if calls["n"] == 4:
                raise RuntimeError("panne verifiee")
            return concat_units(us)
        try:
            eng.run("p1", units, failing, 32, keep_parts=True, log_events=False)
        except RuntimeError:
            pass
        pending_fail = eng.pending_units(); parts_fail = eng.part_count(); eng.close()
        eng2 = AcceleratedPacketEngine(wd, cfg)
        dest = os.path.join(tmp, "out.bin")
        eng2.run("p2", [], lambda us: concat_units(us), 32, destination=dest,
                 keep_parts=True, log_events=False)
        pending_final = eng2.pending_units(); parts_final = eng2.part_count()
        files_final = eng2.part_file_count(); eng2.close()
        out["panne_milieu"] = {
            "pending_apres_panne": pending_fail, "parts_apres_panne": parts_fail,
            "pending_final": pending_final, "parts_final": parts_final,
            "fichiers_parties": files_final,
            "sha_ok": sha_file(dest) == expected,
            "sqlite_absent": not any(f.endswith(".sqlite") or ".sqlite-" in f for f in os.listdir(wd)),
            "journal_present": os.path.exists(os.path.join(wd, "queue.journal")),
        }
        # queue tronquee : dernier enregistrement coupe
        wd2 = os.path.join(tmp, "trunc")
        e = AcceleratedPacketEngine(wd2, AccelConfig(max_packet_units=7))
        e.run("first", units[:50], lambda us: concat_units(us), 32, keep_parts=True, log_events=False)
        e.close()
        jpath = os.path.join(wd2, "queue.journal")
        size = os.path.getsize(jpath)
        with open(jpath, "r+b") as f:
            f.truncate(max(0, size - 5))
        e2 = AcceleratedPacketEngine(wd2, AccelConfig(max_packet_units=7))
        dest2 = os.path.join(tmp, "out2.bin")
        e2.run("second", units[50:], lambda us: concat_units(us), 32, destination=dest2,
               keep_parts=True, log_events=False)
        e2.close()
        out["troncature_fin"] = {"sha_ok": sha_file(dest2) == expected}
        # queue avec octets aleatoires ajoutes
        wd3 = os.path.join(tmp, "junk")
        e3 = AcceleratedPacketEngine(wd3, AccelConfig(max_packet_units=7))
        e3.run("first", units[:50], lambda us: concat_units(us), 32, keep_parts=True, log_events=False)
        e3.close()
        with open(os.path.join(wd3, "queue.journal"), "ab") as f:
            f.write(b"ACC1\x03\x00\x00\x00\xff\xff\xff\xffjunk")
        e4 = AcceleratedPacketEngine(wd3, AccelConfig(max_packet_units=7))
        dest3 = os.path.join(tmp, "out3.bin")
        e4.run("second", units[50:], lambda us: concat_units(us), 32, destination=dest3,
               keep_parts=True, log_events=False)
        e4.close()
        out["queue_junk"] = {"sha_ok": sha_file(dest3) == expected}
        # corruption au milieu du journal (bit flip dans un enregistrement PACKET)
        wd4 = os.path.join(tmp, "mid")
        e5 = AcceleratedPacketEngine(wd4, AccelConfig(max_packet_units=5))
        e5.run("all", units[:60], lambda us: concat_units(us), 32, keep_parts=True, log_events=False)
        e5.close()
        jp4 = os.path.join(wd4, "queue.journal")
        raw = open(jp4, "rb").read()
        # trouver les enregistrements, corrompre le 2e PACKET (type 3) au milieu de son payload
        pos = 0; seen = 0; corrupt_at = None
        while pos + 13 <= len(raw):
            magic = raw[pos:pos+4]; typ = raw[pos+4]
            length = struct.unpack_from("<I", raw, pos+5)[0]; crc = struct.unpack_from("<I", raw, pos+9)[0]
            if typ == 3:
                seen += 1
                if seen == 2:
                    corrupt_at = pos + 13 + min(10, length - 1)
                    break
            pos += 13 + length
        if corrupt_at is not None:
            b = bytearray(raw); b[corrupt_at] ^= 0x01
            open(jp4, "wb").write(bytes(b))
        e6 = AcceleratedPacketEngine(wd4, AccelConfig(max_packet_units=5))
        parts_after_corrupt = e6.part_count()
        pending_after_corrupt = e6.pending_units()
        dest4 = os.path.join(tmp, "out4.bin")
        # fusion AVANT reprise : doit etre refusee (correctif)
        corruption_detectee = bool(e6.journal.corrupted)
        erreur_fusion = None
        try:
            e6.merge_parts(dest4)
        except Exception as exc:  # noqa: BLE001
            erreur_fusion = repr(exc)
        bytes_before_resume = os.path.getsize(dest4) if os.path.exists(dest4) else 0
        e6.run("suite", [], lambda us: concat_units(us), 32, destination=os.path.join(tmp, "out4b.bin"),
               keep_parts=True, log_events=False)
        e6.close()
        out["corruption_milieu"] = {
            "parts_apres_corruption": parts_after_corrupt,
            "pending_apres_corruption": pending_after_corrupt,
            "corruption_detectee": corruption_detectee,
            "fusion_refusee": erreur_fusion is not None,
            "erreur_fusion": erreur_fusion,
            "fichier_partiel_absent": bytes_before_resume == 0,
            "octets_fusion_avant_reprise": bytes_before_resume,
            "sha_final_apres_reprise_ok": sha_file(os.path.join(tmp, "out4b.bin")) == hashlib.sha256(
                concat_units(units[:60])).hexdigest(),
        }
        # OOM : compute leve MemoryError une fois -> paquet reduit, sortie identique
        wd5 = os.path.join(tmp, "oom")
        cfg5 = AccelConfig(max_packet_units=16)
        e7 = AcceleratedPacketEngine(wd5, cfg5)
        st = {"n": 0}
        def oom_once(us):
            st["n"] += 1
            if st["n"] == 1:
                raise MemoryError("simulation")
            return concat_units(us)
        d5 = os.path.join(tmp, "oom.bin")
        r5 = e7.run("oom", units[:40], oom_once, 32, destination=d5, keep_parts=True, log_events=False)
        e7.close()
        out["oom"] = {"oom_retries": int(r5.oom_retries), "sha_ok": sha_file(d5) == hashlib.sha256(
            concat_units(units[:40])).hexdigest(), "parts": e7.part_count() if False else int(r5.packets)}
        # file vide
        wd6 = os.path.join(tmp, "vide")
        e8 = AcceleratedPacketEngine(wd6, AccelConfig())
        d6 = os.path.join(tmp, "vide.bin")
        r6 = e8.run("vide", [], lambda us: b"", 32, destination=d6, keep_parts=True, log_events=False)
        e8.close()
        out["file_vide"] = {"sha_ok": sha_file(d6) == hashlib.sha256(b"").hexdigest(),
                            "units": int(r6.units_total), "pending": int(r6.pending_final)}
        # plage a pas negatif : cas non supporte (a verifier pour les deux moteurs)
        out["pas_negatif"] = {"attendu_unites": 10}
        wd7 = os.path.join(tmp, "neg")
        e9 = AcceleratedPacketEngine(wd7, AccelConfig(max_packet_units=3))
        d7 = os.path.join(tmp, "neg.bin")
        try:
            r7 = e9.run("neg", range(10, 0, -1), lambda us: concat_units(us), 32,
                        destination=d7, keep_parts=True, log_events=False)
            out["pas_negatif"]["accel"] = {"units": int(r7.units_total),
                                           "octets": os.path.getsize(d7)}
        except Exception as exc:
            out["pas_negatif"]["accel"] = {"erreur": repr(exc)}
        finally:
            e9.close()
        wdb = os.path.join(tmp, "negb")
        eb = bl.PacketEngine(wdb, bl.EngineConfig(max_packet_units=3))
        db = os.path.join(tmp, "negb.bin")
        try:
            rb = eb.run("neg", range(10, 0, -1), lambda us: concat_units(us), 32,
                        destination=db, keep_parts=True, log_events=False)
            out["pas_negatif"]["ref"] = {"units": int(rb.units_total),
                                         "octets": os.path.getsize(db)}
        except Exception as exc:
            out["pas_negatif"]["ref"] = {"erreur": repr(exc)}
        finally:
            eb.close()
        # garde disque : quota trop petit -> DiskLimitExceeded avant calcul
        wd8 = os.path.join(tmp, "disk")
        e10 = AcceleratedPacketEngine(wd8, AccelConfig(disk_quota_bytes=2000, disk_reserve_bytes=1000))
        try:
            e10.run("disk", range(0, 100), lambda us: concat_units(us), 32,
                    keep_parts=True, log_events=False, disk_bytes_per_unit=20)
            disk_ok = False; disk_msg = ""
        except Exception as exc:
            disk_ok = type(exc).__name__ == "DiskLimitExceeded"; disk_msg = str(exc)
        e10.close()
        out["garde_disque"] = {"leve_DiskLimitExceeded": disk_ok, "message": disk_msg[:200]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def test_rotation(bl) -> dict:
    tmp = tempfile.mkdtemp(prefix="verif_rot_")
    try:
        units = range(0, 256)
        out = {}
        for tag, cls, cfg in (
            ("ref", bl.PacketEngine, bl.EngineConfig(max_packet_units=16, part_rotate_bytes=2048)),
            ("acc", AcceleratedPacketEngine, AccelConfig(max_packet_units=16, part_rotate_bytes=2048)),
        ):
            wd = os.path.join(tmp, tag)
            dest = os.path.join(tmp, f"{tag}.bin")
            eng = cls(wd, cfg)
            res = eng.run("rot", units, lambda us: concat_units(us) * 4, 512,
                          destination=dest, keep_parts=True, log_events=False)
            chunks = list(eng.iter_parts(777))
            out[tag] = {"fichiers": eng.part_file_count(), "parts": eng.part_count(),
                        "sha": sha_file(dest), "chunks_777": hashlib.sha256(b"".join(
                            hashlib.sha256(c).digest() for c in chunks)).hexdigest(),
                        "nb_chunks": len(chunks)}
            eng.close()
        out["tout_egal"] = (out["ref"]["sha"] == out["acc"]["sha"]
                            and out["ref"]["chunks_777"] == out["acc"]["chunks_777"])
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(AGENT / "mesures" / "conception.json"))
    args = ap.parse_args()
    resources_nt.lower_priority()
    t_all = time.time()
    bl = load_baseline_engine()
    res = {
        "machine": {"platform": sys.platform, "cpu_count": os.cpu_count(),
                    "ram_total_bytes": resources_nt.mem_total_bytes(),
                    "ram_available_bytes": resources_nt.mem_available_bytes()},
        "moteur_reference_module": str(bl.__file__),
    }
    res["synthetique"] = test_synthetic(bl)
    print("[synthetique]", res["synthetique"]["tout_egal"], flush=True)
    if not res["synthetique"]["tout_egal"]:
        print(json.dumps([r for r in res["synthetique"]["cas"] if not (
            r["contenu_identique"] and r["attendu_identique"] and r["chunks_101_identiques"]
            and r["chunks_defaut_identiques"] and r["pending_final_zero"])], ensure_ascii=False, indent=2), flush=True)
    res["range_pas_positif"] = test_range_pas_positif(bl)
    print("[range_pas_positif]", json.dumps(res["range_pas_positif"], ensure_ascii=False), flush=True)
    res["reduction"] = test_reduce(bl)
    print("[reduction]", res["reduction"]["tout_egal"], flush=True)
    res["reprise_failles"] = test_reprise_failles(bl)
    print("[reprise_failles]", json.dumps(res["reprise_failles"], ensure_ascii=False), flush=True)
    res["rotation"] = test_rotation(bl)
    print("[rotation]", res["rotation"]["tout_egal"], res["rotation"]["acc"]["fichiers"], flush=True)
    res["secondes_total"] = time.time() - t_all
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[verif_conception] ecrit {out} en {res['secondes_total']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
