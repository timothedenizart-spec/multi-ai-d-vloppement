"""Controles moteur : ordre exact des additions, gros paquets, garde-fou disque,
garde memoire (seuil reduit), reprise, invariance sur paquets forces.

Executable seul : python controles.py [--dir runs/controles] [--out mesures/controles.json]
Les tests pytest (tests_etapes.py) appellent les memes fonctions.
"""

import argparse
import json
import os
import shutil
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import brick  # noqa: E402

CAP = brick.CAP_BYTES
SAFETY = brick.SAFETY_FRACTION


def _engine():
    brick.ensure_paquet_paths()
    import resources  # noqa: F401
    import engine as peng
    return peng


def _fresh(path):
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    return path


def controle_ordre_reduction(base):
    """1025 termes [1.0] + [1e-16]*1024, paquets de 4 (257 paquets)."""
    peng = _engine()
    wd = _fresh(os.path.join(base, "ordre_reduction"))
    cfg = peng.EngineConfig(measured_cap_bytes=CAP, safety_fraction=SAFETY, max_packet_units=4)
    terms = [1.0] + [1e-16] * 1024

    def compute(units):
        return b"".join(struct.pack("<d", v) for v in units)

    eng = peng.PacketEngine(wd, cfg)
    try:
        res = eng.run("ordre", terms, compute, 8, keep_parts=True, log_events=False)
        part_files = eng.part_file_count()

        def step(acc, chunk):
            for off in range(0, len(chunk), 8):
                acc += struct.unpack("<d", chunk[off : off + 8])[0]
            return acc

        ordonne = eng.ordered_reduce(0.0, step)
        # naif : sommer chaque paquet, puis sommer les paquets
        naif = 0.0
        for path, offset, nbytes in eng.conn.execute(
            "SELECT path, offset, nbytes FROM parts ORDER BY id"
        ).fetchall():
            with open(path, "rb") as fh:
                fh.seek(int(offset))
                data = fh.read(int(nbytes))
            g = 0.0
            for off in range(0, len(data), 8):
                g += struct.unpack("<d", data[off : off + 8])[0]
            naif += g
    finally:
        eng.close()
    direct = 0.0
    for v in terms:
        direct += v
    bits = lambda x: struct.pack(">d", x).hex()
    return {
        "termes": len(terms),
        "paquets": int(res.packets),
        "fichiers_de_parties": int(part_files),
        "direct_bits": bits(direct),
        "ordonne_bits": bits(ordonne),
        "naif_groupe_bits": bits(naif),
        "ordonne_identique_au_direct": bits(ordonne) == bits(direct),
        "naif_groupe_different": bits(naif) != bits(direct),
        "fichier_unique": bool(part_files == 1),
    }


def controle_garde_disque(base):
    """Quota 544 000 octets = 2 000 lignes x 272 o : 2 000 accepte, 2 001 refuse avant calcul."""
    peng = _engine()

    def make(wd, quota):
        cfg = peng.EngineConfig(
            measured_cap_bytes=CAP, safety_fraction=SAFETY,
            disk_quota_bytes=quota, disk_reserve_bytes=0,
        )
        return peng.PacketEngine(wd, cfg)

    wd_ok = _fresh(os.path.join(base, "garde_disque_ok"))
    eng = make(wd_ok, 544_000)
    try:
        res = eng.run(
            "garde_ok", range(2000),
            lambda units: b"x" * (272 * len(units)), 272,
            destination=os.path.join(base, "garde_disque_ok.bin"),
            keep_parts=True, log_events=False, disk_bytes_per_unit=272,
        )
        ok = {
            "accepte": True,
            "unites": int(res.units_total),
            "paquets": int(res.packets),
            "paquet_max_unites": int(res.max_packet_units),
            "fichiers_de_parties": int(eng.part_file_count()),
            "octets_sortie": int(res.disk_output_bytes),
            "sha_sortie": res.output_sha256,
            "sha_attendu": __import__("hashlib").sha256(b"x" * 544_000).hexdigest(),
            "gros_paquet_unique": bool(res.packets == 1 and res.max_packet_units == 2000),
        }
        ok["sha_identique"] = bool(ok["sha_sortie"] == ok["sha_attendu"])
    finally:
        eng.close()

    wd_no = _fresh(os.path.join(base, "garde_disque_refus"))
    eng = make(wd_no, 544_000)
    refus = {"accepte": False}
    try:
        try:
            eng.run(
                "garde_refus", range(2001),
                lambda units: b"x" * (272 * len(units)), 272,
                keep_parts=True, log_events=False, disk_bytes_per_unit=272,
            )
            refus["erreur"] = None
        except peng.DiskLimitExceeded as e:
            refus = {
                "accepte": False,
                "erreur": type(e).__name__,
                "message": str(e),
                "required_bytes": int(e.required_bytes),
                "available_bytes": int(e.available_bytes),
                "max_units": int(e.max_units),
                "units_requested": int(e.units_requested),
                "pending_units": int(e.pending_units),
                "file_intacte": int(eng.pending_units()),
                "parties_ecrites": int(eng.part_count()),
                "fichiers_parti_ecrits": len(os.listdir(os.path.join(wd_no, "parts"))),
                "refuse_avant_calcul": bool(e.required_bytes == 544_272 and e.available_bytes == 544_000
                                            and e.max_units == 2000 and e.units_requested == 2001),
            }
    finally:
        eng.close()
    return {"accepte_2000": ok, "refuse_2001": refus}


def controle_garde_memoire(base):
    """Garde a seuil reduit (120 Mo) : un worker qui alloue 300 Mo doit etre tue avant."""
    from pulse_essaim.engine import _load_trace, run_plan

    run_dir = _fresh(os.path.join(base, "garde_memoire"))
    guard = 120_000_000
    plan = {
        "name": "controle_garde_memoire",
        "run_dir": run_dir,
        "guard_bytes": guard,
        "stages": [{
            "id": "alloc", "label": "allocation volontaire 300 Mo (test garde)",
            "module": "stages_test", "func": "alloc_probe",
            "args": {"mb": 300, "hold_s": 0.3},
            "inputs": {}, "outputs": ["probe.json"], "free_inputs": False,
        }],
    }
    summary = run_plan(plan, quiet=True)
    rows = _load_trace(os.path.join(run_dir, "trace.jsonl"))
    row = rows[-1] if rows else {}
    return {
        "seuil_garde_bytes": guard,
        "statut": row.get("status"),
        "failed_stage": summary.get("failed_stage"),
        "pic_enfant_bytes": int(row.get("child_peak_rss") or 0),
        "tue_par_garde": bool(row.get("killed_by_guard", False)),
        "exitcode": row.get("exitcode"),
        "garde_interne_declenchee": bool(row.get("guard_tripped", False)),
        "sortie_absente": not os.path.exists(os.path.join(run_dir, "ckpt", "alloc", "probe.json")),
        "garde_ok": bool(row.get("status") == "guard_killed"),
    }


def controle_reprise_generique(base):
    from pulse_essaim.engine import _load_trace, run_plan
    from pulse_essaim import ckpt

    run_dir = _fresh(os.path.join(base, "reprise_generique"))
    stages = [
        {"id": "emit_a", "module": "stages_test", "func": "emit", "args": {"value": 1},
         "inputs": {}, "outputs": ["emit.json"], "free_inputs": False},
        {"id": "emit_b", "module": "stages_test", "func": "emit", "args": {"value": 2},
         "inputs": {"prev": "ckpt/emit_a/emit.json"}, "outputs": ["emit.json"], "free_inputs": False},
        {"id": "emit_c", "module": "stages_test", "func": "emit", "args": {"value": 3},
         "inputs": {"prev": "ckpt/emit_b/emit.json"}, "outputs": ["emit.json"], "free_inputs": False},
    ]
    plan = {"name": "reprise_generique", "run_dir": run_dir, "guard_bytes": 5_800_000_000, "stages": stages}
    s1 = run_plan(plan, quiet=True)
    first = ckpt.load_json(os.path.join(run_dir, "ckpt/emit_c/emit.json"))
    os.remove(os.path.join(run_dir, "ckpt/emit_c/emit.json"))
    s2 = run_plan(plan, quiet=True)
    rows = _load_trace(os.path.join(run_dir, "trace.jsonl"))
    resumed = [r["stage_id"] for r in rows if r.get("resumed")]
    last = rows[-1]
    final = ckpt.load_json(os.path.join(run_dir, "ckpt/emit_c/emit.json"))
    return {
        "premiere_passe_ok": s1.get("failed_stage") is None and first.get("value") == 6,
        "resumed": resumed,
        "etapes_sautees": sorted(set(resumed)),
        "derniere_etape_ok": last.get("status") == "ok" and last.get("stage_id") == "emit_c" and not last.get("resumed"),
        "valeur_finale": final.get("value"),
        "reprise_ok": bool(
            s2.get("failed_stage") is None and final.get("value") == 6
            and sorted(set(resumed)) == ["emit_a", "emit_b"]
            and last.get("stage_id") == "emit_c" and not last.get("resumed")
        ),
    }


def controle_invariance_paquets_forces(base):
    """Paquets forces (2 unites par paquet) : sorties identiques au bit pres au direct."""
    import torch

    from pulse.jepa import JepaModule
    from pulse.model import TinyLM

    brick.setup_threads(2)
    torch.manual_seed(0)
    lm = TinyLM(64, d_model=32, n_layer=1, n_head=4, ctx=128)
    jepa = JepaModule(64, d_latent=16, ctx=128, split=64, seg=8, horizons=(1, 4, 8), d_in=32)
    g = np.random.default_rng(0)
    eval_batches = [g.integers(0, 64, size=(4, 129), dtype=np.int64) for _ in range(8)]
    u, b, d, nh = 8, 4, 16, 3

    # encodage cible
    direct_t = np.stack([brick.encode_unit(lm, jepa, row) for row in eval_batches], axis=0)
    wd = os.path.join(base, "invariance_encode")
    dest = wd + ".bin"
    summ, _ = brick.run_packets(
        "encode_force", wd, range(u), brick.encode_compute(lm, jepa, eval_batches),
        1024 * 1024, nh * b * d * 4, destination=dest, max_packet_units=2,
    )
    force_t = np.frombuffer(brick.read_file_bytes(dest), dtype="<f4").reshape(u, nh, b, d).copy()
    # naturel (sans limite) : un seul gros paquet
    dest_nat = os.path.join(base, "invariance_encode_nat.bin")
    summ_nat, _ = brick.run_packets(
        "encode_nat", os.path.join(base, "invariance_encode_nat"), range(u),
        brick.encode_compute(lm, jepa, eval_batches), 1024 * 1024, nh * b * d * 4,
        destination=dest_nat,
    )
    nat_t = np.frombuffer(brick.read_file_bytes(dest_nat), dtype="<f4").reshape(u, nh, b, d).copy()

    # prediction latente
    direct_zh, direct_zp = brick.direct_predict_tensors(lm, jepa, eval_batches)
    wd2 = os.path.join(base, "invariance_predict")
    dest2 = wd2 + ".bin"
    dbytes = nh * b * d * 4 + b * d * 4
    summ2, _ = brick.run_packets(
        "predict_force", wd2, range(u), brick.predict_compute(lm, jepa, eval_batches),
        1024 * 1024, dbytes, destination=dest2, max_packet_units=3,
    )
    zh, zp = brick.parse_predict_bytes(brick.read_file_bytes(dest2), u, nh, b, d)
    eq_bytes = lambda a, c: bool(np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(c).tobytes())
    return {
        "encodage_cible": {
            "paquets_forces": int(summ["packets"]),
            "paquet_max_unites": int(summ["max_packet_units"]),
            "paquets_naturels": int(summ_nat["packets"]),
            "paquet_naturel_max_unites": int(summ_nat["max_packet_units"]),
            "identique_bits_direct": eq_bytes(force_t, direct_t) and eq_bytes(nat_t, direct_t),
            "max_abs_diff": float(np.max(np.abs(force_t.astype(np.float64) - direct_t.astype(np.float64)))),
        },
        "prediction_latente": {
            "paquets_forces": int(summ2["packets"]),
            "paquet_max_unites": int(summ2["max_packet_units"]),
            "z_hats_identique_bits": eq_bytes(zh, direct_zh.numpy().astype("<f4")),
            "z_pool_identique_bits": eq_bytes(zp, direct_zp.numpy().astype("<f4")),
            "max_abs_diff": float(max(
                np.max(np.abs(zh.astype(np.float64) - direct_zh.numpy().astype(np.float64))),
                np.max(np.abs(zp.astype(np.float64) - direct_zp.numpy().astype(np.float64))),
            )),
        },
    }


def run_all(base, save=True):
    os.makedirs(base, exist_ok=True)
    brick.setup_threads(2)
    res = {
        "ordre_reduction": controle_ordre_reduction(base),
        "garde_disque": controle_garde_disque(base),
        "garde_memoire_seuil_reduit": controle_garde_memoire(base),
        "reprise_generique": controle_reprise_generique(base),
        "invariance_paquets_forces": controle_invariance_paquets_forces(base),
    }
    if save:
        out = os.path.join(base, "controles.json")
        brick.write_json(out, res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(HERE, "runs", "controles"))
    ap.add_argument("--out", default=os.path.join(HERE, "mesures", "controles.json"))
    a = ap.parse_args()
    res = run_all(a.dir, save=True)
    brick.write_json(a.out, res)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    ok = (
        res["ordre_reduction"]["ordonne_identique_au_direct"]
        and res["ordre_reduction"]["naif_groupe_different"]
        and res["ordre_reduction"]["fichier_unique"]
        and res["garde_disque"]["accepte_2000"]["gros_paquet_unique"]
        and res["garde_disque"]["accepte_2000"]["sha_identique"]
        and res["garde_disque"]["refuse_2001"].get("refuse_avant_calcul", False)
        and res["garde_memoire_seuil_reduit"]["garde_ok"]
        and res["reprise_generique"]["reprise_ok"]
        and res["invariance_paquets_forces"]["encodage_cible"]["identique_bits_direct"]
        and res["invariance_paquets_forces"]["prediction_latente"]["z_hats_identique_bits"]
        and res["invariance_paquets_forces"]["prediction_latente"]["z_pool_identique_bits"]
    )
    print("CONTROLES:", "OK" if ok else "ECHEC")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
