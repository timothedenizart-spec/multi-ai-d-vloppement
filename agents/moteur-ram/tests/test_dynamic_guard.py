"""Tests de la garde memoire dynamique (etapes palier2, pulse_essaim, paquets).

Lancement: python test_dynamic_guard.py
"""
import os
import shutil
import sys
import tempfile

ROOT = r"C:\Users\Camille\.config\freebuff-desktop\local-projects\434ac42d-4e9e-44b4-bd3d-5d35b5ceee3f"
PALIER2 = os.path.join(ROOT, "work10", "agents", "etape10-palier2")
ETAPES = os.path.join(ROOT, "etapes", "agents", "etapes")
PAQUETS = os.path.join(ROOT, "paquets-calcul", "agents", "paquets-calcul")
for p in (PALIER2, ETAPES, PAQUETS):
    if p not in sys.path:
        sys.path.insert(0, p)

from palier2 import measure as pm  # noqa: E402

PASSES = []


def check(name, cond):
    PASSES.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond:
        raise AssertionError(name)


def test_formula_palier2():
    # 17,12 Go total, 9,90 Go dispo -> min(17,12-3 ; 9,90-1,5) = 8,40 Go
    total = 17_119_600_640
    avail = 9_906_561_024
    g = pm.dynamic_guard_bytes(total, avail)
    check("dyn: formule min(total-reserve, dispo-marge)",
          g == min(total - pm.OS_RESERVE_BYTES, avail - pm.GUARD_SAFETY_MARGIN_BYTES))
    check("dyn: garde depasse l'ancien 5,80 Go", g > 5_800_000_000)
    # plafond de secours dur
    check("dyn: plafond de secours respecte",
          pm.dynamic_guard_bytes(64_000_000_000, 60_000_000_000)
          == pm.FALLBACK_CEILING_BYTES)
    # plancher minimal
    check("dyn: plancher minimal",
          pm.dynamic_guard_bytes(4_000_000_000, 1_000_000_000) == pm.MIN_GUARD_BYTES)
    # repli si mesures indisponibles
    check("dyn: repli si mesure absente",
          pm.dynamic_guard_bytes(0, 0) == pm.GUARD_BYTES)


def test_plan_bridging_palier2():
    total = 17_119_600_640
    avail = 9_906_561_024
    dyn = pm.dynamic_guard_bytes(total, avail)
    low = pm.resolve_guard_bytes(4_000_000_000, total, avail)
    check("plan: bride plus bas", low["effective_bytes"] == 4_000_000_000
          and low["source"] == "plan" and low["capped_by_plan"])
    high = pm.resolve_guard_bytes(50_000_000_000, total, avail)
    check("plan: ne depasse pas la garde dynamique",
          high["effective_bytes"] == dyn and high["source"] == "dynamic")
    none = pm.resolve_guard_bytes(None, total, avail)
    check("plan: garde dynamique par defaut",
          none["effective_bytes"] == dyn and none["source"] == "dynamic")


def test_other_modules_consistent():
    from pulse_essaim import measure as em
    import resources as qr
    total = 17_119_600_640
    avail = 9_906_561_024
    g = pm.dynamic_guard_bytes(total, avail)
    check("pulse_essaim: meme formule",
          em.dynamic_guard_bytes(total, avail) == g)
    check("paquets: meme garde dynamique",
          qr.dynamic_guard_bytes(total, avail) == g)
    check("paquets: plafond = total - reserve borne",
          qr.dynamic_cap_bytes(total) == min(total - qr.OS_RESERVE_BYTES,
                                             qr.FALLBACK_CEILING_BYTES))
    check("paquets: repli si mesure absente",
          qr.dynamic_guard_bytes(0, 0) == qr.LEGACY_CAP_BYTES)


def test_guard_thread_default_is_dynamic():
    g = pm.GuardThread()
    dyn = pm.dynamic_guard_bytes()
    check("GuardThread: limite par defaut dynamique", g.limit == dyn)
    g.stop()


def test_paquets_engine_dynamic_logged():
    import engine as qe
    import resources as qr
    work = tempfile.mkdtemp(prefix="ram_guard_test_")
    try:
        cfg = qe.EngineConfig(max_packet_units=10, sampler_interval_s=0.002)
        check("paquets: config cap None par defaut", cfg.measured_cap_bytes is None)
        eng = qe.PacketEngine(work, cfg)
        r = eng.run(name="t", units=range(0, 20), compute=lambda u: bytes(u),
                    bytes_per_unit=1,
                    destination=os.path.join(work, "out.bin"),
                    keep_parts=False)
        eng.close()
        check("paquets: plafond effectif = dynamique",
              r.measured_cap_bytes_effective == qr.dynamic_cap_bytes())
        check("paquets: plafond effectif logue dans le rapport",
              r.config["measured_cap_bytes"] == r.measured_cap_bytes_effective)
        check("paquets: plafond de securite 80 %",
              r.cap_ceiling_bytes == int(cfg.safety_fraction * r.measured_cap_bytes_effective))
        check("paquets: base memoire loguee",
              r.mem_total_start > 0 and r.mem_available_start > 0
              and r.guard_basis.get("dynamic_guard_bytes", 0) > 0)
        check("paquets: resultat inchange avec 2 paquets",
              r.output_sha256 != "" and r.packets == 2)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    test_formula_palier2()
    test_plan_bridging_palier2()
    test_other_modules_consistent()
    test_guard_thread_default_is_dynamic()
    test_paquets_engine_dynamic_logged()
    print(f"OK {sum(1 for _, ok in PASSES if ok)}/{len(PASSES)} tests")
