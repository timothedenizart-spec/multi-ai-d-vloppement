#!/usr/bin/env python3
"""R5 par etapes et par paquets : execution, invariance, mesures, reprise.

  python run_r5.py direct  --out F.json      # execution normale, 1 processus
  python run_r5.py etapes  --data D          # plan par etapes (regles -> evaluation par paquets)
  python run_r5.py resume  --data D          # arret brutal pendant l'evaluation, puis reprise
  python run_r5.py all     --data D          # tout + mesures/r5_etapes_mesures.json

Garde : 5,80 Go (plafond mesure 6,21 Go ; OOM noyau observe a 6,04 Go avec une
garde a 6,10 Go). Paquets : gouverneur a 80 % du plafond = 4,968 Go.
"""
import argparse
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

GUARD = 5_800_000_000
CAP = 6_210_000_000
SAFETY = 0.80


def _vmhwm():
    with open("/proc/self/status", "r") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return 0


def _meminfo():
    out = {}
    with open("/proc/meminfo", "r") as f:
        for line in f:
            p = line.split()
            if p and p[0] in ("MemTotal:", "MemAvailable:", "SwapTotal:"):
                out[p[0][:-1]] = int(p[1]) * 1024
    return out


# ------------------------------------------------------------ 1. direct
def cmd_direct(a):
    import r5_sym as R

    sp = R.splits_dir(a.data)
    t0 = time.time()
    sets = {k: R.load_set(k, sp) for k in ("train",) + R.SETS}
    t1 = time.time()
    cache = R.C.NGramCache(sets["train"], max_order=5)
    t_cache = time.time() - t1
    t2 = time.time()
    store = R.S.WordStore(order=1, keep=5, min_count=3)
    store.build(sets["train"])
    t_store = time.time() - t2
    res = R.direct_eval(cache, store, sets)
    out = {"wall_s": time.time() - t0, "vmhwm": _vmhwm(), "load_s": t1 - t0,
           "cache_build_s": t_cache, "magasin_build_s": t_store,
           "n_motifs": store.n_entries(), "results": res}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"wall_s": round(out["wall_s"], 3), "vmhwm": out["vmhwm"]}))


# ------------------------------------------------------------ 2. etapes
def build_plan(run_dir, data_dir, delay_s=0.0):
    return {
        "name": "r5_etapes",
        "run_dir": run_dir,
        "guard_bytes": GUARD,
        "stages": [
            {
                "id": "regles", "label": "regles symboliques (cache 5-grammes + magasin), sans gradient",
                "module": "r5_stages", "func": "stage_regles",
                "args": {"data_dir": str(data_dir), "order": 5, "keep": 5, "min_count": 3},
                "inputs": {}, "outputs": ["regles.npz", "magasin.json"], "free_inputs": False,
            },
            {
                "id": "evaluation", "label": "evaluation par paquets + reduction ordonnee",
                "module": "r5_stages", "func": "stage_eval",
                "args": {"data_dir": str(data_dir), "cap_bytes": CAP, "chunk": 2048,
                         "forced_units": 7, "delay_s": delay_s},
                "inputs": {"regles": "ckpt/regles/regles.npz", "magasin": "ckpt/regles/magasin.json"},
                "outputs": ["eval_paquets.json", "paquets.csv"], "free_inputs": True,
            },
        ],
        "meta": {"garde_o": GUARD, "plafond_o": CAP, "safety_fraction": SAFETY},
    }


def cmd_etapes(a):
    from pulse_essaim.engine import run_plan

    run_dir = os.path.join(ROOT, "runs", a.run or "etapes")
    if a.fresh and os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    plan = build_plan(run_dir, a.data, delay_s=a.delay)
    s = run_plan(plan, resume=True)
    print(json.dumps({k: s[k] for k in ("stages_total", "stages_ok", "failed_stage", "wall_total_s")}))


def cmd_resume(a):
    from pulse_essaim.engine import _load_trace, run_plan

    run_dir = os.path.join(ROOT, "runs", "reprise")
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    plan = build_plan(run_dir, a.data, delay_s=a.delay if a.delay else 0.03)
    os.makedirs(run_dir, exist_ok=True)
    p = os.path.join(run_dir, "plan.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(plan, f)
    log = open(os.path.join(run_dir, "premier_passage.log"), "w")
    proc = subprocess.Popen([sys.executable, "-m", "pulse_essaim.engine", "--plan", p],
                            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    trace = os.path.join(run_dir, "trace.jsonl")
    t0 = time.time()
    killed = False
    while time.time() - t0 < 180:
        rows = _load_trace(trace)
        if any(r.get("stage_id") == "regles" and r.get("status") == "ok" for r in rows):
            # laisser l'etape d'evaluation demarrer puis tuer tout le groupe
            time.sleep(a.after if a.after else 1.5)
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            killed = True
            break
        time.sleep(0.2)
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    log.close()
    time.sleep(1.0)
    rows_before = _load_trace(trace)
    ok_before = [r["stage_id"] for r in rows_before if r.get("status") == "ok"]
    s = run_plan(plan, resume=True, quiet=True)
    rows_after = _load_trace(trace)
    rep = {
        "tue": killed,
        "etapes_ok_avant_arret": ok_before,
        "etapes_sautees_par_reprise": [r["stage_id"] for r in rows_after if r.get("resumed")],
        "echec_apres_reprise": s["failed_stage"],
        "etapes_ok_apres_reprise": sum(1 for r in rows_after if r.get("status") == "ok" and not r.get("resumed")),
        "reliquats_en_attente": None,
    }
    # les deux sorties de l'evaluation existent-elles apres la reprise ?
    rep["sorties_evaluation_presentes"] = all(
        os.path.exists(os.path.join(run_dir, "ckpt", "evaluation", fn))
        for fn in ("eval_paquets.json", "paquets.csv"))
    with open(os.path.join(run_dir, "resume_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep))


def _test_garde_disque(data_dir):
    """Verifie que le garde-fou disque refuse AVANT calcul et garde la file."""
    sys.path.insert(0, os.path.join(ROOT, "paquets"))
    import engine as PEngine
    import r5_sym as R

    pdir = os.path.join(ROOT, "runs", "garde_disque")
    if os.path.isdir(pdir):
        shutil.rmtree(pdir)
    cache, store = R.build_rules(R.load_set("train", R.splits_dir(data_dir)), max_order=5)
    v = R.load_set("val", R.splits_dir(data_dir))
    units = [(s, min(len(v), s + 2048)) for s in range(0, len(v), 2048)]
    bpu = 2048 * 8  # 16 384 octets de sortie par unite (49 unites = 800 000 octets)
    out = {"required_bytes": len(units) * bpu, "quota_bytes": 700_000}
    cfg = PEngine.EngineConfig(disk_quota_bytes=out["quota_bytes"], disk_reserve_bytes=0)
    eng = PEngine.PacketEngine(pdir, cfg)
    try:
        eng.run("val|garde", units, R.make_compute(cache, v), bytes_per_unit=bpu,
                disk_bytes_per_unit=bpu, log_events=False)
        out["refuse"] = False
    except PEngine.DiskLimitExceeded as e:
        out["refuse"] = True
        out["message"] = str(e)
        out["pending_units_apres_refus"] = eng.pending_units()
        out["parties_ecrites"] = eng.part_count()
    finally:
        eng.close()
    return out


# ------------------------------------------------------------ 3. mesures
def cmd_all(a):
    out_dir = a.out or os.path.join(ROOT, "mesures")
    os.makedirs(out_dir, exist_ok=True)
    # 3.1 execution normale dans un processus neuf
    direct_json = os.path.join(ROOT, "runs", "direct.json")
    os.makedirs(os.path.dirname(direct_json), exist_ok=True)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "run_r5.py"), "direct",
                        "--data", a.data, "--out", direct_json],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit("direct a echoue")
    direct = json.load(open(direct_json))
    # 3.2 etapes + paquets
    run_dir = os.path.join(ROOT, "runs", "etapes")
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    from pulse_essaim.engine import _load_trace, run_plan

    plan = build_plan(run_dir, a.data)
    s = run_plan(plan, resume=True, quiet=True)
    trace = _load_trace(os.path.join(run_dir, "trace.jsonl"))
    evalj = json.load(open(os.path.join(run_dir, "ckpt", "evaluation", "eval_paquets.json")))
    # 3.3 reprise
    rr = subprocess.run([sys.executable, os.path.join(ROOT, "run_r5.py"), "resume", "--data", a.data],
                        cwd=ROOT, capture_output=True, text=True)
    resume = json.load(open(os.path.join(ROOT, "runs", "reprise", "resume_report.json")))
    # 3.4 invariance direct vs etapes
    inv = {}
    allok = True
    for name in evalj["sets"]:
        d = direct["results"][name]
        e = evalj["sets"][name]
        row = {}
        for mode in ("gros", "petits_forces"):
            same_bpc = d["bpc_hex"] == e[mode]["bpc_hex"]
            same_p = d["p_sha256"] == e[mode]["p_sha256"]
            same_mag = d["magasin"] == e["magasin"]
            row[mode] = {"bpc_identique": same_bpc, "predictions_identiques": same_p,
                         "magasin_identique": same_mag,
                         "bpc_direct": d["bpc"], "bpc_etapes": e[mode]["bpc"],
                         "ecart_bpc": e[mode]["bpc"] - d["bpc"]}
            allok = allok and same_bpc and same_p and same_mag
        row["petits_vs_gros"] = {
            "bpc_identique": e["gros"]["bpc_hex"] == e["petits_forces"]["bpc_hex"],
            "predictions_identiques": e["gros"]["p_sha256"] == e["petits_forces"]["p_sha256"],
        }
        inv[name] = row
    stages = []
    for t in trace:
        stages.append({
            "stage_id": t["stage_id"], "status": t["status"], "wall_s": round(t.get("wall_s") or 0, 4),
            "compute_s": t.get("compute_s"), "pic_rss": t.get("child_peak_rss"),
            "vmhwm": t.get("vmhwm"), "alloc_bytes": t.get("alloc_bytes"),
            "entree_bytes": t.get("input_bytes"),
            "sortie_bytes": sum(o["bytes"] for o in t.get("outputs", [])),
            "liberes_bytes": t.get("freed_bytes"),
        })
    pic_etapes = max((t.get("child_peak_rss") or 0) for t in trace) if trace else 0
    pic_paquets = max(evalj["sets"][n][m]["vmhwm"] for n in evalj["sets"] for m in ("gros", "petits_forces"))
    wall_etapes = s["wall_total_s"]
    mesures = {
        "machine": dict(_meminfo(), cpu=os.cpu_count()),
        "garde": {"guard_bytes": GUARD, "plafond_bytes": CAP, "marge_o": CAP - GUARD,
                  "safety_fraction": SAFETY, "plafond_paquets_bytes": int(SAFETY * CAP)},
        "direct": {
            "wall_s": direct["wall_s"], "pic_rss": direct["vmhwm"],
            "load_s": direct["load_s"], "cache_build_s": direct["cache_build_s"],
            "magasin_build_s": direct["magasin_build_s"], "n_motifs": direct["n_motifs"],
            "bpc": {k: direct["results"][k]["bpc"] for k in direct["results"]},
        },
        "etapes": {
            "wall_total_s": round(wall_etapes, 4),
            "pic_rss_max": pic_etapes,
            "pic_paquets_vmhwm_max": pic_paquets,
            "stages": stages,
            "paquets_par_set": {n: {m: {k: evalj["sets"][n][m][k] for k in
                                       ("packets", "max_packet_units", "min_packet_units", "compute_s",
                                        "total_s", "vmhwm", "disk_output_bytes", "part_files",
                                        "pending_final", "oom_retries", "disk_guard_enabled")}
                                   for m in ("gros", "petits_forces")} for n in evalj["sets"]},
            "bpc": {n: evalj["sets"][n]["gros"]["bpc"] for n in evalj["sets"]},
            "magasin": {n: evalj["sets"][n]["magasin"] for n in evalj["sets"]},
        },
        "invariance": {"toutes_egales": allok, "detail": inv},
        "reprise": resume,
        "garde_disque": _test_garde_disque(a.data),
    }
    with open(os.path.join(out_dir, "r5_etapes_mesures.json"), "w", encoding="utf-8") as f:
        json.dump(mesures, f, indent=1)
    # CSV des etapes
    with open(os.path.join(out_dir, "r5_etapes_stages.csv"), "w", encoding="utf-8") as f:
        cols = ["stage_id", "status", "wall_s", "compute_s", "pic_rss", "vmhwm", "alloc_bytes",
                "entree_bytes", "sortie_bytes", "liberes_bytes"]
        f.write(",".join(cols) + "\n")
        for st in stages:
            f.write(",".join(str(st[c]) for c in cols) + "\n")
    shutil.copyfile(os.path.join(run_dir, "ckpt", "evaluation", "paquets.csv"),
                    os.path.join(out_dir, "r5_etapes_paquets.csv"))
    shutil.copyfile(os.path.join(run_dir, "trace.jsonl"), os.path.join(out_dir, "r5_etapes_trace.jsonl"))
    print(json.dumps({"invariance": allok, "direct_wall_s": round(direct["wall_s"], 3),
                      "direct_pic": direct["vmhwm"], "etapes_wall_s": round(wall_etapes, 3),
                      "pic_etapes": pic_etapes, "pic_paquets": pic_paquets,
                      "reprise": resume}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("direct")
    p1.add_argument("--data", default=None)
    p1.add_argument("--out", required=True)
    p2 = sub.add_parser("etapes")
    p2.add_argument("--data", default=None)
    p2.add_argument("--run", default=None)
    p2.add_argument("--delay", type=float, default=0.0)
    p2.add_argument("--fresh", action="store_true")
    p3 = sub.add_parser("resume")
    p3.add_argument("--data", default=None)
    p3.add_argument("--delay", type=float, default=0.0)
    p3.add_argument("--after", type=float, default=0.0)
    p4 = sub.add_parser("all")
    p4.add_argument("--data", default=None)
    p4.add_argument("--out", default=None)
    a = ap.parse_args()
    {"direct": cmd_direct, "etapes": cmd_etapes, "resume": cmd_resume, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    main()
