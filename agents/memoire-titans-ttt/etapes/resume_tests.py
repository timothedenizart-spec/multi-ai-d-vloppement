"""Reprise après arrêt réel (SIGKILL) : étapes et paquets.

- Étapes : plan T en 8 étapes ; on tue le groupe du runner pendant la 3e étape,
  puis on relance le moteur (reprise) ; on compare la sortie finale à l'exécution
  normale.
- Paquets : axe M, 256 contextes, paquets de 32, commit par paquet ; on tue le
  processus en cours de route, puis on reprend la file SQLite et l'état disque ;
  on compare la sortie finale à l'exécution normale.

Usage : python resume_tests.py --normal-T DIR --normal-M DIR --out mesures/reprise.json
"""
import argparse
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time

import numpy as np
import torch

import bootstrap
from bootstrap import ETAPES, RUNS_ROOT
from brique_etapes import compare_M, compare_T, init_runtime
from run_stages import plan_T
from run_packets import main as _unused_main  # noqa: F401

PY = sys.executable


def _wait_trace_rows(trace, n, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        rows = 0
        if os.path.exists(trace):
            with open(trace, "r", encoding="utf-8") as f:
                rows = sum(1 for line in f if line.strip())
        if rows >= n:
            return True
        time.sleep(0.2)
    return False


def test_resume_stages(normal_dir, work):
    run_dir = os.path.join(work, "reprise_etapes")
    shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(run_dir, exist_ok=True)
    plan = plan_T(run_dir, n_blocks=32, n_stages=8)
    os.makedirs(run_dir, exist_ok=True)
    plan_path = os.path.join(run_dir, "plan.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f)
    trace = os.path.join(run_dir, "trace.jsonl")
    log = open(os.path.join(run_dir, "premier.log"), "w")
    env = dict(os.environ)
    proc = subprocess.Popen(
        [PY, "-m", "pulse_essaim.engine", "--plan", plan_path],
        cwd=ETAPES, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    _wait_trace_rows(trace, 2)
    time.sleep(0.8)
    killed = False
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        killed = True
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    log.close()
    rows_before = []
    if os.path.exists(trace):
        with open(trace, "r", encoding="utf-8") as f:
            rows_before = [json.loads(l) for l in f if l.strip()]
    ok_before = [r["stage_id"] for r in rows_before if r.get("status") == "ok"]
    # relance (reprise)
    log2 = open(os.path.join(run_dir, "reprise.log"), "w")
    p2 = subprocess.run([PY, "-m", "pulse_essaim.engine", "--plan", plan_path],
                        cwd=ETAPES, stdout=log2, stderr=subprocess.STDOUT, timeout=300)
    log2.close()
    rows_after = []
    with open(trace, "r", encoding="utf-8") as f:
        rows_after = [json.loads(l) for l in f if l.strip()]
    last_rows = {}
    for r in rows_after:
        last_rows[r["stage_id"]] = r
    resumed = [sid for sid, r in last_rows.items() if r.get("resumed")]
    ok_after = sum(1 for r in last_rows.values() if r.get("status") == "ok" and not r.get("resumed"))
    # assemblage final
    out = os.path.join(run_dir, "resultats")
    os.makedirs(out, exist_ok=True)
    recs = bytearray()
    order = [spec["id"] for spec in plan["stages"]]
    ttt_ids = [sid for sid in order if sid.startswith("ttt_")]
    for sid in ttt_ids:
        recs += open(os.path.join(run_dir, "ckpt", sid, "records.bin"), "rb").read()
    with open(os.path.join(out, "records.bin"), "wb") as f:
        f.write(recs)
    st = torch.load(os.path.join(run_dir, "ckpt", ttt_ids[-1], "state.pt"),
                    map_location="cpu", weights_only=False)["stream"]
    torch.save(st, os.path.join(out, "state_ttt.pt"))
    cmp = compare_T(normal_dir, out)
    return {
        "axe": "T", "tue": killed, "etapes_ok_avant_arret": ok_before,
        "etapes_reprises_sautees": resumed, "etapes_recalculees_apres": ok_after,
        "code_retour_relance": p2.returncode, "comparaison": cmp,
        "ok": (p2.returncode == 0 and len(resumed) >= 1 and cmp["records_identiques"]),
    }


def _committed(workdir):
    db = os.path.join(workdir, "queue.sqlite")
    if not os.path.exists(db):
        return 0
    try:
        con = sqlite3.connect(db, timeout=2.0)
        try:
            n = con.execute("SELECT COALESCE(SUM(n_units),0) FROM parts").fetchone()[0]
        except sqlite3.Error:
            n = 0
        con.close()
        return int(n)
    except sqlite3.Error:
        return 0


def test_resume_packets(normal_dir, work):
    base = os.path.join(work, "reprise_paquets")
    shutil.rmtree(base, ignore_errors=True)
    os.makedirs(base, exist_ok=True)
    workdir = os.path.join(base, "travail")
    out = os.path.join(base, "resultats")
    cmd = [PY, "run_packets.py", "--axe", "M", "--n", "512", "--max-packet-units", "64",
           "--commit-every", "1", "--out", out, "--workdir", workdir]
    log = open(os.path.join(base, "premier.log"), "w")
    proc = subprocess.Popen(cmd + ["--fresh"], cwd=ETAPES, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
    killed_at = 0
    t0 = time.time()
    while time.time() - t0 < 120:
        k = _committed(workdir)
        if 64 <= k < 512:
            killed_at = k
            break
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    time.sleep(0.05)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    log.close()
    k_after_kill = _committed(workdir)
    log2 = open(os.path.join(base, "reprise.log"), "w")
    p2 = subprocess.run(cmd + ["--resume"], cwd=ETAPES, stdout=log2,
                        stderr=subprocess.STDOUT, timeout=300)
    log2.close()
    cmp = compare_M(normal_dir, out)
    met = json.load(open(os.path.join(out, "metrics.json"))) if os.path.exists(os.path.join(out, "metrics.json")) else {}
    return {
        "axe": "M", "unites_commitees_avant_arret": k_after_kill,
        "code_retour_reprise": p2.returncode,
        "unites_finales": met.get("units_total"), "paquets_finaux": met.get("packets"),
        "comparaison": cmp, "ok": (p2.returncode == 0 and cmp["records_identiques"]
                                   and met.get("units_total") == 512),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal-T", required=True)
    ap.add_argument("--normal-M", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    init_runtime()
    work = os.path.join(RUNS_ROOT, "reprise")
    os.makedirs(work, exist_ok=True)
    out = {
        "etapes": test_resume_stages(a.normal_T, work),
        "paquets": test_resume_packets(a.normal_M, work),
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
