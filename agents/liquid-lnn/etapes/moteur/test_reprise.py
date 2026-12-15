"""Test réel de reprise : arrêt brutal pendant une étape, puis relance --resume.

Plan : 4 blocs de 5 pas = 20 pas, même graine et mêmes réglages que normal20.
On tue le groupe de processus du runner pendant train_01 (après train_00 ok),
puis on relance la même commande avec --resume. On vérifie :
  - les étapes déjà faites sont sautées (resumed: true) ;
  - l'étape interrompue est relancée (pas de faux "ok") ;
  - le poids final est identique au bit près à l'exécution normale (hash attendu).

Usage :
  .venv/bin/python agents/liquid-lnn/etapes/moteur/test_reprise.py \
      --run-dir .work_etapes/reprise20 --expected-hash <hash normal20>
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from liq_stages import PROJECT_ROOT  # noqa: E402

PY = sys.executable
RUN_PLAN = os.path.join(HERE, "run_plan.py")


def trace_rows(run_dir):
    rows = []
    p = os.path.join(run_dir, "trace.jsonl")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.path.join(PROJECT_ROOT, ".work_etapes", "reprise20"))
    ap.add_argument("--expected-hash", required=True)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--steps-per-block", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "mesures",
                                                  "reprise_resultat.json"))
    a = ap.parse_args()
    run_dir = os.path.abspath(a.run_dir)
    import shutil
    shutil.rmtree(run_dir, ignore_errors=True)
    cmd = [PY, RUN_PLAN, "--run-dir", run_dir, "--blocks", str(a.blocks),
           "--steps-per-block", str(a.steps_per_block)]
    log1 = os.path.join(PROJECT_ROOT, ".work_etapes", "reprise_run1.log")
    os.makedirs(os.path.dirname(log1), exist_ok=True)

    # 1) lancement, puis arrêt brutal pendant train_01
    with open(log1, "wb") as fl:
        p = subprocess.Popen(cmd, stdout=fl, stderr=subprocess.STDOUT,
                             start_new_session=True)
        killed_at = None
        deadline = time.time() + 180
        while time.time() < deadline:
            ids = [(r["stage_id"], r["status"]) for r in trace_rows(run_dir)]
            if ("train_00", "ok") in ids:
                time.sleep(0.8)  # train_01 est en cours (démarrage worker)
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                killed_at = "train_01"
                break
            if p.poll() is not None:
                break
            time.sleep(0.1)
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            p.wait(timeout=10)
    rows_after_kill = trace_rows(run_dir)
    ok_after_kill = [r["stage_id"] for r in rows_after_kill if r.get("status") == "ok"]
    outputs_after_kill = sorted(os.listdir(os.path.join(run_dir, "ckpt")))
    state_after_kill = {
        "killed_during": killed_at,
        "exitcode": p.returncode,
        "stages_ok_before_kill": ok_after_kill,
        "ckpt_dirs_after_kill": outputs_after_kill,
        "trace_rows_after_kill": len(rows_after_kill),
    }

    # 2) relance avec --resume
    log2 = os.path.join(PROJECT_ROOT, ".work_etapes", "reprise_run2.log")
    with open(log2, "wb") as fl:
        p2 = subprocess.run(cmd + ["--resume"], stdout=fl,
                            stderr=subprocess.STDOUT, timeout=240)
    rows = trace_rows(run_dir)
    resumed_ids = [r["stage_id"] for r in rows if r.get("resumed")]
    last = {}
    for r in rows:
        last[r["stage_id"]] = r
    summary = json.load(open(os.path.join(run_dir, "summary.json"), encoding="utf-8"))
    final_hash = last.get("export_model", {}).get("metrics", {}).get("weight_hash")
    res = {
        "apres_arret": state_after_kill,
        "reprise": {
            "exitcode": p2.returncode,
            "stages_resumed": resumed_ids,
            "stages_relances_ou_faits": [s for s in last if s not in resumed_ids],
            "stages_ok_total": sum(1 for s, r in last.items() if r.get("status") == "ok"),
            "statut_par_etape": {s: r.get("status") for s, r in last.items()},
            "failed_stage": summary.get("failed_stage"),
            "wall_total_s": summary.get("wall_total_s"),
            "bpc_val": last.get("val_final", {}).get("metrics", {}).get("bpc"),
            "bpc_test": last.get("test_final", {}).get("metrics", {}).get("bpc"),
            "hash_final": final_hash,
            "hash_attendu": a.expected_hash,
            "poids_identiques_attendu": final_hash == a.expected_hash,
        },
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
