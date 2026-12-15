"""Test de reprise reel sur la brique JEPA : on tue le groupe du runner pendant
une etape, puis on relance avec reprise ; on compare la sortie finale a l'execution
complete ininterrompue.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import brick  # noqa: E402
from pulse_essaim.engine import _load_trace, run_plan  # noqa: E402
from run_etapes import build_plan  # noqa: E402


def _state_equal(path_a, path_b):
    import torch

    a = torch.load(path_a, map_location="cpu", weights_only=False)
    b = torch.load(path_b, map_location="cpu", weights_only=False)
    if a.get("step") != b.get("step"):
        return False, None
    maxd = 0.0
    for part in ("lm", "jepa"):
        for k in sorted(a[part].keys()):
            ta, tb = a[part][k].detach().cpu().contiguous(), b[part][k].detach().cpu().contiguous()
            if ta.numpy().tobytes() != tb.numpy().tobytes():
                return False, float((ta.float() - tb.float()).abs().max().item())
    return True, maxd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", default=brick.default_prepared())
    ap.add_argument("--run-dir", default=os.path.join(HERE, "runs", "etapes_resume"))
    ap.add_argument("--ref-dir", default=os.path.join(HERE, "runs", "etapes_brique"))
    ap.add_argument("--steps", type=int, default=brick.CONFIG["steps"])
    ap.add_argument("--eval-batches", type=int, default=brick.CONFIG["eval_batches"])
    ap.add_argument("--kill-after", type=int, default=10,
                    help="tuer apres ce nombre d'etapes ok (defaut 8)")
    ap.add_argument("--out", default=os.path.join(HERE, "mesures", "resume_test.json"))
    a = ap.parse_args()

    cfg = dict(brick.CONFIG)
    cfg["steps"] = int(a.steps)
    cfg["eval_batches"] = int(a.eval_batches)
    run_dir = a.run_dir
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    plan = build_plan(run_dir, os.path.abspath(a.prepared), cfg)
    plan_path = os.path.join(run_dir, "plan.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=1)
    trace = os.path.join(run_dir, "trace.jsonl")
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                "PYTHONUNBUFFERED": "1"})
    log = open(os.path.join(run_dir, "first_run.log"), "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "pulse_essaim.engine", "--plan", plan_path],
        cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    target_ok = int(a.kill_after)
    t0 = time.time()
    killed = False
    while time.time() - t0 < 600:
        rows = _load_trace(trace)
        if sum(1 for r in rows if r.get("status") == "ok") >= target_ok:
            time.sleep(0.6)  # laisser l'etape suivante demarrer (import torch)
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            killed = True
            break
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    log.close()
    time.sleep(0.5)
    rows_before = _load_trace(trace)
    ok_before = [r["stage_id"] for r in rows_before if r.get("status") == "ok"]
    statuses_before = {r["stage_id"]: r.get("status") for r in rows_before}
    print("ARRET: killed=", killed, "etapes ok avant arret=", ok_before, flush=True)

    t1 = time.time()
    summary = run_plan(plan, resume=True, quiet=False)
    wall_resume = time.time() - t1
    rows_after = _load_trace(trace)
    resumed = [r["stage_id"] for r in rows_after if r.get("resumed")]
    reexecuted = [r["stage_id"] for r in rows_after if not r.get("resumed") and r.get("status") == "ok"]
    # sorties finales contre le run complet de reference
    ref_eval = os.path.join(a.ref_dir, "ckpt/coop_eval/eval.json")
    cur_eval = os.path.join(run_dir, "ckpt/coop_eval/eval.json")
    eval_ok = False
    eval_abs = None
    if os.path.exists(ref_eval) and os.path.exists(cur_eval):
        with open(ref_eval, encoding="utf-8") as f:
            re_ = json.load(f)
        with open(cur_eval, encoding="utf-8") as f:
            ce = json.load(f)
        eval_ok = all(re_[k] == ce[k] for k in re_)
        eval_abs = abs(re_["loss_nats_per_token"] - ce["loss_nats_per_token"])
    # etat final : derniere ligne de plan = coop_eval -> entree state
    final_rel = plan["stages"][-1]["inputs"]["state"]
    ref_state = os.path.join(a.ref_dir, final_rel)
    cur_state = os.path.join(run_dir, final_rel)
    st_ok, st_diff = _state_equal(ref_state, cur_state) if (
        os.path.exists(ref_state) and os.path.exists(cur_state)) else (False, None)
    fail_le_plus_tot = [r["stage_id"] for r in rows_after if r.get("status") != "ok"]
    out = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runner_tue": bool(killed),
        "etapes_ok_avant_arret": ok_before,
        "statuts_avant_arret": statuses_before,
        "etapes_sautees_reprise": resumed,
        "etapes_recalculees_ou_faites": reexecuted,
        "failed_stage_apres_reprise": summary.get("failed_stage"),
        "etapes_en_echec": fail_le_plus_tot,
        "wall_reprise_s": round(wall_resume, 3),
        "eval_finale_identique_au_run_complet": bool(eval_ok),
        "eval_ecart": eval_abs,
        "etat_final_identique_bits": bool(st_ok),
        "etat_ecart_max": st_diff,
        "reprise_ok": bool(
            killed and summary.get("failed_stage") is None and len(resumed) > 0 and eval_ok and st_ok
        ),
    }
    brick.write_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out["reprise_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
