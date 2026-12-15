"""Expériences réelles : vérification, échelles, pression mémoire, arrêt/reprise, rapport."""
import argparse
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
PY = sys.executable
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ordo  # noqa: E402
from analyze import analyze_run  # noqa: E402


def run_cmd(cmd, cwd=ROOT, check=True):
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\nSTDOUT:\n{p.stdout[-2000:]}\nSTDERR:\n{p.stderr[-2000:]}")
    return p


def wd(name):
    return os.path.join(RUNS, name)


def run_naive(layers, out, as_limit_gib=None, records_out=None):
    cmd = [PY, os.path.join(ROOT, "experiments", "naive.py"), "--layers", str(layers), "--out", out]
    if as_limit_gib is not None:
        cmd += ["--as-limit-gib", str(as_limit_gib)]
    if records_out:
        cmd += ["--records-out", records_out]
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)


def run_sched(workdir, layers, fresh=True, extra=None, log_prefix=None):
    cmd = [PY, "-m", "ordo.scheduler", "--layers", str(layers), "--workdir", workdir]
    cmd.append("--fresh" if fresh else "--resume")
    if extra:
        cmd += extra
    if log_prefix:
        with open(log_prefix + "_stdout.txt", "w") as so, open(log_prefix + "_stderr.txt", "w") as se:
            p = subprocess.run(cmd, cwd=ROOT, stdout=so, stderr=se)
        return p.returncode
    return run_cmd(cmd).returncode


def results_equal(a, b):
    return (
        a["scores_digest"] == b["scores_digest"]
        and a["summary_digest"] == b["summary_digest"]
        and a["total_sel_sum"] == b["total_sel_sum"]
        and a["layers"] == b["layers"]
    )


def cmd_refcheck(args):
    os.makedirs(RUNS, exist_ok=True)
    layers = args.sample_layers
    naive_out = os.path.join(RUNS, f"naive_sample_{layers}.json")
    run_naive(layers, naive_out)
    naive = json.load(open(naive_out))

    w_a = wd(f"ref_sample_sched_a_{layers}")
    run_sched(w_a, layers, fresh=True, extra=["--max-workers", "3", "--max-batch-tasks", "8", "--spill-cap-tasks", "64"], log_prefix=w_a)
    w_b = wd(f"ref_sample_sched_b_{layers}")
    run_sched(w_b, layers, fresh=True, extra=["--max-workers", "1", "--max-batch-tasks", "1", "--spill-cap-tasks", "8"], log_prefix=w_b)
    fa = json.load(open(os.path.join(w_a, "final_result.json")))
    fb = json.load(open(os.path.join(w_b, "final_result.json")))
    out = {
        "sample_layers": layers,
        "neurons": layers * 4096,
        "naive": {
            "result": naive["result"],
            "peak_rss_bytes": naive["peak_rss_bytes"],
            "peak_rss_gib": round(naive["peak_rss_bytes"] / 2**30, 4),
            "elapsed_s": naive["elapsed_s"],
        },
        "sched_a": {
            "config": {"max_workers": 3, "max_batch_tasks": 8, "spill_cap_tasks": 64},
            "result": fa["result"],
            "peak_rss_gib": round(fa["totals"]["peak_tree_rss_bytes_sampled"] / 2**30, 4),
            "elapsed_s": fa["totals"]["elapsed_active_s"],
        },
        "sched_b": {
            "config": {"max_workers": 1, "max_batch_tasks": 1, "spill_cap_tasks": 8},
            "result": fb["result"],
            "peak_rss_gib": round(fb["totals"]["peak_tree_rss_bytes_sampled"] / 2**30, 4),
            "elapsed_s": fb["totals"]["elapsed_active_s"],
        },
        "bit_exact_naive_vs_a": results_equal(naive["result"], fa["result"]),
        "bit_exact_naive_vs_b": results_equal(naive["result"], fb["result"]),
        "bit_exact_a_vs_b": results_equal(fa["result"], fb["result"]),
    }
    with open(os.path.join(RUNS, "refcheck.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


def cmd_naive_full(args):
    os.makedirs(RUNS, exist_ok=True)
    out = {}
    r1 = run_naive(350, os.path.join(RUNS, "naive_1x.json"))
    out["naive_1x_exit"] = r1.returncode
    out["naive_1x"] = json.load(open(os.path.join(RUNS, "naive_1x.json")))
    r2 = run_naive(700, os.path.join(RUNS, "naive_2x.json"), as_limit_gib=7.0)
    out["naive_2x_exit"] = r2.returncode
    out["naive_2x"] = json.load(open(os.path.join(RUNS, "naive_2x.json")))
    r4 = run_naive(1400, os.path.join(RUNS, "naive_4x_limited.json"), as_limit_gib=6.21)
    out["naive_4x_exit"] = r4.returncode
    out["naive_4x"] = json.load(open(os.path.join(RUNS, "naive_4x_limited.json")))
    with open(os.path.join(RUNS, "naive_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if "exit" in k}, indent=2))


def cmd_stress(args):
    os.makedirs(RUNS, exist_ok=True)
    w = wd("stress_1x")
    if os.path.isdir(w):
        shutil.rmtree(w)
    stress_out = os.path.join(RUNS, "stress_proc.json")
    cmd = [PY, "-m", "ordo.scheduler", "--layers", "350", "--workdir", w, "--fresh"]
    so = open(os.path.join(RUNS, "stress_1x_stdout.txt"), "w")
    se = open(os.path.join(RUNS, "stress_1x_stderr.txt"), "w")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=so, stderr=se, start_new_session=True)
    t0 = time.time()
    time.sleep(args.delay_s)
    stress_start = time.time()
    sp_so = open(os.path.join(RUNS, "stress_mem_stdout.txt"), "w")
    sp_se = open(os.path.join(RUNS, "stress_mem_stderr.txt"), "w")
    sp = subprocess.Popen(
        [PY, os.path.join(ROOT, "experiments", "stress_mem.py"), "--gib", str(args.gib), "--hold-s", str(args.hold_s), "--out", stress_out],
        cwd=ROOT, stdout=sp_so, stderr=sp_se, text=True,
    )
    stress_proc_started_after_s = round(stress_start - t0, 2)
    rc = p.wait(timeout=300)
    so.close()
    se.close()
    stress_end_monitor = round(time.time() - t0, 2)
    try:
        sp.wait(timeout=60)
    except subprocess.TimeoutExpired:
        sp.kill()
    sp_so.close()
    sp_se.close()
    stress_info = json.load(open(stress_out)) if os.path.exists(stress_out) else {}
    stress_rc = sp.returncode
    stress_elapsed = round(time.time() - stress_start, 3)
    final = json.load(open(os.path.join(w, "final_result.json")))
    ref = json.load(open(os.path.join(RUNS, "scale_1x", "final_result.json")))
    ana = analyze_run(w)
    out = {
        "exit_code": rc,
        "stress_gib": args.gib,
        "stress_hold_s": args.hold_s,
        "stress_start_after_s": stress_proc_started_after_s,
        "scheduler_finished_after_s": stress_end_monitor,
        "stress_proc_exit": stress_rc,
        "stress_proc": stress_info,
        "stress_proc_elapsed_s": stress_elapsed,
        "result_equal_to_scale_1x": results_equal(final["result"], ref["result"]),
        "result": final["result"],
        "elapsed_active_s": final["totals"]["elapsed_active_s"],
        "peak_tree_rss_sampled_gib": ana["derived"]["peak_tree_rss_sampled_gib"],
        "peak_tree_rss_upper_bound_gib": ana["derived"]["peak_tree_rss_upper_bound_gib"],
        "paused_seconds": final["totals"]["paused_seconds"],
        "paused_events": final["totals"]["paused_events"],
        "throttled_seconds": final["totals"]["throttled_seconds"],
        "min_mem_available_gib": ana["derived"]["min_mem_available_gib"],
        "max_waiting_tasks_on_disk": ana["derived"]["max_waiting_tasks_on_disk"],
        "max_waiting_mib_on_disk": ana["derived"]["max_waiting_mib_on_disk"],
        "adaptations": final["totals"]["adaptations"],
        "adaptation_breakdown": ana["derived"]["adaptation_breakdown"],
        "min_concurrency_seen": ana["derived"]["min_concurrency_seen"],
        "max_batch_seen": ana["derived"]["max_batch_seen"],
    }
    with open(os.path.join(RUNS, "stress_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


def _db_counts(db):
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
        cur = conn.execute("SELECT state, COUNT(*) FROM tasks GROUP BY state")
        d = dict(cur.fetchall())
        conn.close()
        return d
    except Exception:
        return {}


def cmd_resume(args):
    os.makedirs(RUNS, exist_ok=True)
    w = wd("resume_1x")
    if os.path.isdir(w):
        shutil.rmtree(w)
    cmd = [PY, "-m", "ordo.scheduler", "--layers", "350", "--workdir", w, "--fresh"]
    so = open(os.path.join(RUNS, "resume_1x_stdout.txt"), "w")
    se = open(os.path.join(RUNS, "resume_1x_stderr.txt"), "w")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=so, stderr=se, start_new_session=True)
    db = os.path.join(w, "queue.db")
    t0 = time.time()
    kill_info = {}
    while time.time() - t0 < 60:
        counts = _db_counts(db)
        if counts.get("done", 0) >= args.kill_after_done and counts.get("running", 0) > 0:
            time.sleep(0.02)
            counts = _db_counts(db)
            os.killpg(p.pid, signal.SIGKILL)
            kill_info = {
                "killed_at_s": round(time.time() - t0, 3),
                "states_at_kill": counts,
                "pid": p.pid,
            }
            break
        if p.poll() is not None:
            break
        time.sleep(0.02)
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    so.close()
    se.close()
    time.sleep(0.5)
    # vérifie qu'il ne reste aucun worker vivant du premier process
    payloads_after_kill = len(os.listdir(os.path.join(w, "payloads"))) if os.path.isdir(os.path.join(w, "payloads")) else 0
    states_after_kill = _db_counts(db)
    so2 = open(os.path.join(RUNS, "resume_1x_part2_stdout.txt"), "w")
    se2 = open(os.path.join(RUNS, "resume_1x_part2_stderr.txt"), "w")
    t_res = time.time()
    p2 = subprocess.run(
        [PY, "-m", "ordo.scheduler", "--layers", "350", "--workdir", w, "--resume"],
        cwd=ROOT, stdout=so2, stderr=se2,
    )
    so2.close()
    se2.close()
    resume_run_seconds = time.time() - t_res
    final = json.load(open(os.path.join(w, "final_result.json")))
    ref = json.load(open(os.path.join(RUNS, "scale_1x", "final_result.json")))
    ana = analyze_run(w)
    out = {
        "kill": kill_info,
        "states_after_kill": states_after_kill,
        "payloads_on_disk_after_kill": payloads_after_kill,
        "resume_exit_code": p2.returncode,
        "resume_run_seconds": round(resume_run_seconds, 3),
        "resume_info": final.get("resume"),
        "result_equal_to_scale_1x": results_equal(final["result"], ref["result"]),
        "result": final["result"],
        "elapsed_active_total_s": final["totals"]["total_active_s_across_resumes"],
        "elapsed_active_last_segment_s": final["totals"]["elapsed_active_s"],
        "replayed_tasks_attempts_gt1": ana["derived"]["replayed_tasks_attempts_gt1"],
        "peak_tree_rss_gib": ana["derived"]["peak_tree_rss_sampled_gib"],
        "spill_written_gib": ana["derived"]["spill_written_gib"],
        "db_states": ana["derived"]["db_states"],
    }
    with open(os.path.join(RUNS, "resume_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


def cmd_scale(args):
    os.makedirs(RUNS, exist_ok=True)
    for name, layers in (("scale_1x", 350), ("scale_2x", 700), ("scale_4x", 1400)):
        w = wd(name)
        if os.path.isdir(w):
            shutil.rmtree(w)
        t0 = time.time()
        rc = run_sched(w, layers, fresh=True, log_prefix=w)
        print(json.dumps({"run": name, "layers": layers, "exit": rc, "wall_s": round(time.time() - t0, 2)}), flush=True)


def cmd_report(args):
    report = {}
    if os.path.exists(os.path.join(RUNS, "refcheck.json")):
        report["refcheck"] = json.load(open(os.path.join(RUNS, "refcheck.json")))
    scale = {}
    for name, layers, neurons in (("scale_1x", 350, 1433600), ("scale_2x", 700, 2867200), ("scale_4x", 1400, 5734400)):
        w = wd(name)
        if os.path.exists(os.path.join(w, "final_result.json")):
            a = analyze_run(w)
            scale[name] = {
                "layers": layers,
                "neurons": neurons,
                "weights_gib": round(layers * 4096 * (512 * 4 + 4) / 2**30, 3),
                "result": a["result"],
                "derived": a["derived"],
            }
    report["scale"] = scale
    # cohérence des préfixes de couches
    prefix = {}
    try:
        def layers_res(name):
            return [json.loads(l) for l in open(os.path.join(wd(name), "layers_result.jsonl"))]
        l1, l2, l4 = layers_res("scale_1x"), layers_res("scale_2x"), layers_res("scale_4x")
        prefix = {
            "2x_first_350_equal_1x": l1 == l2[:350],
            "4x_first_700_equal_2x": l2 == l4[:700],
        }
    except Exception as e:
        prefix = {"error": repr(e)}
    report["prefix_checks"] = prefix
    # naïf
    naive = {}
    for name, fname in (("naive_1x", "naive_1x.json"), ("naive_2x", "naive_2x.json"), ("naive_4x_limited", "naive_4x_limited.json")):
        p = os.path.join(RUNS, fname)
        if os.path.exists(p):
            d = json.load(open(p))
            naive[name] = {k: v for k, v in d.items() if k not in ("result",)}
            naive[name]["result"] = d.get("result")
    report["naive"] = naive
    if os.path.exists(os.path.join(RUNS, "stress_summary.json")):
        report["stress"] = json.load(open(os.path.join(RUNS, "stress_summary.json")))
    if os.path.exists(os.path.join(RUNS, "resume_summary.json")):
        report["resume"] = json.load(open(os.path.join(RUNS, "resume_summary.json")))
    with open(os.path.join(RUNS, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("refcheck")
    p.add_argument("--sample-layers", type=int, default=8)
    p.set_defaults(func=cmd_refcheck)

    p = sub.add_parser("naive-full")
    p.set_defaults(func=cmd_naive_full)

    p = sub.add_parser("scale")
    p.set_defaults(func=cmd_scale)

    p = sub.add_parser("stress")
    p.add_argument("--gib", type=float, default=4.8)
    p.add_argument("--hold-s", type=float, default=7.0)
    p.add_argument("--delay-s", type=float, default=3.5)
    p.set_defaults(func=cmd_stress)

    p = sub.add_parser("resume")
    p.add_argument("--kill-after-done", type=int, default=1500)
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("report")
    p.set_defaults(func=cmd_report)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
