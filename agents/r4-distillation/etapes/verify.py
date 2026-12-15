#!/usr/bin/env python3
"""Apply and verify the step/paquet engine on the R4 distillation brick.

Runs:
  1. direct baseline (one process, no engine) on the same pipeline;
  2. historical lab3.py student run with the same cache/seed/steps;
  3. full staged plan through pulse_essaim.engine (teacher, cache, distil, eval, export);
  4. invariance checks (bit-exact weights/cache/eval/export) and split-packet tests;
  5. resume test after a real SIGKILL of the process group;
  6. packet-level tests: exact ordered additions, disk guard, memory guard (low + 5.80 GB);
  7. writes results/mesures.json, stages.csv and trace copies.
"""
import argparse
import csv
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
WORKSPACE = os.path.dirname(ROOT)

import numpy as np
import torch

import r4lib as R
from pulse_essaim.measure import (CEILING_BYTES, GUARD_BYTES, free_mem_bytes,
                                  total_mem_bytes)
from paquets.engine import PacketEngine, EngineConfig, DiskLimitExceeded


def clean_env():
    env = dict(os.environ)
    env.update({
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1",
    })
    return env


def load_trace(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def state_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["model_state"], ck.get("opt_state"), ck.get("step"), ck.get("rng_state")


def model_state_sha(sd):
    h = __import__("hashlib").sha256()
    for k in sd:
        h.update(R.tensor_raw_bytes(sd[k]))
    return h.hexdigest()


def compare_states(sd_a, sd_b):
    keys = list(sd_a.keys())
    same_keys = keys == list(sd_b.keys())
    unequal = []
    md = 0.0
    for k in keys:
        if k not in sd_b or not torch.equal(sd_a[k], sd_b[k]):
            unequal.append(k)
            if k in sd_b:
                md = max(md, float((sd_a[k] - sd_b[k]).abs().max()))
    return {
        "same_keys": same_keys,
        "all_equal_bitwise": same_keys and not unequal,
        "unequal_tensors": unequal,
        "max_abs_diff": md,
        "tensors": len(keys),
        "sha_model_state_a": model_state_sha(sd_a),
        "sha_model_state_b": model_state_sha(sd_b),
    }


def compare_opt(opt_a, opt_b):
    try:
        import io
        ba = io.BytesIO()
        bb = io.BytesIO()
        torch.save(opt_a, ba)
        torch.save(opt_b, bb)
        return {"bytes_equal": ba.getvalue() == bb.getvalue(),
                "sha_a": __import__("hashlib").sha256(ba.getvalue()).hexdigest(),
                "sha_b": __import__("hashlib").sha256(bb.getvalue()).hexdigest()}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def copy_trace(src, dst):
    if os.path.exists(src):
        shutil.copyfile(src, dst)


def packet_disk_guard_test(runs):
    out = {}
    wd = os.path.join(runs, "pkt", "disk_bad")
    if os.path.exists(wd):
        shutil.rmtree(wd)
    os.makedirs(os.path.dirname(wd), exist_ok=True)
    def compute(units):
        return b"x" * (81920 * len(units))
    cfg = EngineConfig(disk_quota_bytes=300_000, disk_reserve_bytes=0)
    eng = PacketEngine(wd, cfg)
    try:
        try:
            eng.run("disk_guard_refuse", range(0, 16), compute,
                    bytes_per_unit=1_000_000, disk_bytes_per_unit=81920,
                    keep_parts=True)
            out["refused"] = False
            out["error"] = None
        except DiskLimitExceeded as e:
            out["refused"] = True
            out["message"] = str(e)
            out["required_bytes"] = e.required_bytes
            out["available_bytes"] = e.available_bytes
            out["max_units"] = e.max_units
            out["units_requested"] = e.units_requested
        out["pending_after_refusal"] = eng.pending_units()
        out["part_files_after_refusal"] = len(os.listdir(eng.parts_dir))
        out["queue_db_exists"] = os.path.exists(eng.db_path)
    finally:
        eng.close()
    # Exact boundary accepted: 16 * 81920 = 1 310 720 bytes
    wd2 = os.path.join(runs, "pkt", "disk_ok")
    if os.path.exists(wd2):
        shutil.rmtree(wd2)
    cfg2 = EngineConfig(disk_quota_bytes=1_310_720, disk_reserve_bytes=0)
    eng2 = PacketEngine(wd2, cfg2)
    try:
        res = eng2.run("disk_guard_ok", range(0, 16), compute,
                       bytes_per_unit=1_000_000, disk_bytes_per_unit=81920,
                       keep_parts=True)
        out["boundary_accepted"] = True
        out["boundary_output_bytes"] = res.disk_output_bytes
        out["boundary_packets"] = res.packets
        out["boundary_pending_final"] = res.pending_final
        out["boundary_disk_guard_enabled"] = res.disk_guard_enabled
    finally:
        eng2.close()
    return out


def ordered_addition_test(runs):
    vals = [1.0] + [1e-16] * 1024
    wd = os.path.join(runs, "pkt", "order")
    if os.path.exists(wd):
        shutil.rmtree(wd)
    os.makedirs(os.path.dirname(wd), exist_ok=True)
    eng = PacketEngine(wd, EngineConfig(max_packet_units=4, disk_reserve_bytes=0))
    try:
        def compute(units):
            out = bytearray()
            for u in units:
                out += struct.pack("<d", vals[int(u)])
            return bytes(out)

        res = eng.run("ordered", range(0, len(vals)), compute,
                      bytes_per_unit=8, disk_bytes_per_unit=8, keep_parts=True)

        def step(acc, chunk):
            for (v,) in struct.iter_unpack("<d", chunk):
                acc += v
            return acc

        ordered = eng.ordered_reduce(0.0, step)
        packets = res.packets
        part_files = eng.part_file_count()
    finally:
        eng.close()
    direct = 0.0
    for v in vals:
        direct += v
    naive = 0.0
    for i in range(0, len(vals), 4):
        s = 0.0
        for v in vals[i:i + 4]:
            s += v
        naive += s
    hx = lambda x: struct.pack("<d", x).hex()
    return {
        "terms": len(vals),
        "packets": packets,
        "part_files": part_files,
        "direct_hex": hx(direct),
        "ordered_hex": hx(ordered),
        "naive_grouped_hex": hx(naive),
        "ordered_equals_direct": hx(ordered) == hx(direct),
        "naive_equals_direct": hx(naive) == hx(direct),
    }


def run_guard(runs, name, guard_bytes, target_bytes, chunk_bytes, sleep_s):
    rd = os.path.join(runs, name)
    cmd = [sys.executable, os.path.join(ROOT, "run_r4.py"), "--plan", "guard",
           "--run-dir", rd, "--fresh", "--guard-bytes", str(guard_bytes),
           "--guard-target-bytes", str(target_bytes),
           "--guard-chunk-bytes", str(chunk_bytes),
           "--guard-sleep", str(sleep_s)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=clean_env(),
                       capture_output=True, text=True)
    wall = time.time() - t0
    rows = load_trace(os.path.join(rd, "trace.jsonl"))
    row = rows[-1] if rows else {}
    return {
        "guard_bytes": guard_bytes,
        "target_bytes": target_bytes,
        "chunk_bytes": chunk_bytes,
        "returncode": p.returncode,
        "status": row.get("status"),
        "exitcode": row.get("exitcode"),
        "killed_by_guard": row.get("killed_by_guard"),
        "guard_tripped_worker": row.get("guard_tripped"),
        "child_peak_rss": row.get("child_peak_rss"),
        "live_peak_rss": row.get("live_peak_rss"),
        "vmhwm": row.get("vmhwm"),
        "wall_s": wall,
        "guard_margin_under_6_04GB": (6_040_000_000 - row.get("child_peak_rss", 0)),
        "trace_row": row,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(WORKSPACE, "data"))
    ap.add_argument("--runs-dir", default="/tmp/r4_etapes_runs")
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--rows", type=int, default=8192)
    ap.add_argument("--teacher-steps", type=int, default=8)
    ap.add_argument("--teacher-blocks", type=int, default=2)
    ap.add_argument("--student-steps", type=int, default=120)
    ap.add_argument("--student-blocks", type=int, default=3)
    ap.add_argument("--cache-chunks", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--skip-big-guard", action="store_true")
    a = ap.parse_args()
    data_dir = os.path.abspath(a.data_dir)
    runs = os.path.abspath(a.runs_dir)
    results = os.path.abspath(a.results_dir)
    os.makedirs(runs, exist_ok=True)
    os.makedirs(results, exist_ok=True)
    env = clean_env()
    t_all = time.time()

    # ---------------- 1. direct baseline ----------------
    direct_dir = os.path.join(runs, "direct")
    if os.path.exists(direct_dir):
        shutil.rmtree(direct_dir)
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.join(ROOT, "run_direct.py"),
                        "--out-dir", direct_dir, "--data-dir", data_dir,
                        "--rows", str(a.rows), "--teacher-steps", str(a.teacher_steps),
                        "--student-steps", str(a.student_steps),
                        "--threads", str(a.threads)],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    direct_wall = time.time() - t0
    if p.returncode != 0:
        print(p.stdout, p.stderr)
        raise SystemExit("direct run failed")
    direct_sum = json.load(open(os.path.join(direct_dir, "direct_summary.json")))
    direct_eval = json.load(open(os.path.join(direct_dir, "eval.json")))

    # ---------------- 2. historical lab3.py reference ----------------
    lab3_script = os.path.join(WORKSPACE, "results", "recherche",
                               "distillation-tour3", "code", "lab3.py")
    lab3_out = os.path.join(runs, "lab3")
    if os.path.exists(lab3_out):
        shutil.rmtree(lab3_out)
    os.makedirs(lab3_out, exist_ok=True)
    lab3_res = {"available": os.path.exists(lab3_script)}
    if lab3_res["available"]:
        cmd = [sys.executable, lab3_script, "train", "--name", "lab3_ref",
               "--outdir", lab3_out, "--d", "64", "--layers", "2",
               "--heads", "4", "--ctx", "64", "--batch", "32", "--lr", "3e-3",
               "--max-steps", str(a.student_steps), "--minutes", "30",
               "--seed", "0", "--threads", str(a.threads), "--mode", "kdc",
               "--cache", os.path.join(direct_dir, "cache.npy"),
               "--temp", "1", "--lam", "1",
               "--train-file", os.path.join(data_dir, "train.txt")]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=WORKSPACE, env=env, capture_output=True, text=True)
        lab3_res["wall_s"] = time.time() - t0
        lab3_res["returncode"] = p.returncode
        if p.returncode != 0:
            lab3_res["stderr_tail"] = p.stderr[-1000:]
        else:
            ck = torch.load(os.path.join(lab3_out, "lab3_ref.pt"),
                            map_location="cpu", weights_only=False)
            lab3_res["cfg"] = ck.get("cfg")
            # full-precision eval with our evaluate_direct
            vocab = R.load_vocab(os.path.join(data_dir, "vocab.json"))
            stoi = R.stoi_from(vocab)
            val = R.load_ids(os.path.join(data_dir, "val.txt"), stoi)
            m = R.build(ck["cfg"], len(vocab))
            m.load_state_dict(ck["model"])
            lab3_res["bpc_full"] = R.evaluate_direct(m, val, ck["cfg"]["ctx"])
            lab3_res["bpc_json_rounded"] = json.load(
                open(os.path.join(lab3_out, "lab3_ref.json")))["bpc_final"]
            R.export_direct(ck["model"], os.path.join(lab3_out, "model.bin"),
                            os.path.join(lab3_out, "index.json"))
            lab3_res["model_sha256"] = R.sha256_file(
                os.path.join(lab3_out, "model.bin"))

    # ---------------- 3. staged plan through the engine ----------------
    staged_dir = os.path.join(runs, "staged")
    if os.path.exists(staged_dir):
        shutil.rmtree(staged_dir)
    cmd = [sys.executable, os.path.join(ROOT, "run_r4.py"), "--plan", "full",
           "--run-dir", staged_dir, "--data-dir", data_dir, "--fresh",
           "--rows", str(a.rows), "--teacher-steps", str(a.teacher_steps),
           "--teacher-blocks", str(a.teacher_blocks),
           "--student-steps", str(a.student_steps),
           "--student-blocks", str(a.student_blocks),
           "--cache-chunks", str(a.cache_chunks),
           "--threads", str(a.threads)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    staged_wall = time.time() - t0
    if p.returncode != 0:
        print(p.stdout, p.stderr)
        raise SystemExit("staged run failed")
    staged_summary = json.load(open(os.path.join(staged_dir, "summary.json")))
    trace_full = load_trace(os.path.join(staged_dir, "trace.jsonl"))
    ckdir = os.path.join(staged_dir, "ckpt")

    # ---------------- 4. invariance comparisons ----------------
    t_sd, t_opt, t_step_a, t_rng = state_model(
        os.path.join(direct_dir, "teacher_state.pt"))
    t_sd_s, t_opt_s, t_step_b, t_rng_s = state_model(
        os.path.join(ckdir, f"teacher_train_{a.teacher_blocks - 1:02d}", "state.pt"))
    teacher_cmp = compare_states(t_sd, t_sd_s)
    teacher_cmp.update({"step_direct": t_step_a, "step_staged": t_step_b,
                        "rng_state_equal": t_rng == t_rng_s,
                        "opt": compare_opt(t_opt, t_opt_s)})

    cache_direct = os.path.join(direct_dir, "cache.npy")
    cache_staged = os.path.join(ckdir, "cache_merge", "cache.npy")
    ca = np.load(cache_direct)
    cb = np.load(cache_staged)
    cache_cmp = {
        "sha_direct": R.sha256_file(cache_direct),
        "sha_staged": R.sha256_file(cache_staged),
        "sha_equal": R.sha256_file(cache_direct) == R.sha256_file(cache_staged),
        "array_equal": bool(np.array_equal(ca, cb)),
        "max_abs_diff": float(np.abs(ca.astype(np.float32) - cb.astype(np.float32)).max()),
        "shape": list(ca.shape), "dtype": str(ca.dtype),
        "bytes": os.path.getsize(cache_direct),
    }
    chunk_metas = [json.load(open(os.path.join(
        ckdir, f"cache_{ci:02d}", "chunk.json"))) for ci in range(a.cache_chunks)]

    s_sd, s_opt, s_step_a, s_rng = state_model(
        os.path.join(direct_dir, "student_state.pt"))
    s_sd_s, s_opt_s, s_step_b, s_rng_s = state_model(
        os.path.join(ckdir, f"student_train_{a.student_blocks - 1:02d}", "state.pt"))
    student_cmp = compare_states(s_sd, s_sd_s)
    student_cmp.update({"step_direct": s_step_a, "step_staged": s_step_b,
                        "rng_state_equal": s_rng == s_rng_s,
                        "opt": compare_opt(s_opt, s_opt_s)})

    eval_staged = json.load(open(os.path.join(ckdir, "student_eval", "eval.json")))
    eval_cmp = {
        "bpc_direct": direct_eval["bpc"],
        "bpc_staged": eval_staged["bpc"],
        "diff": abs(direct_eval["bpc"] - eval_staged["bpc"]),
        "equal_bitwise": direct_eval["bpc"] == eval_staged["bpc"],
        "ordered_reduction": eval_staged.get("ordered_reduction"),
        "batches": eval_staged.get("batches"),
        "packets": eval_staged.get("packets"),
    }
    if lab3_res.get("returncode") == 0:
        direct_sd, _, _, _ = state_model(os.path.join(direct_dir, "student_state.pt"))
        lab3_sd = torch.load(os.path.join(lab3_out, "lab3_ref.pt"),
                             map_location="cpu", weights_only=False)["model"]
        lab3_res["state_vs_direct"] = compare_states(direct_sd, lab3_sd)
        lab3_res["state_vs_staged"] = compare_states(lab3_sd, s_sd_s)
        lab3_res["bpc_diff_staged"] = abs(lab3_res["bpc_full"] - eval_staged["bpc"])
        lab3_res["bpc_equal_staged"] = lab3_res["bpc_full"] == eval_staged["bpc"]

    export_bin_direct = os.path.join(direct_dir, "model.bin")
    export_bin_staged = os.path.join(ckdir, "student_export", "model.bin")
    export_json = json.load(open(os.path.join(ckdir, "student_export", "export.json")))
    export_cmp = {
        "sha_direct": R.sha256_file(export_bin_direct),
        "sha_staged": R.sha256_file(export_bin_staged),
        "sha_equal": R.sha256_file(export_bin_direct) == R.sha256_file(export_bin_staged),
        "bytes": os.path.getsize(export_bin_staged),
        "json_sha_equals_file": export_json["sha256"] == R.sha256_file(export_bin_staged),
        "index_bytes_equal": open(os.path.join(direct_dir, "index.json"), "rb").read()
                             == open(os.path.join(ckdir, "student_export", "index.json"), "rb").read(),
        "index_parsed_equal": json.load(open(os.path.join(direct_dir, "index.json")))
                              == json.load(open(os.path.join(ckdir, "student_export", "index.json"))),
        "packets": export_json["packets"],
        "max_packet_units": export_json["max_packet_units"],
        "tensor_count": export_json["tensor_count"],
    }
    if lab3_res.get("returncode") == 0:
        export_cmp["sha_lab3"] = lab3_res["model_sha256"]
        export_cmp["lab3_sha_equal"] = lab3_res["model_sha256"] == export_cmp["sha_staged"]

    # ---------------- 5. split-packet invariance tests ----------------
    # 5a. cache built with max_packet_units=1 (16 packets of 1 unit)
    split_dir = os.path.join(runs, "split_cache")
    if os.path.exists(split_dir):
        shutil.rmtree(split_dir)
    os.makedirs(split_dir, exist_ok=True)
    n_groups = a.rows // (64 * 8)
    plan = {
        "name": "r4_split_cache", "run_dir": split_dir,
        "guard_bytes": GUARD_BYTES,
        "stages": [{
            "id": "cache_split", "label": "cache avec 1 unite par paquet",
            "module": "r4_stages", "func": "cache_build",
            "args": {"data_dir": data_dir, "rows": a.rows, "stride": 64,
                     "win_batch": 8, "group_lo": 0, "group_hi": n_groups,
                     "threads": a.threads, "bytes_per_unit": 8_000_000,
                     "packet_max_units": 1},
            "inputs": {"teacher": os.path.join(direct_dir, "teacher_state.pt")},
            "outputs": ["chunk.raw", "chunk.json"], "free_inputs": False,
        }],
    }
    plan_path = os.path.join(split_dir, "plan_input.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f)
    p = subprocess.run([sys.executable, "-m", "pulse_essaim.engine",
                        "--plan", plan_path, "--quiet"],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    split_chunk = json.load(open(os.path.join(
        split_dir, "ckpt", "cache_split", "chunk.json")))
    split_cache = {
        "returncode": p.returncode,
        "packets": split_chunk["packets"],
        "max_packet_units": split_chunk["max_packet_units"],
        "min_packet_units": split_chunk["min_packet_units"],
        "sha256": split_chunk["sha256"],
        "sha_equals_direct_raw": split_chunk["sha256"] == direct_sum["cache_raw_sha256"],
        "bytes_equal_direct_raw": split_chunk["bytes"] == os.path.getsize(os.path.join(direct_dir, "cache_direct.raw")),
    }

    # 5b. export with max_packet_units=2
    split_e_dir = os.path.join(runs, "split_export")
    if os.path.exists(split_e_dir):
        shutil.rmtree(split_e_dir)
    os.makedirs(split_e_dir, exist_ok=True)
    plan = {
        "name": "r4_split_export", "run_dir": split_e_dir,
        "guard_bytes": GUARD_BYTES,
        "stages": [{
            "id": "export_split", "label": "export avec 2 tenseurs par paquet",
            "module": "r4_stages", "func": "student_export",
            "args": {"data_dir": data_dir, "threads": a.threads,
                     "packet_max_units": 2},
            "inputs": {"state": os.path.join(direct_dir, "student_state.pt")},
            "outputs": ["model.bin", "index.json", "export.json"],
            "free_inputs": False,
        }],
    }
    plan_path = os.path.join(split_e_dir, "plan_input.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f)
    p = subprocess.run([sys.executable, "-m", "pulse_essaim.engine",
                        "--plan", plan_path, "--quiet"],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    split_ej = json.load(open(os.path.join(
        split_e_dir, "ckpt", "export_split", "export.json")))
    split_export = {
        "returncode": p.returncode,
        "packets": split_ej["packets"],
        "max_packet_units": split_ej["max_packet_units"],
        "min_packet_units": split_ej["min_packet_units"],
        "sha256": split_ej["sha256"],
        "sha_equals_direct": split_ej["sha256"] == export_cmp["sha_direct"],
    }

    # ---------------- 6. resume test after real SIGKILL ----------------
    resume_dir = os.path.join(runs, "resume")
    if os.path.exists(resume_dir):
        shutil.rmtree(resume_dir)
    cmd = [sys.executable, os.path.join(ROOT, "run_r4.py"), "--plan", "full",
           "--run-dir", resume_dir, "--data-dir", data_dir, "--fresh",
           "--rows", str(a.rows), "--teacher-steps", str(a.teacher_steps),
           "--teacher-blocks", str(a.teacher_blocks),
           "--student-steps", str(a.student_steps),
           "--student-blocks", str(a.student_blocks),
           "--cache-chunks", str(a.cache_chunks),
           "--threads", str(a.threads)]
    trace_resume = os.path.join(resume_dir, "trace.jsonl")
    log_path = os.path.join(resume_dir, "first_run.log")
    os.makedirs(resume_dir, exist_ok=True)
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    killed = False
    while time.time() - t0 < 180:
        rows = load_trace(trace_resume)
        ok = [r for r in rows if r.get("status") == "ok" and not r.get("resumed")]
        if proc.poll() is not None:
            break
        if len(ok) >= 2:
            time.sleep(0.6)
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    killed = True
                except ProcessLookupError:
                    pass
            break
        time.sleep(0.05)
    try:
        proc.wait(timeout=10)
    except Exception:
        pass
    log.close()
    rows_before = load_trace(trace_resume)
    before_ok = [r["stage_id"] for r in rows_before if r.get("status") == "ok"]
    cmd2 = list(cmd)
    cmd2.remove("--fresh")
    cmd2.append("--resume")
    t0 = time.time()
    p2 = subprocess.run(cmd2, cwd=ROOT, env=env, capture_output=True, text=True)
    resume_wall = time.time() - t0
    rows_after = load_trace(trace_resume)
    resumed = [r["stage_id"] for r in rows_after if r.get("resumed")]
    after_ok = [r["stage_id"] for r in rows_after
                if r.get("status") == "ok" and not r.get("resumed")]
    # final artifacts after resume
    r_sd, _, _, _ = state_model(os.path.join(
        resume_dir, "ckpt", f"student_train_{a.student_blocks - 1:02d}", "state.pt"))
    resume_cmp = {
        "killed": killed,
        "ok_before_kill": before_ok,
        "returncode_after_resume": p2.returncode,
        "resumed_stages": resumed,
        "new_ok_stages_after_resume": after_ok,
        "resume_wall_s": resume_wall,
        "student_state_equal_staged": compare_states(s_sd_s, r_sd)["all_equal_bitwise"],
        "cache_sha_equal_staged": R.sha256_file(os.path.join(
            resume_dir, "ckpt", "cache_merge", "cache.npy")) == cache_cmp["sha_staged"],
        "export_sha_equal_staged": R.sha256_file(os.path.join(
            resume_dir, "ckpt", "student_export", "model.bin")) == export_cmp["sha_staged"],
        "summary_after_resume": (json.load(open(os.path.join(resume_dir, "summary.json")))
                                  if os.path.exists(os.path.join(resume_dir, "summary.json")) else None),
    }

    # ---------------- 7. packet tests (ordered addition, disk guard) ----------------
    disk_test = packet_disk_guard_test(runs)
    order_test = ordered_addition_test(runs)

    # ---------------- 8. memory guard tests ----------------
    guard_low = run_guard(runs, "guard_low", 300_000_000, 800_000_000,
                          32 * 1024 * 1024, 0.001)
    guard_big = {"skipped": True, "reason": "flag --skip-big-guard"}
    if not a.skip_big_guard:
        avail = free_mem_bytes()
        if avail < 7_000_000_000:
            guard_big = {"skipped": True,
                         "reason": f"MemAvailable {avail} < 7.0 GB"}
        else:
            guard_big = run_guard(runs, "guard_580", 5_800_000_000,
                                  6_400_000_000, 16 * 1024 * 1024, 0.002)
            guard_big["mem_available_before"] = avail

    # ---------------- 9. write measures/report data ----------------
    stages = []
    for r in trace_full:
        row = {k: r.get(k) for k in (
            "stage_id", "label", "status", "wall_s", "compute_s", "vmhwm",
            "rss_start", "rss_end", "child_peak_rss", "live_peak_rss",
            "alloc_bytes", "input_bytes", "freed_bytes", "exitcode",
            "killed_by_guard", "resumed", "note")}
        outs = r.get("outputs") or []
        row["output_bytes"] = sum(o.get("bytes", 0) for o in outs)
        row["metrics"] = r.get("metrics") or {}
        stages.append(row)
    with open(os.path.join(results, "stages.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stage_id", "status", "wall_s", "compute_s", "vmhwm",
                    "child_peak_rss", "rss_start", "rss_end", "alloc_bytes",
                    "input_bytes", "output_bytes", "resumed"])
        for s in stages:
            w.writerow([s["stage_id"], s["status"],
                        round(s["wall_s"], 3) if s["wall_s"] is not None else "",
                        round(s["compute_s"], 3) if s["compute_s"] is not None else "",
                        s["vmhwm"], s["child_peak_rss"], s["rss_start"],
                        s["rss_end"], s["alloc_bytes"], s["input_bytes"],
                        s["output_bytes"], s["resumed"]])
    copy_trace(os.path.join(staged_dir, "trace.jsonl"),
               os.path.join(results, "trace_full.jsonl"))
    copy_trace(trace_resume, os.path.join(results, "trace_resume.jsonl"))
    copy_trace(os.path.join(runs, "guard_low", "trace.jsonl"),
               os.path.join(results, "trace_guard_low.jsonl"))
    copy_trace(os.path.join(runs, "guard_580", "trace.jsonl"),
               os.path.join(results, "trace_guard_580.jsonl"))
    shutil.copyfile(os.path.join(direct_dir, "direct_summary.json"),
                    os.path.join(results, "direct_summary.json"))

    max_child = max((s["child_peak_rss"] or 0) for s in stages)
    max_vmhwm = max((s["vmhwm"] or 0) for s in stages)
    total_compute = sum((s["compute_s"] or 0) for s in stages)
    total_wall_stages = sum((s["wall_s"] or 0) for s in stages)
    mesures = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cpus": os.cpu_count(),
            "mem_total_bytes": total_mem_bytes(),
            "ceiling_bytes": CEILING_BYTES,
            "guard_bytes": GUARD_BYTES,
            "threads_used": a.threads,
            "runs_dir": runs,
        },
        "config": {
            "teacher": {"cfg": R.TEACHER_CFG, "steps": a.teacher_steps,
                        "blocks": a.teacher_blocks, "lr": 8e-4, "batch": 32},
            "cache": {"rows": a.rows, "stride": 64, "win_batch": 8,
                      "chunks": a.cache_chunks,
                      "vocab": 80, "dtype": "float16",
                      "chunk_meta": chunk_metas},
            "student": {"cfg": R.STUDENT_CFG, "steps": a.student_steps,
                        "blocks": a.student_blocks, "lr": 3e-3, "batch": 32,
                        "temp": 1.0, "lam": 1.0},
        },
        "direct": {
            "wall_s_subprocess": direct_wall,
            "peak_rss_bytes": direct_sum["peak_rss_bytes"],
            "bpc": direct_sum["bpc"],
            "model_sha256": direct_sum["model_sha256"],
            "cache_sha256": direct_sum["cache_sha256"],
            "cache_raw_sha256": direct_sum["cache_raw_sha256"],
            "teacher_train": direct_sum["teacher_train"],
            "student_train": direct_sum["student_train"],
        },
        "staged": {
            "summary": staged_summary,
            "wall_s_subprocess": staged_wall,
            "max_child_peak_rss": max_child,
            "max_vmhwm": max_vmhwm,
            "sum_stage_wall_s": total_wall_stages,
            "sum_stage_compute_s": total_compute,
            "stages": stages,
        },
        "invariance": {
            "teacher_state": teacher_cmp,
            "cache": cache_cmp,
            "student_state": student_cmp,
            "eval_bpc": eval_cmp,
            "export": export_cmp,
            "lab3_reference": lab3_res,
            "split_cache_max_packet_units_1": split_cache,
            "split_export_max_packet_units_2": split_export,
        },
        "tests": {
            "resume_after_sigkill": resume_cmp,
            "disk_guard": disk_test,
            "ordered_addition": order_test,
            "guard_low_threshold": guard_low,
            "guard_5800000000": guard_big,
        },
        "all_invariance_ok": bool(
            teacher_cmp["all_equal_bitwise"] and cache_cmp["sha_equal"]
            and student_cmp["all_equal_bitwise"] and eval_cmp["equal_bitwise"]
            and export_cmp["sha_equal"] and split_cache["sha_equals_direct_raw"]
            and split_export["sha_equals_direct"]
            and (lab3_res.get("state_vs_staged", {}).get("all_equal_bitwise", False)
                 if lab3_res.get("returncode") == 0 else True)
            and resume_cmp["student_state_equal_staged"]
        ),
        "verify_wall_s": time.time() - t_all,
    }
    with open(os.path.join(results, "mesures.json"), "w", encoding="utf-8") as f:
        json.dump(mesures, f, ensure_ascii=False, indent=1)
    out = {
        "verify_wall_s": round(mesures["verify_wall_s"], 1),
        "direct_wall_s": round(direct_wall, 2),
        "direct_peak_rss_MB": round(direct_sum["peak_rss_bytes"] / 1e6, 1),
        "staged_wall_s": round(staged_wall, 2),
        "staged_max_child_peak_MB": round(max_child / 1e6, 1),
        "staged_max_vmhwm_MB": round(max_vmhwm / 1e6, 1),
        "all_invariance_ok": mesures["all_invariance_ok"],
        "teacher_equal": teacher_cmp["all_equal_bitwise"],
        "student_equal": student_cmp["all_equal_bitwise"],
        "cache_sha_equal": cache_cmp["sha_equal"],
        "eval_equal": eval_cmp["equal_bitwise"],
        "export_sha_equal": export_cmp["sha_equal"],
        "lab3_equal": lab3_res.get("state_vs_staged", {}).get("all_equal_bitwise"),
        "resume_resumed": resumed,
        "guard_low": {k: guard_low.get(k) for k in (
            "status", "child_peak_rss", "wall_s", "returncode")},
        "guard_big": {k: guard_big.get(k) for k in (
            "skipped", "status", "child_peak_rss", "wall_s", "returncode",
            "guard_margin_under_6_04GB", "reason")},
        "disk_guard_refused": disk_test.get("refused"),
        "ordered_equals_direct": order_test.get("ordered_equals_direct"),
        "naive_equals_direct": order_test.get("naive_equals_direct"),
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
