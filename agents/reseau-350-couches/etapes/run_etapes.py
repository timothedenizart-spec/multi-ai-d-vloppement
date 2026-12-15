"""Orchestration des mesures par etapes pour la brique 350 couches x 4096.

Exemples :
  python run_etapes.py network  --state-dir /.../state --work-dir /.../work
  python run_etapes.py packets  --state-dir /.../state --work-dir /.../work
  python run_etapes.py group    --state-dir /.../state --work-dir /.../work
  python run_etapes.py selection --state-dir /.../state --work-dir /.../work
  python run_etapes.py scale    --state-dir /.../state --work-dir /.../work --widths 8192
  python run_etapes.py diskguard ...
  python run_etapes.py resume ...
  python run_etapes.py summary
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback

import numpy as np

from pulse_essaim import ckpt
from pulse_essaim.engine import run_plan
from pulse_essaim.measure import free_disk_bytes

from etapes_reseau import baseline, plans
from etapes_reseau.common import load_json, sha256_array, write_json
from etapes_reseau.scale_stages import make_scale_weights

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


THREADS = 1  # 1 fil : mesure stable sur cette VM partagee (OpenBLAS 4 fils oscille de 0,8 a 12 s)


def _env_threads():
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = str(THREADS)
    env["OMP_NUM_THREADS"] = str(THREADS)
    env["MKL_NUM_THREADS"] = str(THREADS)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _rows(trace_path):
    rows = []
    if os.path.exists(trace_path):
        with open(trace_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def trace_summary(run_dir):
    rows = _rows(os.path.join(run_dir, "trace.jsonl"))
    # garder la derniere ligne de chaque stage pour les resumes (evite les doublons --resume)
    by_id = {}
    for r in rows:
        by_id[r["stage_id"]] = r
    keep = [r for r in rows if by_id.get(r["stage_id"]) is r]
    compact = []
    for r in keep:
        outs = r.get("outputs", []) or []
        # vmhwm est le pic du worker lui-meme (lu dans /proc/self/status).
        # child_peak_rss (ru_maxrss de wait4) peut heriter du pic du parent avant fork.
        peak = r.get("vmhwm") or r.get("child_peak_rss") or 0
        compact.append({
            "stage_id": r.get("stage_id"),
            "status": r.get("status"),
            "resumed": bool(r.get("resumed")),
            "wall_s": r.get("wall_s"),
            "worker_s": r.get("compute_s"),
            "compute_s": (r.get("metrics") or {}).get("compute_s"),
            "peak_rss_bytes": peak,
            "child_peak_rss": r.get("child_peak_rss"),
            "vmhwm": r.get("vmhwm"),
            "alloc_bytes": r.get("alloc_bytes"),
            "input_bytes": r.get("input_bytes"),
            "output_bytes": sum(o.get("bytes", 0) for o in outs),
            "freed_bytes": r.get("freed_bytes"),
            "note": r.get("note", ""),
        })
    ok = [r for r in keep if r.get("status") == "ok"]
    peaks = [r.get("peak_rss_bytes") or 0 for r in compact]
    return {
        "stages": len(keep),
        "stages_ok": len(ok),
        "all_ok": len(ok) == len(keep) and len(keep) > 0,
        "failed_stages": [r.get("stage_id") for r in keep if r.get("status") != "ok"],
        "peak_rss_bytes": max(peaks or [0]),
        "max_child_peak_rss_bytes": max([r.get("child_peak_rss") or 0 for r in keep] or [0]),
        "max_vmhwm_bytes": max([r.get("vmhwm") or 0 for r in keep] or [0]),
        "sum_wall_s": sum([r.get("wall_s") or 0.0 for r in keep]),
        "sum_worker_s": sum([r.get("compute_s") or 0.0 for r in keep]),
        "sum_compute_s": sum([((r.get("metrics") or {}).get("compute_s") or 0.0)
                              for r in keep]),
        "rows": compact,
    }


def _run_normal(kind, state_dir, x_path, y_path, out_dir, extra=None):
    os.makedirs(out_dir, exist_ok=True)
    cmd = [sys.executable, "-m", "etapes_reseau.baseline", kind,
           "--state-dir", state_dir, "--x", x_path, "--y", y_path, "--out", out_dir]
    if extra:
        cmd += extra
    proc = subprocess.run(cmd, cwd=ROOT, env=_env_threads(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"baseline {kind} echec:\n{proc.stdout}\n{proc.stderr}")
    return load_json(os.path.join(out_dir, "normal.json"))


def _compare_logits(a_path, b_path):
    a = np.load(a_path)
    b = np.load(b_path)
    same_shape = a.shape == b.shape
    if not same_shape:
        return {"identical": False, "shape_a": list(a.shape), "shape_b": list(b.shape)}
    eq = bool(np.array_equal(a, b))
    diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0
    return {
        "identical_bitwise": eq,
        "max_abs_diff": diff,
        "sha_a": sha256_array(a), "sha_b": sha256_array(b),
        "sha_equal": sha256_array(a) == sha256_array(b),
    }


def _final_logits(run_dir, plan):
    last = [s for s in plan["stages"] if "logits.npy" in s.get("outputs", [])][-1]
    return os.path.join(run_dir, "ckpt", last["id"], "logits.npy")


def prewarm_state(state_dir):
    """Lit les memmaps d'etat une fois pour que les deux mesures (normale et etapes)
    travaillent avec le meme etat de cache disque. Aucun tableau n'est garde en RAM."""
    t0 = time.perf_counter()
    total = 0
    for name in ("reps.npy", "outw.npy", "pos.npy", "hist.npy", "lrscale.npy"):
        p = os.path.join(state_dir, name)
        if not os.path.exists(p):
            continue
        with open(p, "rb", buffering=0) as fh:
            while True:
                b = fh.read(16 * 1024 * 1024)
                if not b:
                    break
                total += len(b)
    return {"bytes_read": total, "seconds": time.perf_counter() - t0}


def _mesures_path(mesures_dir, name):
    os.makedirs(mesures_dir, exist_ok=True)
    return os.path.join(mesures_dir, name)


def _load_or_empty(path, default):
    if os.path.exists(path):
        return load_json(path)
    return default


# --------------------------------------------------------------------------- #
# 1. Reseau complet
# --------------------------------------------------------------------------- #
def cmd_network(a):
    work = os.path.join(a.work_dir, "network")
    if os.path.exists(work):
        shutil.rmtree(work)
    run_dir = os.path.join(work, "staged")
    plan = plans.plan_network(run_dir, a.state_dir, packet=a.packet)
    warm = prewarm_state(a.state_dir)
    print(f"[network] plan {len(plan['stages'])} etapes, paquet {a.packet} "
          f"(prechauffe {warm['seconds']:.1f}s)", flush=True)
    summary = run_plan(plan, quiet=False)
    if summary["failed_stage"] is not None:
        raise RuntimeError(f"echec etape {summary['failed_stage']}")
    final = _final_logits(run_dir, plan)
    x_path = os.path.join(run_dir, "ckpt", "prepare", "x.npy")
    y_path = os.path.join(run_dir, "ckpt", "prepare", "y.npy")
    normal = _run_normal("network", a.state_dir, x_path, y_path,
                         os.path.join(work, "normal"))
    cmp = _compare_logits(final, os.path.join(work, "normal", "logits.npy"))
    staged = trace_summary(run_dir)
    res = {
        "brick": "reseau", "protocol": {
            "layers": 350, "width": 4096, "probe": "langue test n=64 seed=23",
            "packet_layers": a.packet, "guard_bytes": plan["guard_bytes"],
            "disk_guard_bytes": plan["disk_guard_bytes"],
            "threads": THREADS, "cache_prewarmed": warm},
        "normal": normal, "staged": staged, "comparison": cmp,
        "verdict": {"invariance": bool(cmp.get("identical_bitwise")),
                    "max_abs_diff": cmp.get("max_abs_diff")},
    }
    out = _mesures_path(a.mesures_dir, "network.json")
    write_json(out, res)
    print(json.dumps({"normal_seconds": round(normal["work_seconds"], 3),
                      "normal_vmhwm_Go": round(normal["vmhwm_bytes"] / 1e9, 3),
                      "staged_wall_s": round(staged["sum_wall_s"], 2),
                      "staged_peak_Mo": round(staged["peak_rss_bytes"] / 1e6, 1),
                      "invariance": cmp.get("identical_bitwise")}, indent=1))
    return res


# --------------------------------------------------------------------------- #
# 2. Choix du paquet
# --------------------------------------------------------------------------- #
def cmd_packets(a):
    work = os.path.join(a.work_dir, "packets")
    if os.path.exists(work):
        shutil.rmtree(work)
    sizes = [int(s) for s in a.sizes]
    first_dir = os.path.join(work, f"p{sizes[0]}")
    plan0 = plans.plan_network(first_dir, a.state_dir, packet=sizes[0])
    # reference normale calculee une seule fois avec la meme sonde
    prep_dir = os.path.join(work, "_prep")
    prep_plan = plans.plan_network(prep_dir, a.state_dir, packet=350)
    # on ne lance que prepare pour obtenir x/y
    prep_plan["stages"] = prep_plan["stages"][:1]
    run_plan(prep_plan, quiet=True)
    warm = prewarm_state(a.state_dir)
    normal = _run_normal("network", a.state_dir,
                         os.path.join(prep_dir, "ckpt", "prepare", "x.npy"),
                         os.path.join(prep_dir, "ckpt", "prepare", "y.npy"),
                         os.path.join(work, "normal"))
    normal_logits = os.path.join(work, "normal", "logits.npy")
    out = {"brick": "reseau", "probe": "langue test n=64 seed=23",
           "guard_bytes": plans.GUARD_BYTES, "threads": THREADS,
           "cache_prewarmed": warm, "normal": normal, "packets": {}}
    for size in sizes:
        rd = os.path.join(work, f"p{size}")
        if os.path.exists(rd):
            shutil.rmtree(rd)
        plan = plans.plan_network(rd, a.state_dir, packet=size)
        t0 = time.perf_counter()
        s = run_plan(plan, quiet=True)
        if s["failed_stage"] is not None:
            out["packets"][str(size)] = {"status": "failed", "failed_stage": s["failed_stage"]}
            continue
        tr = trace_summary(rd)
        final = _final_logits(rd, plan)
        cmp = _compare_logits(final, normal_logits)
        entry = {
            "packet_layers": size, "stages": tr["stages"], "all_ok": tr["all_ok"],
            "peak_rss_bytes": tr["peak_rss_bytes"], "max_vmhwm_bytes": tr["max_vmhwm_bytes"],
            "sum_wall_s": tr["sum_wall_s"], "sum_worker_s": tr["sum_worker_s"],
            "sum_compute_s": tr["sum_compute_s"], "identical_bitwise": cmp["identical_bitwise"],
            "max_abs_diff": cmp["max_abs_diff"],
            "max_stage_wall_s": max([r["wall_s"] or 0 for r in tr["rows"]] or [0]),
            "rows": tr["rows"] if size in (int(a.rows_for),) or a.rows_all else [],
        }
        out["packets"][str(size)] = entry
        print(f"[packets] p={size} stages={tr['stages']} wall={tr['sum_wall_s']:.1f}s "
              f"peak={tr['peak_rss_bytes']/1e6:.1f} MB identique={cmp['identical_bitwise']}",
              flush=True)
    shutil.rmtree(prep_dir, ignore_errors=True)
    path = _mesures_path(a.mesures_dir, "packets.json")
    write_json(path, out)
    return out


# --------------------------------------------------------------------------- #
# 3. Specialistes (groupes entraines)
# --------------------------------------------------------------------------- #
def cmd_group(a):
    work = os.path.join(a.work_dir, "group")
    if os.path.exists(work):
        shutil.rmtree(work)
    path = _mesures_path(a.mesures_dir, "specialistes.json")
    out = _load_or_empty(path, {"brick": "specialistes", "probe": "test n=1200 seed=23",
                                "packet_layers": a.packet, "groups": {}})
    out["packet_layers"] = a.packet
    out["threads"] = THREADS
    warm = prewarm_state(a.state_dir)
    out["cache_prewarmed"] = warm
    for name, task in (("langue", 0), ("compte", 1), ("assoc", 2)):
        rd = os.path.join(work, name, "staged")
        plan = plans.plan_group(rd, a.state_dir, name, task, n=1200, seed=23,
                                packet=a.packet)
        print(f"[group] {name}: {len(plan['stages'])} etapes", flush=True)
        s = run_plan(plan, quiet=True)
        if s["failed_stage"] is not None:
            raise RuntimeError(f"groupe {name}: echec {s['failed_stage']}")
        x = os.path.join(rd, "ckpt", "prepare", "x.npy")
        y = os.path.join(rd, "ckpt", "prepare", "y.npy")
        normal = _run_normal("group", a.state_dir, x, y,
                             os.path.join(work, name, "normal"),
                             extra=["--group", name])
        final = _final_logits(rd, plan)
        cmp = _compare_logits(final, os.path.join(work, name, "normal", "logits.npy"))
        tr = trace_summary(rd)
        final_metrics = tr["rows"][-1]
        out["groups"][name] = {
            "task": task, "normal": normal,
            "staged": tr,
            "staged_last": final_metrics,
            "comparison": cmp,
            "invariance": bool(cmp.get("identical_bitwise")),
        }
        print(f"[group] {name}: normal {normal['work_seconds']:.3f}s "
              f"vmhwm {normal['vmhwm_bytes']/1e6:.1f} MB | staged "
              f"{tr['sum_wall_s']:.2f}s pic {tr['peak_rss_bytes']/1e6:.1f} MB | "
              f"acc normal {normal['accuracy']:.4f} identique={cmp['identical_bitwise']}",
              flush=True)
    write_json(path, out)
    return out


# --------------------------------------------------------------------------- #
# 4. Selection
# --------------------------------------------------------------------------- #
def cmd_selection(a):
    work = os.path.join(a.work_dir, "selection")
    if os.path.exists(work):
        shutil.rmtree(work)
    rd = os.path.join(work, "staged")
    plan = plans.plan_selection(rd, a.state_dir, task=a.task, n=48, seed=0, packet=a.packet)
    warm = prewarm_state(a.state_dir)
    print(f"[selection] {len(plan['stages'])} etapes, paquet {a.packet} "
          f"(prechauffe {warm['seconds']:.1f}s)", flush=True)
    s = run_plan(plan, quiet=True)
    if s["failed_stage"] is not None:
        raise RuntimeError(f"selection: echec {s['failed_stage']}")
    x = os.path.join(rd, "ckpt", "prepare", "x.npy")
    y = os.path.join(rd, "ckpt", "prepare", "y.npy")
    normal = _run_normal("selection", a.state_dir, x, y, os.path.join(work, "normal"),
                         extra=["--task", str(a.task)])
    tr = trace_summary(rd)
    # comparaison premiere selection
    base_staged = load_json(os.path.join(rd, "ckpt", "nb_final", "base.json"))
    base_normal = load_json(os.path.join(work, "normal", "base.json"))
    base_equal = base_staged == base_normal
    # comparaison score + cles
    score_s = np.load(os.path.join(rd, "ckpt", "sc_final", "score.npy"))
    score_n = np.load(os.path.join(work, "normal", "score.npy"))
    l_s = np.load(os.path.join(rd, "ckpt", "sc_final", "keys_layers.npy"))
    l_n = np.load(os.path.join(work, "normal", "keys_layers.npy"))
    k_s = np.load(os.path.join(rd, "ckpt", "sc_final", "keys_slots.npy"))
    k_n = np.load(os.path.join(work, "normal", "keys_slots.npy"))
    same_shape = score_s.shape == score_n.shape
    score_eq = bool(same_shape and np.array_equal(score_s, score_n))
    keys_eq = bool(np.array_equal(l_s, l_n) and np.array_equal(k_s, k_n))
    max_diff = float(np.max(np.abs(score_s.astype(np.float64) - score_n.astype(np.float64)))) \
        if same_shape and score_s.size else 0.0
    n_keys_s = int(score_s.size)
    res = {
        "brick": "selection", "task": a.task,
        "protocol": {"probe": "langue train n=48 seed=0", "packet_layers": a.packet,
                     "guard_bytes": plan["guard_bytes"],
                     "disk_guard_bytes": plan["disk_guard_bytes"],
                     "threads": THREADS, "cache_prewarmed": warm},
        "normal": normal,
        "staged": tr,
        "comparison": {
            "base_identical": bool(base_equal),
            "base_size_staged": int(sum(len(v) for v in base_staged.values())),
            "base_size_normal": int(sum(len(v) for v in base_normal.values())),
            "score_identical_bitwise": score_eq,
            "score_max_abs_diff": max_diff,
            "keys_identical": keys_eq,
            "n_keys_staged": n_keys_s,
            "n_keys_normal": int(score_n.size),
            "score_sha_staged": sha256_array(score_s),
            "score_sha_normal": sha256_array(score_n),
        },
        "verdict": {"invariance": bool(base_equal and score_eq and keys_eq)},
    }
    write_json(_mesures_path(a.mesures_dir, "selection.json"), res)
    print(json.dumps({k: res["comparison"][k] for k in
                      ("base_identical", "score_identical_bitwise", "keys_identical",
                       "n_keys_staged")}, indent=1))
    print(f"[selection] normal {normal['work_seconds']:.1f}s "
          f"vmhwm {normal['vmhwm_bytes']/1e6:.1f} MB | staged "
          f"{tr['sum_wall_s']:.1f}s pic {tr['peak_rss_bytes']/1e6:.1f} MB", flush=True)
    return res


# --------------------------------------------------------------------------- #
# 5. Echelle (largeur x2, x4, x8)
# --------------------------------------------------------------------------- #
def cmd_scale(a):
    path = _mesures_path(a.mesures_dir, "scaling.json")
    out = _load_or_empty(path, {"brick": "echelle", "guard_bytes": plans.GUARD_BYTES,
                                "disk_guard_bytes": plans.DISK_GUARD_BYTES,
                                "probe": "langue test n=64 seed=23", "widths": {}})
    if a.widths:
        widths = [int(w) for w in a.widths]
    elif a.all:
        widths = [8192, 16384, 32768]
    else:
        widths = [8192]
    for width in widths:
        key = str(width)
        wdir = os.path.join(a.scale_dir, f"W{width}")
        rd = os.path.join(a.work_dir, f"scale_W{width}")
        if os.path.exists(wdir):
            shutil.rmtree(wdir)
        if os.path.exists(rd):
            shutil.rmtree(rd)
        print(f"[scale] W={width}: creation des poids sur disque...", flush=True)
        created = make_scale_weights(wdir, width, disk_guard_bytes=plans.DISK_GUARD_BYTES)
        entry = {"width": width, "layers": 350, "neurons": 350 * width,
                 "weights": created}
        if not created.get("created"):
            entry["status"] = "disk_guard"
            out["widths"][key] = entry
            write_json(path, out)
            continue
        layer_bytes = (width * 350 + width * 44) * 4
        packet = max(1, min(350, int(450_000_000 // layer_bytes)))
        entry["packet_layers"] = packet
        entry["packet_weight_MB"] = round(packet * layer_bytes / 1e6, 1)
        plan = plans.plan_scale_staged(rd + "/staged", a.state_dir, wdir, width, packet)
        print(f"[scale] W={width}: etapes paquet {packet} ({len(plan['stages'])} etapes)",
              flush=True)
        t0 = time.perf_counter()
        s = run_plan(plan, quiet=True)
        entry["staged"] = trace_summary(rd + "/staged")
        entry["staged"]["wall_total_s"] = time.perf_counter() - t0
        entry["staged"]["failed_stage"] = s["failed_stage"]
        entry["status"] = "ok" if s["failed_stage"] is None else "failed"
        entry["final_logits_sha256"] = sha256_array(
            np.load(_final_logits(rd + "/staged", plan)))
        print(f"[scale] W={width}: staged {entry['status']} "
              f"wall {entry['staged']['sum_wall_s']:.1f}s "
              f"pic {entry['staged']['peak_rss_bytes']/1e6:.1f} MB", flush=True)
        if a.naive:
            nd = rd + "/naive"
            nplan = plans.plan_scale_naive(nd, a.state_dir, wdir, width)
            print(f"[scale] W={width}: tout d'un coup (naif)...", flush=True)
            t1 = time.perf_counter()
            ns = run_plan(nplan, quiet=True)
            ntr = trace_summary(nd)
            entry["naive"] = {
                "status": "ok" if ns["failed_stage"] is None else "stopped",
                "failed_stage": ns["failed_stage"],
                "peak_rss_bytes": ntr["peak_rss_bytes"],
                "max_vmhwm_bytes": ntr["max_vmhwm_bytes"],
                "sum_wall_s": ntr["sum_wall_s"],
                "wall_total_s": time.perf_counter() - t1,
                "rows": ntr["rows"],
            }
            print(f"[scale] W={width}: naif {entry['naive']['status']} "
                  f"pic {ntr['peak_rss_bytes']/1e9:.3f} Go", flush=True)
        shutil.rmtree(wdir, ignore_errors=True)
        entry["weights_deleted"] = not os.path.exists(wdir)
        entry["free_disk_after_bytes"] = free_disk_bytes(a.scale_dir)
        out["widths"][key] = entry
        write_json(path, out)
    return out


# --------------------------------------------------------------------------- #
# 6. Garde-fou disque
# --------------------------------------------------------------------------- #
def cmd_diskguard(a):
    work = os.path.join(a.work_dir, "diskguard")
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work, exist_ok=True)
    free = free_disk_bytes(work)
    plan = plans.plan_network(os.path.join(work, "refus"), a.state_dir, packet=175)
    plan["disk_guard_bytes"] = free + 1
    s = run_plan(plan, quiet=True)
    rows = _rows(os.path.join(work, "refus", "trace.jsonl"))
    res = {
        "brick": "garde_fou_disque",
        "default_disk_guard_bytes": plans.DISK_GUARD_BYTES,
        "test": {"free_disk_bytes": free, "disk_guard_bytes": plan["disk_guard_bytes"]},
        "result": {
            "failed_stage": s["failed_stage"],
            "stages_ok": sum(1 for r in rows if r.get("status") == "ok"),
            "first_row": rows[0] if rows else None,
        },
        "verdict": {"refused_before_launch": bool(rows and rows[0].get("status") == "disk_guard")},
    }
    write_json(_mesures_path(a.mesures_dir, "disk_guard.json"), res)
    print(json.dumps(res["verdict"], indent=1))
    return res


# --------------------------------------------------------------------------- #
# 7. Reprise apres arret brutal
# --------------------------------------------------------------------------- #
def cmd_resume(a):
    work = os.path.join(a.work_dir, "resume")
    if os.path.exists(work):
        shutil.rmtree(work)
    run_dir = os.path.join(work, "run")
    plan = plans.plan_network(run_dir, a.state_dir, packet=25)
    plan_path = os.path.join(run_dir, "plan.json")
    os.makedirs(run_dir, exist_ok=True)
    with open(plan_path, "w", encoding="utf-8") as fh:
        json.dump(plan, fh, indent=1)
    trace_path = os.path.join(run_dir, "trace.jsonl")
    cmd = [sys.executable, "-m", "pulse_essaim.engine", "--plan", plan_path, "--resume"]
    log1 = open(os.path.join(work, "run1.log"), "wb")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=_env_threads(), stdout=log1,
                            stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.perf_counter()
    killed_at = None
    try:
        while time.perf_counter() - t0 < 120:
            rows = _rows(trace_path)
            ok = [r for r in rows if r.get("status") == "ok"]
            if len(ok) >= 2:
                time.sleep(0.02)
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                killed_at = len(ok)
                break
            if proc.poll() is not None:
                break
            time.sleep(0.02)
        proc.wait(timeout=10)
    finally:
        log1.close()
    rows_kill = _rows(trace_path)
    done_ids = [r["stage_id"] for r in rows_kill if r.get("status") == "ok"]
    # relance avec --resume
    log2 = open(os.path.join(work, "run2.log"), "wb")
    proc2 = subprocess.run(cmd, cwd=ROOT, env=_env_threads(), stdout=log2,
                           stderr=subprocess.STDOUT, timeout=240)
    log2.close()
    rows = _rows(trace_path)
    resumed_ids = [r["stage_id"] for r in rows if r.get("resumed")]
    by_id = {}
    for r in rows:
        by_id[r["stage_id"]] = r
    failed = [r["stage_id"] for r in rows if r.get("status") != "ok"]
    final = _final_logits(run_dir, plan)
    x = os.path.join(run_dir, "ckpt", "prepare", "x.npy")
    y = os.path.join(run_dir, "ckpt", "prepare", "y.npy")
    normal = _run_normal("network", a.state_dir, x, y, os.path.join(work, "normal"))
    cmp = _compare_logits(final, os.path.join(work, "normal", "logits.npy"))
    res = {
        "brick": "reprise", "protocol": {"packet_layers": 25, "stages": len(plan["stages"])},
        "kill": {"killed": killed_at is not None, "ok_stages_before_kill": len(done_ids),
                 "completed_ids": done_ids},
        "resume": {"returncode": proc2.returncode,
                   "resumed_stage_ids": resumed_ids,
                   "failed_stages_after_resume": failed,
                   "trace_rows": len(rows)},
        "comparison": cmp,
        "verdict": {"resume_ok": bool(proc2.returncode == 0 and not failed),
                    "invariance_after_resume": bool(cmp.get("identical_bitwise")),
                    "stages_skipped": len(resumed_ids)},
    }
    write_json(_mesures_path(a.mesures_dir, "resume.json"), res)
    print(json.dumps(res["verdict"], indent=1))
    return res


# --------------------------------------------------------------------------- #
# 8. Resume agrege
# --------------------------------------------------------------------------- #
def cmd_summary(a):
    names = ["network.json", "packets.json", "specialistes.json", "selection.json",
             "scaling.json", "disk_guard.json", "resume.json"]
    out = {"files": {}}
    for n in names:
        p = os.path.join(a.mesures_dir, n)
        if not os.path.exists(p):
            continue
        d = load_json(p)
        if n == "network.json":
            out["files"][n] = {
                "normal_s": round(d["normal"]["work_seconds"], 3),
                "normal_vmhwm_bytes": d["normal"]["vmhwm_bytes"],
                "staged_wall_s": round(d["staged"]["sum_wall_s"], 2),
                "staged_peak_rss_bytes": d["staged"]["peak_rss_bytes"],
                "invariance": d["verdict"]["invariance"],
                "max_abs_diff": d["verdict"]["max_abs_diff"],
            }
        elif n == "packets.json":
            out["files"][n] = d["packets"]
        elif n == "specialistes.json":
            out["files"][n] = {g: {
                "normal_s": v["normal"]["work_seconds"],
                "normal_vmhwm_bytes": v["normal"]["vmhwm_bytes"],
                "staged_wall_s": round(v["staged"]["sum_wall_s"], 2),
                "staged_peak_rss_bytes": v["staged"]["peak_rss_bytes"],
                "invariance": v["invariance"],
                "accuracy": v["normal"]["accuracy"],
            } for g, v in d["groups"].items()}
        elif n == "selection.json":
            out["files"][n] = {
                "normal_s": d["normal"]["work_seconds"],
                "normal_vmhwm_bytes": d["normal"]["vmhwm_bytes"],
                "staged_wall_s": round(d["staged"]["sum_wall_s"], 2),
                "staged_peak_rss_bytes": d["staged"]["peak_rss_bytes"],
                "comparison": d["comparison"], "verdict": d["verdict"]}
        elif n == "scaling.json":
            out["files"][n] = {w: {
                "neurons": v["neurons"],
                "weights_bytes": v["weights"].get("requested_bytes"),
                "status": v.get("status"),
                "packet_layers": v.get("packet_layers"),
                "staged_peak_rss_bytes": v.get("staged", {}).get("peak_rss_bytes"),
                "staged_wall_s": round(v.get("staged", {}).get("sum_wall_s", 0), 1),
                "naive_peak_rss_bytes": v.get("naive", {}).get("peak_rss_bytes"),
                "naive_status": v.get("naive", {}).get("status"),
            } for w, v in d["widths"].items()}
        else:
            out["files"][n] = d.get("verdict", d)
    write_json(_mesures_path(a.mesures_dir, "summary.json"), out)
    print(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["network", "packets", "group", "selection", "scale",
                                    "diskguard", "resume", "summary"])
    ap.add_argument("--state-dir", default=os.environ.get("RESEAU_STATE_DIR", ""))
    ap.add_argument("--work-dir", default=os.path.join(ROOT, "..", "..", "..", "..",
                                                       "etapes_work"))
    ap.add_argument("--mesures-dir", default=os.path.join(ROOT, "mesures"))
    ap.add_argument("--scale-dir", default="")
    ap.add_argument("--packet", type=int, default=50)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--sizes", nargs="+", default=[10, 25, 50, 100, 175, 350])
    ap.add_argument("--rows-for", default="50")
    ap.add_argument("--rows-all", action="store_true")
    ap.add_argument("--widths", nargs="+", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--naive", action="store_true")
    a = ap.parse_args()
    a.work_dir = os.path.abspath(a.work_dir)
    a.mesures_dir = os.path.abspath(a.mesures_dir)
    if not a.scale_dir:
        a.scale_dir = os.path.abspath(os.path.join(a.work_dir, "scale_tmp"))
    if a.cmd in ("network", "packets", "group", "selection", "scale", "diskguard",
                 "resume") and not a.state_dir:
        ap.error("--state-dir requis")
    fn = {"network": cmd_network, "packets": cmd_packets, "group": cmd_group,
          "selection": cmd_selection, "scale": cmd_scale, "diskguard": cmd_diskguard,
          "resume": cmd_resume, "summary": cmd_summary}[a.cmd]
    try:
        fn(a)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
