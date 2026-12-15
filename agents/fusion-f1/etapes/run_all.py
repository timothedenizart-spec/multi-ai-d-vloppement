"""Lance la reference monolithique et le moteur, compare a 0 ou 1e-12, ecrit les mesures."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, log_path):
    t0 = time.time()
    with open(log_path, "wb") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
    dt = time.time() - t0
    if p.returncode != 0:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            tail = f.read()[-3000:]
        raise RuntimeError(f"commande echouee rc={p.returncode}: {' '.join(cmd)}\n{tail}")
    return dt


def _flatten(obj, prefix=""):
    import torch
    out = {}
    if isinstance(obj, dict):
        for k in sorted(obj, key=str):
            out.update(_flatten(obj[k], f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(_flatten(v, f"{prefix}.{i}"))
    elif isinstance(obj, torch.Tensor):
        out[prefix] = obj
    else:
        out[prefix] = obj
    return out


def tensor_diff(sd_a, sd_b):
    import torch
    fa, fb = _flatten(sd_a), _flatten(sd_b)
    keys = sorted(set(fa) | set(fb))
    max_diff = 0.0
    equal = set(fa) == set(fb)
    mismatch = []
    for k in keys:
        if k not in fa or k not in fb:
            equal = False
            mismatch.append(k)
            continue
        a, b = fa[k], fb[k]
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            if a.shape != b.shape or not torch.equal(a, b):
                equal = False
                if a.shape == b.shape:
                    max_diff = max(max_diff, float((a.float() - b.float()).abs().max()))
                else:
                    max_diff = float("inf")
        elif a != b:
            equal = False
    return {"equal_bit_exact": bool(equal), "max_abs_diff": max_diff,
            "keys": len(keys), "mismatch": mismatch}


def read_trace(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="socle,fusion")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--gen-blocks", type=int, default=2)
    ap.add_argument("--gen-new", type=int, default=16)
    ap.add_argument("--prompt-start", type=int, default=1000)
    ap.add_argument("--prompt-len", type=int, default=16)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-root", default="/tmp/fusion_etapes")
    a = ap.parse_args()
    a.out_dir = os.path.abspath(a.out_dir)
    a.data_dir = os.path.abspath(a.data_dir)
    a.tmp_root = os.path.abspath(a.tmp_root)

    os.makedirs(a.out_dir, exist_ok=True)
    state_dir = os.path.join(a.tmp_root, "states")
    runs_dir = os.path.join(a.tmp_root, "runs")
    logs_dir = os.path.join(a.tmp_root, "logs")
    for p in (state_dir, runs_dir, logs_dir):
        os.makedirs(p, exist_ok=True)

    import torch

    synthese = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": a.steps,
                "blocks": a.blocks, "seed": a.seed, "lr": a.lr, "batch": a.batch,
                "seq_len": a.seq_len, "gen_blocks": a.gen_blocks,
                "gen_new": a.gen_new, "arms": {}}
    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
        normal_json = os.path.join(a.out_dir, f"normal_{arm}.json")
        engine_json = os.path.join(a.out_dir, f"engine_{arm}.json")
        run_dir = os.path.join(runs_dir, arm)
        if os.path.exists(run_dir):
            shutil.rmtree(run_dir)
        common = ["--arm", arm, "--data-dir", a.data_dir, "--steps", str(a.steps),
                  "--blocks", str(a.blocks), "--seed", str(a.seed), "--lr", str(a.lr),
                  "--batch", str(a.batch), "--seq-len", str(a.seq_len),
                  "--gen-blocks", str(a.gen_blocks), "--gen-new", str(a.gen_new),
                  "--prompt-start", str(a.prompt_start), "--prompt-len", str(a.prompt_len)]
        normal_cmd = [sys.executable, os.path.join(HERE, "run_normal.py"), *common,
                      "--state-dir", state_dir, "--result-json", normal_json]
        engine_cmd = [sys.executable, os.path.join(HERE, "run_engine.py"), *common,
                      "--run-dir", run_dir, "--result-json", engine_json]
        wall_normal = run(normal_cmd, os.path.join(logs_dir, f"normal_{arm}.log"))
        wall_engine = run(engine_cmd, os.path.join(logs_dir, f"engine_{arm}.log"))
        with open(normal_json, "r", encoding="utf-8") as f:
            normal = json.load(f)
        with open(engine_json, "r", encoding="utf-8") as f:
            engine = json.load(f)
        trace = read_trace(engine["trace_path"])
        stage_rows = [r for r in trace if not r.get("resumed")]
        # copie de la trace brute et du resume moteur
        shutil.copyfile(engine["trace_path"], os.path.join(a.out_dir, f"trace_{arm}.jsonl"))
        shutil.copyfile(os.path.join(run_dir, "summary.json"),
                        os.path.join(a.out_dir, f"summary_{arm}.json"))

        # comparaison etat du modele
        st_n = torch.load(normal["state_path"], map_location="cpu", weights_only=False)
        st_e = torch.load(engine["final_state_path"], map_location="cpu", weights_only=False)
        diff_model = tensor_diff(st_n["model"], st_e["model"])
        diff_opt = tensor_diff(st_n["opt"], st_e["opt"])

        # evaluation dans la trace moteur
        ev = {}
        for r in stage_rows:
            if r["stage_id"] in ("eval_val", "eval_test"):
                ev[r["stage_id"]] = r.get("metrics", {})
        eval_cmp = {}
        for split in ("val", "test"):
            mn = normal["eval_" + split]
            me = ev.get("eval_" + split, {})
            eval_cmp[split] = {
                "normal_bpc": mn["bpc"], "engine_bpc": me.get("bpc"),
                "abs_diff_bpc": abs(mn["bpc"] - me.get("bpc", float("nan"))),
                "normal_top1": mn["top1"], "engine_top1": me.get("top1"),
                "abs_diff_top1": abs(mn["top1"] - me.get("top1", float("nan"))),
            }
        # generation
        with open(engine["final_ids_path"], "r", encoding="utf-8") as f:
            eng_ids = json.load(f)["ids"]
        prompt = eng_ids[:a.prompt_len]
        gen_normal = normal["gen_ids"]
        gen_engine = eng_ids[a.prompt_len:]
        gen_cmp = {
            "equal_tokens": bool(gen_normal == gen_engine),
            "n_tokens": len(gen_normal),
            "normal_ids": gen_normal,
            "engine_ids": gen_engine,
        }

        peaks = [r.get("child_peak_rss") or 0 for r in stage_rows]
        times = [r.get("wall_s") or 0 for r in stage_rows]
        computations = [r.get("compute_s") or 0 for r in stage_rows]
        stage_summary = {
            "arm": arm,
            "stages": [{
                "stage_id": r["stage_id"], "status": r["status"],
                "wall_s": r.get("wall_s"), "compute_s": r.get("compute_s"),
                "child_peak_rss": r.get("child_peak_rss"),
                "vmhwm": r.get("vmhwm"), "alloc_bytes": r.get("alloc_bytes"),
                "disk_free_before": r.get("disk_free_before"),
                "outputs_bytes": sum(o.get("bytes", 0) for o in r.get("outputs", [])),
                "metrics": r.get("metrics", {}),
            } for r in stage_rows],
            "max_stage_peak_rss": max(peaks) if peaks else 0,
            "sum_stage_wall_s": sum(times),
            "sum_compute_s": sum(computations),
            "engine_wall_s": wall_engine,
            "normal_wall_s": wall_normal,
            "guard_bytes": engine["summary"].get("guard_bytes"),
        }
        inv = {
            "arm": arm,
            "steps": a.steps, "blocks": a.blocks, "params": normal["params"],
            "weights_equal_bit_exact": diff_model["equal_bit_exact"],
            "weights_max_abs_diff": diff_model["max_abs_diff"],
            "optimizer_equal_bit_exact": diff_opt["equal_bit_exact"],
            "optimizer_max_abs_diff": diff_opt["max_abs_diff"],
            "eval": eval_cmp,
            "generation": gen_cmp,
            "normal": {
                "wall_s": wall_normal, "wall_s_internal": normal["wall_s"],
                "peak_rss_bytes": normal["peak_rss_bytes"],
                "eval_val": normal["eval_val"], "eval_test": normal["eval_test"],
                "gen_compute_s": normal["gen_compute_s"],
            },
            "engine": {
                "wall_s": wall_engine, "wall_total_s_internal": engine["summary"]["wall_total_s"],
                "max_stage_peak_rss": stage_summary["max_stage_peak_rss"],
                "sum_stage_wall_s": stage_summary["sum_stage_wall_s"],
                "sum_compute_s": stage_summary["sum_compute_s"],
                "stages_total": engine["summary"]["stages_total"],
                "stages_ok": engine["summary"]["stages_ok"],
                "failed_stage": engine["summary"]["failed_stage"],
                "guard_bytes": engine["summary"]["guard_bytes"],
            },
        }
        with open(os.path.join(a.out_dir, f"stages_{arm}.json"), "w", encoding="utf-8") as f:
            json.dump(stage_summary, f, ensure_ascii=False, indent=1)
        with open(os.path.join(a.out_dir, f"invariance_{arm}.json"), "w", encoding="utf-8") as f:
            json.dump(inv, f, ensure_ascii=False, indent=1)
        synthese["arms"][arm] = {
            "params": normal["params"],
            "invariance_bit_exact": diff_model["equal_bit_exact"],
            "weights_max_abs_diff": diff_model["max_abs_diff"],
            "eval_bpc_test_normal": eval_cmp["test"]["normal_bpc"],
            "eval_bpc_test_engine": eval_cmp["test"]["engine_bpc"],
            "eval_bpc_test_abs_diff": eval_cmp["test"]["abs_diff_bpc"],
            "gen_equal_tokens": gen_cmp["equal_tokens"],
            "normal_wall_s": wall_normal,
            "engine_wall_s": wall_engine,
            "normal_peak_rss_bytes": normal["peak_rss_bytes"],
            "engine_max_stage_peak_rss_bytes": stage_summary["max_stage_peak_rss"],
        }
        print(json.dumps(synthese["arms"][arm], ensure_ascii=False))
    with open(os.path.join(a.out_dir, "synthese.json"), "w", encoding="utf-8") as f:
        json.dump(synthese, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
