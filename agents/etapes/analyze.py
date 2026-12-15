"""Lecture des traces JSONL et sortie d'un resume chiffre unique."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def rows(run):
    p = os.path.join(ROOT, "runs", run, "trace.jsonl")
    if not os.path.exists(p):
        return []
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def peak(rs):
    return max((r.get("child_peak_rss") or 0) for r in rs) if rs else 0


def ok_rows(rs):
    return [r for r in rs if r.get("status") == "ok" and not r.get("resumed")]


def summary_trace(run):
    rs = rows(run)
    if not rs:
        return None
    ok = ok_rows(rs)
    return {
        "run": run,
        "stages_total": len(rs),
        "stages_ok": len(ok),
        "failed_or_killed": [r["stage_id"] for r in rs if r.get("status") != "ok"],
        "peak_rss_bytes": peak(rs),
        "wall_total_s": sum(r.get("wall_s", 0) for r in ok),
        "compute_total_s": sum(r.get("compute_s") or 0 for r in ok),
        "last_status": rs[-1].get("status"),
    }


def main():
    out = {}
    # --- briques systeme ---
    out["b1_bpe"] = summary_trace("b1_bpe")
    rs = rows("b1_bpe")
    if rs:
        d = {r["stage_id"]: r for r in rs}
        out["b1_bpe"]["encode"] = {s: d[f"encode_{s}"]["metrics"] for s in ("train", "val", "test")}
        out["b1_bpe"]["vocab"] = d["vocab_check"]["metrics"]
        out["b1_bpe"]["merge_peak"] = peak([r for r in rs if r["stage_id"].startswith("merge_")])
        out["b1_bpe"]["encode_peak"] = peak([r for r in rs if r["stage_id"].startswith("encode_")])
    # --- b1 lm ---
    rs = rows("b1_lm")
    if rs:
        d = {}
        for r in rs:
            if r.get("status") != "ok":
                continue
            if r["stage_id"].startswith("val_") or r["stage_id"] in ("val_final", "test_final"):
                d[r["stage_id"]] = {"step": r["metrics"].get("step"), "bpc": r["metrics"].get("bpc")}
        trains = [r for r in rs if r["stage_id"].startswith("train_") and r["status"] == "ok"]
        out["b1_lm"] = {
            "trace": summary_trace("b1_lm"),
            "eval": d,
            "train_stages": len(trains),
            "steps": sum(r["metrics"]["step_end"] - r["metrics"]["step_start"] for r in trains),
            "train_peak": peak(trains),
            "train_compute_s": sum(r["metrics"]["compute_s"] for r in trains),
            "s_per_step_mean": (sum(r["metrics"]["s_per_step"] for r in trains) / len(trains)) if trains else None,
            "state_bytes": trains[-1]["metrics"]["state_bytes"] if trains else None,
            "init": next((r["metrics"] for r in rs if r["stage_id"] == "init_model"), None),
        }
    # --- b2 ---
    rs = rows("b2_norm")
    if rs:
        d = {r["stage_id"]: r for r in rs if r.get("status") == "ok"}
        out["b2_norm"] = {
            "peak": peak(rs),
            "norm_add": {k: v for k, v in d.get("norm_add", {}).get("metrics", {}).items()},
            "val": d.get("norm_val", {}).get("metrics", {}),
            "test": d.get("norm_test", {}).get("metrics", {}),
            "trace": summary_trace("b2_norm"),
        }
    # --- b3 ---
    out["b3"] = {}
    for q in (1_000_000, 4_000_000):
        rs = rows(f"b3_q{q}")
        if not rs:
            continue
        blocks = [r for r in rs if r["stage_id"].startswith("sel_") and r["stage_id"] != "sel_final" and r["metrics"]]
        fin = next((r["metrics"] for r in rs if r["stage_id"] == "sel_final"), {})
        out["b3"][str(q)] = {
            "trace": summary_trace(f"b3_q{q}"),
            "n_stages": len(blocks),
            "us_per_signal_mean": sum(b["metrics"]["us_per_signal"] for b in blocks) / max(1, len(blocks)),
            "us_per_signal_min": min(b["metrics"]["us_per_signal"] for b in blocks) if blocks else None,
            "block_peak": peak(blocks),
            "table_bytes": blocks[0]["metrics"]["table_bytes"] if blocks else None,
            "final_counts": fin,
            "mean_d50": blocks[0]["metrics"]["mean_d50"] if blocks else None,
            "mean_d13": blocks[0]["metrics"]["mean_d13"] if blocks else None,
            "disk_written_table_bytes": sum(r["outputs"][0]["bytes"] for r in blocks if r.get("outputs")),
        }
    # --- b4 ---
    out["b4"] = {}
    for n in (1_433_600, 5_734_400):
        rs = rows(f"b4_n{n}")
        if not rs:
            continue
        chunks = [r for r in rs if r["stage_id"].startswith("keys_") and r["stage_id"][5:].isdigit()]
        merge = next((r["metrics"] for r in rs if r["stage_id"] == "keys_merge"), {})
        sess = next((r["metrics"] for r in rs if r["stage_id"] == "keys_session"), {})
        out["b4"][str(n)] = {
            "trace": summary_trace(f"b4_n{n}"),
            "chunks": len(chunks),
            "chunk_peak": peak(chunks),
            "chunk_mean_wall": sum(c["wall_s"] for c in chunks) / max(1, len(chunks)),
            "merge": merge, "session": sess,
            "sample": chunks[0]["metrics"]["sample"] if chunks else None,
            "sample_neuron": chunks[0]["metrics"]["sample_neuron"] if chunks else None,
        }
    # --- b5 ---
    out["b5"] = {}
    for mode in ("staged", "naive"):
        for s in (1, 2, 4):
            run = f"b5_{mode}_x{s}"
            rs = rows(run)
            if not rs:
                continue
            ok = ok_rows(rs)
            out["b5"][f"{mode}_x{s}"] = {
                "trace": summary_trace(run),
                "stages": len(rs),
                "peak": peak(rs),
                "peak_ok_stages": peak(ok) if ok else 0,
                "compute_total_s": sum(r.get("compute_s") or 0 for r in ok),
                "per_stage_peak_mean": (sum(r["child_peak_rss"] for r in ok) / len(ok)) if ok else 0,
                "alloc_per_stage": ok[0]["alloc_bytes"] if ok else 0,
                "status": rs[-1].get("status"),
                "compute_last": ok[-1]["metrics"].get("compute_s") if ok and ok[-1].get("metrics") else None,
            }
    # --- b6 ---
    out["b6"] = {}
    for run in ("b6_1m", "b6_capacity", "b6_dense"):
        rs = rows(run)
        if not rs:
            continue
        builds = [r for r in rs if r["stage_id"].startswith("build_")]
        infers = [r for r in rs if r["stage_id"].startswith("infer_")]
        out["b6"][run] = {
            "trace": summary_trace(run),
            "build_stages": len(builds),
            "build_bytes": sum(r["metrics"].get("block_bytes", 0) for r in builds if r.get("metrics")),
            "build_peak": peak(builds),
            "build_compute_s": sum(r["metrics"].get("compute_s", 0) for r in builds if r.get("metrics")),
            "build_wall": sum(r["wall_s"] for r in builds),
            "infer_stages": len(infers),
            "infer_peak": peak(infers),
            "infer_compute_s": sum(r["metrics"].get("compute_s", 0) for r in infers if r.get("metrics")),
            "infer_wall": sum(r["wall_s"] for r in infers),
            "infer_macs": sum(r["metrics"].get("macs", 0) for r in infers if r.get("metrics")),
            "status": rs[-1].get("status"),
            "killed_peak": rs[-1].get("child_peak_rss"),
            "note": rs[-1].get("note"),
        }
    # --- b7 ---
    rs = rows("b7_gen")
    if rs:
        gens = [r for r in ok_rows(rs) if r["stage_id"].startswith("gen_s") and "_b" in r["stage_id"]]
        finals = [r for r in ok_rows(rs) if r["stage_id"].startswith("gen_s") and r["stage_id"].endswith("_final")]
        bpc = next((r["metrics"] for r in rs if r["stage_id"] == "bpc_3_seeds"), {})
        out["b7"] = {
            "trace": summary_trace("b7_gen"),
            "gen_stages": len(gens),
            "gen_peak": peak(gens),
            "s_per_token_mean": sum(r["metrics"]["s_per_token"] for r in gens) / max(1, len(gens)),
            "kv_bytes_max": max((r["metrics"]["kv_cache_bytes"] for r in gens), default=0),
            "texts": {r["metrics"]["seed"]: r["metrics"]["text"] for r in finals},
            "bpc_seeds": bpc,
        }
    # --- b8 ---
    out["b8"] = {}
    for run in ("b8_naive_b128", "b8_naive_b512", "b8_naive_b1024", "b8_naive_b2048",
                "b8_accum_b128", "b8_accum_b512", "b8_accum_b2048"):
        rs = rows(run)
        if not rs:
            continue
        ok = ok_rows(rs)
        last = rs[-1]
        entry = {
            "trace": summary_trace(run),
            "peak": peak(rs),
            "status": last.get("status"),
            "killed_peak": last.get("child_peak_rss"),
            "stages": len(rs),
        }
        if run.startswith("b8_naive"):
            entry["metrics"] = last.get("metrics", {})
            entry["note"] = last.get("note", "")
        else:
            acc = [r for r in rs if r["stage_id"].startswith("accum_") and r.get("status") == "ok"]
            entry["accum_stages"] = len(acc)
            entry["peak_accum"] = peak(acc)
            entry["loss_means"] = [round(r["metrics"]["loss_mean"], 4) for r in acc]
            entry["grad_bytes_max"] = max((r["metrics"].get("grad_checkpoint_bytes") or 0) for r in acc) if acc else 0
            entry["compute_total_s"] = sum(r["metrics"]["compute_s"] for r in acc)
            entry["grad_norm"] = acc[-1]["metrics"].get("grad_norm") if acc else None
            entry["wall_total_s"] = sum(r["wall_s"] for r in rs)
        out["b8"][run] = entry
    res = os.path.join(ROOT, "runs", "b8_resume", "resume_report.json")
    if os.path.exists(res):
        out["b8_resume"] = json.load(open(res))
    # --- resume b1_lm trace? ---
    with open(os.path.join(ROOT, "runs", "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
