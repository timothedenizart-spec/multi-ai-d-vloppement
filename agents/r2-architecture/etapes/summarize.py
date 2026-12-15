"""Agrege les traces JSONL des runs en un mesures.json lisible."""
import argparse
import json
import os


def summarize_run(run_dir):
    trace_p = os.path.join(run_dir, "trace.jsonl")
    if not os.path.exists(trace_p):
        return None
    rows = []
    with open(trace_p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    stages = []
    for r in rows:
        if r.get("resumed"):
            continue
        stages.append({
            "stage_id": r.get("stage_id"), "status": r.get("status"),
            "wall_s": r.get("wall_s"), "compute_s": r.get("compute_s"),
            "child_peak_rss": r.get("child_peak_rss"),
            "vmhwm": r.get("vmhwm"),
            "alloc_bytes": r.get("alloc_bytes"),
            "outputs_bytes": sum(o.get("bytes", 0) for o in r.get("outputs", [])),
            "freed_bytes": r.get("freed_bytes", 0),
            "note": r.get("note", ""),
        })
    summary_p = os.path.join(run_dir, "summary.json")
    summary = json.load(open(summary_p)) if os.path.exists(summary_p) else {}
    peaks = [s["child_peak_rss"] for s in stages if s["child_peak_rss"]]
    walls = [s["wall_s"] for s in stages if s["wall_s"] is not None]
    comps = [s["compute_s"] for s in stages if s["compute_s"] is not None]
    return {
        "run": os.path.basename(run_dir),
        "status": summary.get("failed_stage"),
        "stages_ok": sum(1 for s in stages if s["status"] == "ok"),
        "stages_total": len(stages),
        "wall_total_s": summary.get("wall_total_s"),
        "stage_wall_sum_s": sum(walls),
        "stage_wall_mean_s": sum(walls) / max(1, len(walls)),
        "compute_sum_s": sum(comps),
        "compute_mean_s": sum(comps) / max(1, len(comps)),
        "max_child_peak_rss_bytes": max(peaks) if peaks else None,
        "mean_child_peak_rss_bytes": sum(peaks) / len(peaks) if peaks else None,
        "max_alloc_bytes": max((s["alloc_bytes"] or 0) for s in stages),
        "max_outputs_bytes": max((s["outputs_bytes"] or 0) for s in stages),
        "stages": stages,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    a = ap.parse_args()
    out = {}
    for name in sorted(os.listdir(a.runs_dir)):
        d = os.path.join(a.runs_dir, name)
        if os.path.isdir(d):
            s = summarize_run(d)
            if s:
                out[name] = s
    with open(os.path.join(a.runs_dir, "mesures.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("runs:", ", ".join(out))


if __name__ == "__main__":
    main()
