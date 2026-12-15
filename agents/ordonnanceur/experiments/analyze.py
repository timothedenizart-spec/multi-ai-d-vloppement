"""Analyse des journaux d'un run ordonnancé."""
import json
import os
import sqlite3
import statistics

GIB = 2**30


def _lines(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def analyze_run(workdir):
    final = json.load(open(os.path.join(workdir, "final_result.json")))
    totals = final["totals"]
    result = final["result"]
    config = final["config"]
    metrics = _lines(os.path.join(workdir, "metrics.jsonl"))
    batches = _lines(os.path.join(workdir, "batches.jsonl"))
    layers = _lines(os.path.join(workdir, "layers.jsonl"))
    adaptations = _lines(os.path.join(workdir, "adaptations.jsonl"))

    peak_tree_metrics = max([m["tree_rss"] for m in metrics], default=0)
    peak_tree_batches = max([b["tree_rss"] for b in batches], default=0)
    min_mem_avail = min([m["mem_available"] for m in metrics], default=0)
    avg_cpu = statistics.mean([m["cpu_busy_pct"] for m in metrics]) if metrics else 0
    max_cpu = max([m["cpu_busy_pct"] for m in metrics], default=0)
    conc = [m["concurrency"] for m in metrics]
    batch = [m["batch_tasks"] for m in metrics]
    waiting = [m["waiting"] for m in metrics]
    waiting_bytes = [m["waiting_bytes"] for m in metrics]
    paused_lines = [m for m in metrics if m.get("paused")]

    layer_peaks = [l["layer_peak_tree_rss"] for l in layers]
    batch_peaks = [b["tree_rss"] for b in batches]

    # tâches rejouées (attempts > 1)
    replayed = 0
    done_tasks = 0
    db = os.path.join(workdir, "queue.db")
    db_info = {}
    if os.path.exists(db):
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            cur = conn.execute(
                "SELECT state, COUNT(*), COALESCE(SUM(attempts),0), "
                "SUM(CASE WHEN attempts>1 THEN 1 ELSE 0 END) FROM tasks GROUP BY state"
            )
            for st, n, att, rep in cur.fetchall():
                db_info[st] = {"count": n, "attempts_sum": att, "attempts_gt1": rep}
                if st == "done":
                    done_tasks = n
                    replayed = rep or 0
            conn.close()
        except Exception as e:
            db_info = {"error": repr(e)}

    adapt_summary = {}
    for ev in adaptations:
        key = f"{ev.get('event','adapt')}:{ev.get('field','')}:{ev.get('reason','')}"
        adapt_summary[key] = adapt_summary.get(key, 0) + 1

    elapsed = totals["elapsed_active_s"]
    return {
        "workdir": workdir,
        "result": result,
        "config": config,
        "totals": totals,
        "derived": {
            "elapsed_active_s": elapsed,
            "total_active_s_across_resumes": totals["total_active_s_across_resumes"],
            "peak_tree_rss_sampled_bytes": totals["peak_tree_rss_bytes_sampled"],
            "peak_tree_rss_sampled_gib": round(totals["peak_tree_rss_bytes_sampled"] / GIB, 4),
            "peak_tree_rss_upper_bound_bytes": totals["peak_tree_rss_upper_bound_bytes"],
            "peak_tree_rss_upper_bound_gib": round(totals["peak_tree_rss_upper_bound_bytes"] / GIB, 4),
            "peak_tree_metrics_max_bytes": peak_tree_metrics,
            "peak_tree_batches_max_bytes": peak_tree_batches,
            "peak_main_hwm_gib": round(totals["peak_main_hwm_bytes"] / GIB, 4),
            "peak_worker_hwm_gib": round(totals["peak_worker_hwm_bytes"] / GIB, 4),
            "ceiling_gib": config["ceiling_gib"],
            "budget_gib": round(config["budget_bytes"] / GIB, 4),
            "ratio_peak_to_ceiling": round(
                totals["peak_tree_rss_bytes_sampled"] / config["ceiling_bytes"], 5
            ),
            "ratio_peak_to_budget": round(
                totals["peak_tree_rss_bytes_sampled"] / config["budget_bytes"], 5
            ),
            "max_waiting_tasks_on_disk": max(totals["max_waiting_tasks_on_disk"], max(waiting, default=0)),
            "max_waiting_bytes_on_disk": max(totals["max_waiting_bytes_on_disk"], max(waiting_bytes, default=0)),
            "max_waiting_mib_on_disk": round(
                max(totals["max_waiting_bytes_on_disk"], max(waiting_bytes, default=0)) / 2**20, 2
            ),
            "spill_written_bytes": totals["spill_written_bytes"],
            "spill_read_bytes": totals["spill_read_bytes"],
            "spill_written_gib": round(totals["spill_written_bytes"] / GIB, 3),
            "spill_mb_per_s": round(
                totals["spill_written_bytes"] / 1e6 / elapsed, 1
            ) if elapsed > 0 else 0,
            "paused_seconds": totals["paused_seconds"],
            "throttled_seconds": totals["throttled_seconds"],
            "paused_events": totals["paused_events"],
            "paused_metric_lines": len(paused_lines),
            "adaptations": totals["adaptations"],
            "adaptation_breakdown": adapt_summary,
            "avg_concurrency": totals["avg_concurrency_timeweighted"],
            "avg_batch_tasks": totals["avg_batch_tasks_timeweighted"],
            "avg_busy_workers": totals["avg_busy_workers_timeweighted"],
            "max_concurrency_seen": max(conc, default=0),
            "min_concurrency_seen": min(conc, default=0),
            "max_batch_seen": max(batch, default=0),
            "min_mem_available_gib": round(min_mem_avail / GIB, 3),
            "avg_cpu_pct": round(avg_cpu, 1),
            "max_cpu_pct": round(max_cpu, 1),
            "throughput_neurons_per_s": totals["throughput_neurons_per_s"],
            "throughput_tasks_per_s": round(totals["tasks"] / elapsed, 1) if elapsed > 0 else 0,
            "per_layer_peak_rss_max_gib": round(max(layer_peaks) / GIB, 4) if layer_peaks else None,
            "per_layer_peak_rss_median_gib": round(statistics.median(layer_peaks) / GIB, 4)
            if layer_peaks
            else None,
            "batch_peak_rss_max_gib": round(max(batch_peaks) / GIB, 4) if batch_peaks else None,
            "done_tasks_in_db": done_tasks,
            "replayed_tasks_attempts_gt1": replayed,
            "db_states": db_info,
            "resume": final.get("resume"),
        },
        "series": {
            "metrics_count": len(metrics),
            "batches_count": len(batches),
            "layers_count": len(layers),
            "adaptations_count": len(adaptations),
        },
    }


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    args = ap.parse_args()
    a = analyze_run(args.workdir)
    print(json.dumps(a, indent=2))


if __name__ == "__main__":
    main()
