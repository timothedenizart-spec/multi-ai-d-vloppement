"""Banc unique : lance les évaluations isolées, agrège les résultats sur 3 graines."""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path

from .train_base import load_config


def mean_std(values):
    vals = [float(v) for v in values]
    m = sum(vals) / len(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": m, "std": s, "values": vals}


def fmt_ms(d):
    return f"{d['mean']:.4f} ± {d['std']:.4f}"


def main():
    cfg = load_config("config.json")
    seeds = cfg["seeds"]
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    print("[bench] évaluations isolées (base puis pulse) par graine", flush=True)
    for seed in seeds:
        for variant in ["base", "pulse"]:
            cmd = [sys.executable, "-u", "-m", "src.eval_one", "--seed", str(seed), "--variant", variant]
            print(f"[bench] $ {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)

    results = {"config": cfg, "per_seed": {}, "keys": {}}
    for name in ["key_check_active", "key_check_capacity"]:
        p = out_dir / f"{name}.json"
        if p.exists():
            results["keys"][name] = json.loads(p.read_text())

    for variant in ["base", "pulse"]:
        results["per_seed"][variant] = {}
        for seed in seeds:
            p = out_dir / f"eval_{variant}_seed{seed}.json"
            results["per_seed"][variant][str(seed)] = json.loads(p.read_text())

    summary = {"base": {}, "pulse": {}}
    metrics = {
        "val_bpc": lambda d: d["val"]["bpc"],
        "test_bpc": lambda d: d["test"]["bpc"],
        "val_top1": lambda d: d["val"]["top1"],
        "test_top1": lambda d: d["test"]["top1"],
        "peak_rss_gb": lambda d: d["memory"]["peak_rss_gb"],
        "peak_rss_gib": lambda d: d["memory"]["peak_rss_gib"],
        "pass_seconds_test": lambda d: d["test"]["pass_seconds_median"],
    }
    for variant in ["base", "pulse"]:
        rows = results["per_seed"][variant]
        for key, fn in metrics.items():
            summary[variant][key] = mean_std([fn(rows[str(s)]) for s in seeds])
        if variant == "pulse":
            summary[variant]["selection_test"] = mean_std(
                [rows[str(s)]["selection"]["test"]["counter_acc"] for s in seeds]
            )
            summary[variant]["selection_val"] = mean_std(
                [rows[str(s)]["selection"]["val"]["counter_acc"] for s in seeds]
            )
            summary[variant]["proximity25_test"] = mean_std(
                [rows[str(s)]["selection"]["test"]["proximity25_acc"] for s in seeds]
            )
            summary[variant]["proximity25_val"] = mean_std(
                [rows[str(s)]["selection"]["val"]["proximity25_acc"] for s in seeds]
            )
            summary[variant]["oracle50_test"] = mean_std(
                [rows[str(s)]["selection"]["test"]["oracle50_acc"] for s in seeds]
            )
            summary[variant]["router_us_per_signal"] = mean_std(
                [rows[str(s)]["router_latency"]["us_per_signal"] for s in seeds]
            )
            summary[variant]["router_total_mb"] = mean_std(
                [rows[str(s)]["memory"]["router_total_bytes"] / 1024**2 for s in seeds]
            )
            summary[variant]["dense_bank_gb"] = mean_std(
                [rows[str(s)]["memory"]["dense_bank_bytes"] / 1e9 for s in seeds]
            )
            summary[variant]["records_mb"] = mean_std(
                [rows[str(s)]["memory"]["records_bytes"] / 1024**2 for s in seeds]
            )
    deltas = [
        results["per_seed"]["pulse"][str(s)]["test"]["bpc"]
        - results["per_seed"]["base"][str(s)]["test"]["bpc"]
        for s in seeds
    ]
    deltas_val = [
        results["per_seed"]["pulse"][str(s)]["val"]["bpc"]
        - results["per_seed"]["base"][str(s)]["val"]["bpc"]
        for s in seeds
    ]
    results["summary"] = summary
    results["delta_pulse_minus_base"] = {
        "test_bpc": mean_std(deltas),
        "val_bpc": mean_std(deltas_val),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    # Tableau Markdown autonome.
    lines = []
    lines.append("## Résultats mesurés (3 graines)\n")
    lines.append(
        "| Graine | Variante | Paramètres | val bpc | test bpc | top-1 test | exactitude sélection test | pic RSS (Go) | temps/passage test (s) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for seed in seeds:
        for variant in ["base", "pulse"]:
            r = results["per_seed"][variant][str(seed)]
            sel = "—" if r["selection"] is None else f"{r['selection']['test']['counter_acc']:.4f}"
            lines.append(
                f"| {seed} | {variant} | {r['params']} | {r['val']['bpc']:.4f} | {r['test']['bpc']:.4f} | "
                f"{r['test']['top1']:.4f} | {sel} | {r['memory']['peak_rss_gb']:.2f} | "
                f"{r['test']['pass_seconds_median']:.4f} |"
            )
    for variant in ["base", "pulse"]:
        s = summary[variant]
        sel = f"{fmt_ms(s['selection_test'])}" if variant == "pulse" else "—"
        lines.append(
            f"| moy±std | {variant} | — | {fmt_ms(s['val_bpc'])} | {fmt_ms(s['test_bpc'])} | "
            f"{fmt_ms(s['test_top1'])} | {sel} | {fmt_ms(s['peak_rss_gb'])} | {fmt_ms(s['pass_seconds_test'])} |"
        )
    lines.append("\n### Écart pulse − base (bpc test)\n")
    lines.append(
        f"- test bpc: {fmt_ms(results['delta_pulse_minus_base']['test_bpc'])} "
        f"(valeurs par graine: {[round(x,4) for x in results['delta_pulse_minus_base']['test_bpc']['values']]})"
    )
    lines.append(
        f"- val bpc: {fmt_ms(results['delta_pulse_minus_base']['val_bpc'])} "
        f"(valeurs par graine: {[round(x,4) for x in results['delta_pulse_minus_base']['val_bpc']['values']]})"
    )
    lines.append("\n### Routeur : compteurs (n, s) vs proximité 25 %\n")
    lines.append("| Split | Compteurs | Proximité 25 % | Oracle 50 | Temps routeur |")
    lines.append("|---|---:|---:|---:|---:|")
    for split in ["val", "test"]:
        lines.append(
            f"| {split} | {fmt_ms(summary['pulse'][f'selection_{split}'])} | "
            f"{fmt_ms(summary['pulse'][f'proximity25_{split}'])} | "
            f"{'—' if split=='val' else fmt_ms(summary['pulse']['oracle50_test'])} | "
            f"{fmt_ms(summary['pulse']['router_us_per_signal']) + ' µs/signal' if split=='test' else '—'} |"
        )
    lines.append("\n### Mémoire et clés\n")
    lines.append(f"- Banque dense : {fmt_ms(summary['pulse']['dense_bank_gb'])} Go (déclarée 2,936 Go)")
    lines.append(f"- Enregistrements compacts : {fmt_ms(summary['pulse']['records_mb'])} Mio (3 977 792 × 99 octets)")
    lines.append(f"- Routeur (compteurs + buffers) : {fmt_ms(summary['pulse']['router_total_mb'])} Mio")
    lines.append(f"- Pic RSS pulse : {fmt_ms(summary['pulse']['peak_rss_gb'])} Go ({fmt_ms(summary['pulse']['peak_rss_gib'])} GiB)")
    lines.append(f"- Pic RSS base : {fmt_ms(summary['base']['peak_rss_gb'])} Go")
    for name, k in results["keys"].items():
        lines.append(f"- Clés ({name}) : {k['neurons']} neurones, {k['collisions']} collision(s), {k['unique_keys']} clés uniques")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"[bench] résultats écrits dans outputs/results.json et outputs/results.md", flush=True)


if __name__ == "__main__":
    main()
