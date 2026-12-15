"""E20 — reproducible arm summary and +5-point decision from the autopsy CSVs."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

RESULTS = Path("results")
CONTROL = ("p13_s0", "p13_s1")
ARMS = {
    "data_long": ("a_long_s0", "a_long_s1"),
    "capacity_d64": ("b_d64_s0",),
}
SUMMARY_PATHS = {
    "p13_s0": RESULTS / "e17_runs/e17_next2800_d48_s0/summary.json",
    "p13_s1": RESULTS / "e17_runs/e17_next2800_d48_s1/summary.json",
    "a_long_s0": RESULTS / "e20_runs/e20_long_d48_s0/summary.json",
    "a_long_s1": RESULTS / "e20_runs/e20_long_d48_s1/summary.json",
    "b_d64_s0": RESULTS / "e20_runs/e20_current_d64_s0/summary.json",
}


def compute_decisions(positions: list[dict], control=CONTROL, arms=ARMS) -> tuple[dict, list[dict]]:
    by_run: dict[str, dict[int, float]] = {}
    for row in positions:
        by_run.setdefault(row["run"], {})[int(row["position"])] = float(row["top1"])
    control_pos1 = statistics.mean(by_run[r][1] for r in control)
    rows = []
    for name, runs in arms.items():
        value = statistics.mean(by_run[r][1] for r in runs)
        delta = value - control_pos1
        rows.append({
            "contrast": f"{name}_vs_control", "control_pos1": round(control_pos1, 6),
            "arm_pos1": round(value, 6), "delta_abs": round(delta, 6),
            "delta_points": round(100 * delta, 3), "threshold_points": 5.0,
            "passes": int(delta > 0.05),
            "outcome": "above_threshold" if delta > 0.05 else "no_threshold",
        })
    return {"control_pos1": control_pos1}, rows


def write_outputs() -> None:
    positions = list(csv.DictReader((RESULTS / "e20_positions.csv").open(encoding="utf-8")))
    joint = {r["run"]: r for r in csv.DictReader((RESULTS / "e20_joint.csv").open(encoding="utf-8"))}
    by_run = {r: {int(x["position"]): float(x["top1"]) for x in positions if x["run"] == r}
              for r in SUMMARY_PATHS}
    rows = []
    for name, path in SUMMARY_PATHS.items():
        summary = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "run": name,
            "arm": "control" if name.startswith("p13") else "data_long" if name.startswith("a_") else "capacity_d64",
            "seed": summary["seed"], "d_model": summary.get("d_model", 48),
            "params": summary["params"], "steps": summary["step"],
            "elapsed_s": summary["elapsed_s"], "chars_seen": summary.get("chars_seen", ""),
            "val_bpc": summary["val_bpc"], "test_bpc": summary.get("test_bpc", ""),
            "pos1_top1": round(by_run[name][1], 6),
            "teacher_exact": int(joint[name]["teacher_exact"]),
            "free_exact_30": int(joint[name]["free_exact_30"]),
            "expected_30": round(float(joint[name]["expected_independent_30"]), 8),
        })
    with (RESULTS / "e20_arms.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _, decisions = compute_decisions(positions)
    with (RESULTS / "e20_decision.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(decisions[0]))
        w.writeheader()
        w.writerows(decisions)


if __name__ == "__main__":
    write_outputs()
