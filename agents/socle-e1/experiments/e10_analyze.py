"""E10 analysis: scale curve and level-B projection.

The B counts are in ``results/e10_b_scores.csv`` after reading the 30 samples of
each stage by hand.  If the B curve is flat, the script refuses to project.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

ROOT = Path("data/corpus2")
RESULTS = Path("results")
TARGETS = (15, 30, 60, 120)


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def curve() -> list[dict]:
    rows = read_csv(RESULTS / "e10_runs.csv")
    rows = [r for r in rows if r["seed"] in ("0", "1")
            and int(float(r["target_minutes"])) in TARGETS]
    rows.sort(key=lambda r: (int(r["seed"]), int(float(r["target_minutes"]))))
    out = [{
        "seed": int(r["seed"]), "minutes": int(float(r["target_minutes"])),
        "total_elapsed_s": float(r["total_elapsed_s"]),
        "step": int(r["step"]), "tokens_seen": int(r["tokens_seen"]),
        "chars_seen": int(r["chars_seen"]), "val_bpc": float(r["val_bpc_full"]),
        "test_bpc": float(r["test_bpc"]), "test_ppl_char": float(r["test_ppl_char"]),
        "test_trigram_rate": float(r["test_trigram_rate"]),
    } for r in rows]
    with (RESULTS / "e10_curve.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    test_rows = [{
        "seed": r["seed"], "minutes": r["minutes"],
        "test_bpc": r["test_bpc"], "test_ppl_char": r["test_ppl_char"],
        "test_trigram_rate": r["test_trigram_rate"],
    } for r in out]
    with (RESULTS / "e10_test_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(test_rows[0])); w.writeheader(); w.writerows(test_rows)
    return out


def save_projection(payload: dict) -> dict:
    (RESULTS / "e10_projection.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = ["status", "reason", "hours_point", "hours_p05", "hours_p95",
              "slope_seed_0", "last_seed_0", "slope_seed_1", "last_seed_1"]
    with (RESULTS / "e10_projection.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="", extrasaction="ignore")
        w.writeheader(); w.writerow(payload)
    return payload


def projection() -> dict:
    bpath = RESULTS / "e10_b_scores.csv"
    if not bpath.exists():
        payload = {"status": "aucune projection credible",
                   "reason": "B scores missing; read the 30 samples first"}
        return save_projection(payload)
    incomplete = {seed: sum(1 for r in read_csv(bpath) if r["seed"] == str(seed))
                  for seed in (0, 1)}
    if any(n < 2 for n in incomplete.values()):
        payload = {"status": "aucune projection credible",
                   "reason": f"incomplete curve: {incomplete}; at least two B points per seed are needed",
                   "points_per_seed": incomplete}
        return save_projection(payload)
    rows = read_csv(bpath)
    rows = [r for r in rows if r["seed"] in ("0", "1") and int(r["minutes"]) in TARGETS]
    rows.sort(key=lambda r: (int(r["seed"]), int(r["minutes"])))
    by_seed: dict[int, list[tuple[float, float]]] = {0: [], 1: []}
    for r in rows:
        by_seed[int(r["seed"])].append((float(r["minutes"]), float(r["b_correct"])))
    report = {"points": rows}
    slopes = []
    for seed, pts in by_seed.items():
        if len(pts) < 2:
            continue
        n = len(pts)
        mx = sum(x for x, _ in pts) / n
        my = sum(y for _, y in pts) / n
        den = sum((x - mx) ** 2 for x, _ in pts)
        slope = sum((x - mx) * (y - my) for x, y in pts) / den if den else 0.0
        slopes.append(slope)
        report[f"slope_seed_{seed}"] = slope
        report[f"last_seed_{seed}"] = pts[-1][1]
    flat = all(s <= 0.02 for s in slopes) and all(pts[-1][1] < 20 for pts in by_seed.values())
    if flat:
        last = {seed: pts[-1][1] for seed, pts in by_seed.items()}
        payload = {
            "status": "aucune projection credible",
            "reason": f"B is flat or does not rise (last by seed: {last}); "
                      "the recipe or the model size must change, not the duration",
            **report,
        }
    else:
        # A simple least-squares projection with a bootstrap interval, only when
        # the B score actually rises.  This branch is not expected for E10.
        pts = [p for ps in by_seed.values() for p in ps]
        n = len(pts)
        mx = sum(x for x, _ in pts) / n
        my = sum(y for _, y in pts) / n
        den = sum((x - mx) ** 2 for x, _ in pts)
        slope = sum((x - mx) * (y - my) for x, y in pts) / den
        intercept = my - slope * mx
        target = (20.0 - intercept) / slope if slope > 0 else float("inf")
        boots = []
        rng = random.Random(0)
        for _ in range(2000):
            sample = [pts[rng.randrange(n)] for _ in range(n)]
            sx = sum(x for x, _ in sample) / n
            sy = sum(y for _, y in sample) / n
            sd = sum((x - sx) ** 2 for x, _ in sample)
            sl = sum((x - sx) * (y - sy) for x, y in sample) / sd if sd else 0.0
            if sl > 0:
                boots.append((20.0 - (sy - sl * sx)) / sl)
        boots.sort()
        lo = boots[int(0.05 * len(boots))] if boots else float("inf")
        hi = boots[int(0.95 * len(boots)) - 1] if boots else float("inf")
        payload = {
            "status": "projection available" if target < 360 else "aucune projection credible",
            "hours_point": target / 60.0, "hours_p05": lo / 60.0, "hours_p95": hi / 60.0,
            "reason": "linear fit to the measured B points; wide interval is reported, not hidden",
            **report,
        }
    return save_projection(payload)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["curve", "projection", "all"], default="all")
    args = parser.parse_args()
    if args.stage in ("curve", "all"):
        rows = curve()
        print(json.dumps(rows, indent=2))
    if args.stage in ("projection", "all"):
        print(json.dumps(projection(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
