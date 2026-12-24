"""Script unique pour refaire toutes les mesures de cette étude.

Phases :
  controls  : base384 (ls005) graines 0..5 + fidélité base384 sans lissage graine 0
  concepts  : SURSAUT et VITAL, graines 0..2, + NAB (ls005) graines 0..2
  screen    : variantes NAB moins chères / plus fortes, graines 0..1
  final     : graines 2..5 des variantes retenues pour le contrôle final 6 graines
  chrono    : 200 pas chronométrés par bras après échauffement (machine au calme)
  aggregate : agrégats appariés et tables par graine

Usage :
  python src/run_all.py --phase controls --workers 2
  python src/run_all.py --phase all --workers 2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent
MES = AGENT_DIR / "mesures"
LOGS = AGENT_DIR / "work" / "logs"
sys.path.insert(0, str(HERE))
from aggregate import paired_stats  # noqa: E402

BASE_ARMS = ["base384"]
CONCEPT_ARMS = ["sursaut", "vital", "nab"]
SCREEN_ARMS = ["nab_mask", "nab_256_64", "nab_tied", "nab_block", "nab_hybrid",
               "nab_late", "nab_512_256"]
# Rempli après le screen (section 2) : variantes passées en confirmation 6 graines.
FINAL_ARMS: list[str] = ["vital", "nab_tied", "nab_512_256"]
CHRONO_ARMS = ["base384", "nab", "nab_mask", "nab_tied", "vital", "nab_512_256"]


def json_path(arm: str, seed: int, prefix: str = "") -> Path:
    return MES / f"proto_{prefix}{arm}_s{seed}.json"


def run_job(arm: str, seed: int, ls: float = 0.05, prefix: str = "",
            steps: int = 400, workers_slot: int = 0) -> dict:
    out = json_path(arm, seed, prefix)
    if out.exists():
        return {"arm": arm, "seed": seed, "status": "skip-exists"}
    LOGS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
    cmd = [sys.executable, str(HERE / "train_calc.py"), "--arm", arm,
           "--seed", str(seed), "--steps", str(steps), "--label-smoothing", str(ls),
           "--out-dir", str(MES)]
    if prefix:
        cmd += ["--tag-prefix", prefix]
    logf = LOGS / f"{prefix}{arm}_s{seed}.log"
    t0 = time.monotonic()
    with logf.open("w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return {"arm": arm, "seed": seed, "prefix": prefix, "rc": rc,
            "wall_s": round(time.monotonic() - t0, 1), "log": str(logf)}


def run_phase(jobs: list[tuple[str, int, float, str]], workers: int) -> None:
    print(f"[run_all] {len(jobs)} jobs, workers={workers}", flush=True)
    if workers <= 1:
        for arm, seed, ls, prefix in jobs:
            r = run_job(arm, seed, ls, prefix)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_job, arm, seed, ls, prefix) for arm, seed, ls, prefix in jobs]
            for fut in as_completed(futs):
                print(json.dumps(fut.result(), ensure_ascii=False), flush=True)


def aggregate_all() -> None:
    import aggregate as ag
    seeds6 = [0, 1, 2, 3, 4, 5]
    seeds3 = [0, 1, 2]
    seeds2 = [0, 1]
    proto = ("protocole apparié : socle base_s{seed}.pt (2800 pas) gelé, 400 pas, lots 2801..3200, "
             "batch 8, séquence 128, lr pont 3e-3, AdamW wd 0.01, clip 1.0, 1 thread, "
             "lissage d'entraînement 0,05 ; éval CE non lissée sur wiki_ext (232 phrases, 10 800 jetons) "
             "et wiki_large (116 phrases, 4 611 jetons).")
    def write(name: str, pattern: str, ctrl_pattern: str, seeds: list[int], comparison: str):
        if not all((MES / pattern.format(seed=s)).exists() for s in seeds):
            print(f"[aggregate] incomplet, sauté: {name}", flush=True)
            return
        if not all((MES / ctrl_pattern.format(seed=s)).exists() for s in seeds):
            print(f"[aggregate] contrôle incomplet, sauté: {name}", flush=True)
            return
        summ = paired_stats(MES, pattern, MES, ctrl_pattern, seeds, ["wiki_ext", "wiki_large"],
                            comparison, proto)
        (MES / name).write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
        agg = summ["aggregate"]
        print(f"[aggregate] {comparison} n={len(seeds)}: "
              + " | ".join(f"{m} d={agg[m]['delta_mean']:+.6f} SE={agg[m]['se']:.6f} "
                           f"{agg[m]['wins']}/{agg[m]['n']} p={agg[m]['p']:.4f}"
                           for m in ("wiki_ext", "wiki_large")), flush=True)
    for arm in CONCEPT_ARMS:
        write(f"synthese_{arm}_vs_base384.json", f"proto_{arm}_s{{seed}}.json",
              "proto_base384_s{seed}.json", seeds3, f"{arm} - base384 (ls005)")
    write("synthese_nab_vs_base384_s6.json", "proto_nab_s{seed}.json",
          "proto_base384_s{seed}.json", seeds6, "nab - base384 (ls005, 6 graines)")
    for arm in SCREEN_ARMS:
        write(f"synthese_{arm}_vs_base384_s2.json", f"proto_{arm}_s{{seed}}.json",
              "proto_base384_s{seed}.json", seeds2, f"{arm} - base384 (ls005, screen 2 graines)")
    for arm in FINAL_ARMS:
        write(f"synthese_{arm}_vs_base384_s6.json", f"proto_{arm}_s{{seed}}.json",
              "proto_base384_s{seed}.json", seeds6, f"{arm} - base384 (ls005, 6 graines)")
        write(f"synthese_{arm}_vs_nab_s6.json", f"proto_{arm}_s{{seed}}.json",
              "proto_nab_s{seed}.json", seeds6, f"{arm} - nab (ls005, 6 graines)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all",
                    choices=("all", "controls", "concepts", "screen", "final", "nab6",
                             "chrono", "aggregate"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", default=None, help="restreindre les graines pour final")
    args = ap.parse_args()
    plans = {
        "controls": [("base384", s, 0.05, "") for s in range(6)] + [("base384", 0, 0.0, "nols_")],
        "concepts": [(a, s, 0.05, "") for a in CONCEPT_ARMS for s in range(3)],
        "screen": [(a, s, 0.05, "") for a in SCREEN_ARMS for s in (0, 1)],
        "final": [(a, s, 0.05, "") for a in FINAL_ARMS for s in (2, 3, 4, 5)],
        "nab6": [("nab", s, 0.05, "") for s in (3, 4, 5)],
    }
    if args.phase == "all":
        for ph in ("controls", "concepts", "screen", "final", "nab6"):
            run_phase(plans[ph], args.workers)
    elif args.phase in plans:
        plan = plans[args.phase]
        if args.seeds:
            keep = {int(x) for x in args.seeds.split(",")}
            plan = [j for j in plan if j[1] in keep]
        run_phase(plan, args.workers)
    if args.phase in ("chrono", "all"):
        env = dict(os.environ)
        env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
        LOGS.mkdir(parents=True, exist_ok=True)
        for arm in CHRONO_ARMS:
            logf = LOGS / f"chrono_{arm}.log"
            with logf.open("w", encoding="utf-8") as f:
                rc = subprocess.call([sys.executable, str(HERE / "chrono_calc.py"),
                                      "--arm", arm], stdout=f, stderr=subprocess.STDOUT, env=env)
            print(json.dumps({"chrono": arm, "rc": rc}, ensure_ascii=False), flush=True)
    if args.phase in ("all", "aggregate"):
        aggregate_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
