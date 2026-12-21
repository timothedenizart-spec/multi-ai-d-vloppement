"""Mesure solide du raffinage autonome (agent C, section 9) sur le vrai socle v6.

Deux variantes autonomes, aucun `expected` lu pendant le raffinage :
- `amorce_question_extractive` : `refine_question_seed` (section 8) ;
- `amorce_question_ponderee_modele` : `refine_question_seed_weighted` (piste 4,
  mots de contenu de la question notes par la NLL du modele, top_k gardes).
Controle apparie = meme cas sans raffinage (`sim_before`). `expected` ne sert
qu'a mesurer la similarite apres coup.

Un run = une graine de mesure (poids v6 x tirage des cas), 100 cas faux apparies
au moins. 1 thread, garde memoire 5,80 Go, budget de temps 10 min par run.
Ecrit mesures/mesures_raffinage_solide.json.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

torch.set_num_threads(1)
try:
    import psutil  # noqa: E402
except Exception:  # pragma: no cover
    psutil = None

from boucle import generate_greedy  # noqa: E402
from common import WORK, load_boucle_model, load_json, load_tokenizer, save_json  # noqa: E402
from predifinies import build_bank  # noqa: E402
from raffinage import (refine_question_seed,  # noqa: E402
                       refine_question_seed_weighted)
from verification import normalize_answer, similarity  # noqa: E402

MEMORY_GUARD_GO = 5.80
MAX_SECONDS_PER_RUN = 600.0


def rss_go() -> float | None:
    if psutil is None:
        return None
    return round(psutil.Process().memory_info().rss / (1024 ** 3), 4)


class PeakRSS:
    """Echantillonne le RSS du processus (pic) pendant un run."""

    def __init__(self, period: float = 0.5):
        self.period = period
        self.peak = rss_go() or 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.period):
            r = rss_go()
            if r is not None and r > self.peak:
                self.peak = r

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2.0)


def load_bank() -> dict:
    p = WORK / "predefinies_bank.json"
    return load_json(p) if p.exists() else build_bank()


def paired_stats(before: list[float], after: list[float]) -> dict:
    n = len(before)
    deltas = [a - b for a, b in zip(after, before)]
    mean = sum(deltas) / max(n, 1)
    var = sum((d - mean) ** 2 for d in deltas) / max(n - 1, 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    se = sd / math.sqrt(n) if n > 0 else 0.0
    t = (mean / se) if se > 0 else 0.0
    p = math.erfc(abs(t) / math.sqrt(2.0)) if se > 0 else 1.0
    wins = sum(1 for d in deltas if d > 1e-9)
    losses = sum(1 for d in deltas if d < -1e-9)
    return {
        "n": n,
        "sim_before_mean": sum(before) / max(n, 1),
        "sim_after_mean": sum(after) / max(n, 1),
        "delta_mean": mean, "delta_sd": sd, "delta_se": se, "t": t, "p_normal": p,
        "wins": wins, "losses": losses, "ties": n - wins - losses,
        "win_rate": wins / max(n, 1),
    }


def run_one(seed_label: str, weight_seed: int, sample_seed: int, bank: dict, tok,
            n_cases: int, top_k: int) -> dict:
    t0 = time.time()
    model = load_boucle_model(weight_seed)
    model.eval()
    pool = bank["test"] + bank["train"]
    idx = list(range(len(pool)))
    random.Random(sample_seed).shuffle(idx)
    cases = []
    for i in idx:
        if len(cases) >= n_cases:
            break
        r = pool[i]
        bad = generate_greedy(model, tok, r["question"], max_new_tokens=16)
        sim0 = similarity(bad, r["answer"])
        if sim0 >= 0.5:
            continue
        cases.append({"question": r["question"], "expected": r["answer"],
                      "bad": bad, "sim_before": sim0,
                      "split": "test" if r in bank["test"] else "train"})
    print(f"[run {seed_label}] poids s{weight_seed}, tirage {sample_seed} : "
          f"{len(cases)} cas faux apparies "
          f"(test={sum(1 for c in cases if c['split'] == 'test')}, "
          f"train={sum(1 for c in cases if c['split'] == 'train')})", flush=True)

    variants = {
        "controle_sans_raffinage": lambda q, b: b,
        "amorce_question_extractive": lambda q, b: refine_question_seed(model, tok, q, b),
        "amorce_question_ponderee_modele": lambda q, b: refine_question_seed_weighted(
            model, tok, q, b, top_k=top_k),
    }
    results = {}
    for name, fn in variants.items():
        tv = time.time()
        before, after, rows = [], [], []
        for c in cases:
            out = fn(c["question"], c["bad"])
            sa = similarity(out, c["expected"])
            before.append(c["sim_before"])
            after.append(sa)
            rows.append({
                "split": c["split"], "question": c["question"],
                "sim_before": c["sim_before"], "sim_after": sa,
                "delta": sa - c["sim_before"],
                "exact_after": normalize_answer(out) == normalize_answer(c["expected"]),
                "output_trim": out[:160],
            })
        st = paired_stats(before, after)
        st["exact_after_count"] = sum(1 for r in rows if r["exact_after"])
        st["seconds"] = round(time.time() - tv, 2)
        st["rows"] = rows
        results[name] = st
        print(f"  [{seed_label} | {name}] n={st['n']} sim "
              f"{st['sim_before_mean']:.3f}->{st['sim_after_mean']:.3f} "
              f"delta={st['delta_mean']:+.4f} SE={st['delta_se']:.4f} "
              f"t={st['t']:.2f} p={st['p_normal']:.4f} "
              f"W/L/T={st['wins']}/{st['losses']}/{st['ties']} "
              f"exact={st['exact_after_count']} [{st['seconds']}s]", flush=True)

    return {
        "label": seed_label, "weight_seed": weight_seed, "sample_seed": sample_seed,
        "cases": len(cases),
        "sample_reduced": len(cases) < n_cases,
        "n_test": sum(1 for c in cases if c["split"] == "test"),
        "n_train": sum(1 for c in cases if c["split"] == "train"),
        "variants": results,
        "seconds": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="0:0,1:0,2:0,0:1,1:1",
                    help="liste poids:graine_tirage separee par des virgules")
    ap.add_argument("--cases", type=int, default=100)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "mesures" / "mesures_raffinage_solide.json"))
    args = ap.parse_args()
    t_all = time.time()
    tok = load_tokenizer()
    bank = load_bank()
    runs_spec = []
    for part in args.runs.split(","):
        w, s = part.split(":")
        runs_spec.append((int(w), int(s)))

    runs = []
    with PeakRSS() as peak:
        for i, (w, s) in enumerate(runs_spec):
            label = f"g{i}_s{w}_t{s}"
            t_run = time.time()
            rec = run_one(label, w, s, bank, tok, args.cases, args.top_k)
            rec["run_seconds"] = round(time.time() - t_run, 2)
            if rec["run_seconds"] > MAX_SECONDS_PER_RUN:
                rec["time_budget_exceeded"] = True
            runs.append(rec)
            print(f"[run {label}] total {rec['run_seconds']}s, RSS pic "
                  f"{peak.peak:.3f} Go", flush=True)

    pooled = {}
    names = list(runs[0]["variants"].keys()) if runs else []
    for name in names:
        deltas, before_all, after_all = [], [], []
        per_run = []
        for rec in runs:
            rows = rec["variants"][name]["rows"]
            deltas.extend(r["delta"] for r in rows)
            before_all.extend(r["sim_before"] for r in rows)
            after_all.extend(r["sim_after"] for r in rows)
            st = rec["variants"][name]
            per_run.append({
                "label": rec["label"], "weight_seed": rec["weight_seed"],
                "sample_seed": rec["sample_seed"], "n": st["n"],
                "delta_mean": st["delta_mean"], "delta_se": st["delta_se"],
                "t": st["t"], "p_normal": st["p_normal"],
                "wins": st["wins"], "losses": st["losses"], "ties": st["ties"],
                "exact_after_count": st["exact_after_count"],
            })
        pooled[name] = {
            "paired_stats_all_cases": paired_stats(before_all, after_all),
            "per_run": per_run,
            "runs_positive": sum(1 for r in per_run if r["delta_mean"] > 0),
            "runs_positive_significant_0_05": sum(
                1 for r in per_run if r["delta_mean"] > 0 and r["p_normal"] < 0.05),
            "runs_negative_significant_0_05": sum(
                1 for r in per_run if r["delta_mean"] < 0 and r["p_normal"] < 0.05),
        }

    result = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "threads": torch.get_num_threads(),
        "uses_expected_in_refinement": False,
        "expected_use": "mesure de similarite uniquement, apres raffinage",
        "protocol": {
            "cases_per_run": args.cases, "top_k": args.top_k,
            "control": "meme cas sans raffinage (sim_before)",
            "stats": "t bilateral approche normale sur les deltas apparies",
            "runs": args.runs,
            "note": "3 poids v6 seulement (s0, s1, s2) : 5 graines de mesure = "
                    "5 runs (poids v6 x tirage des cas), pas de nouvel entrainement",
        },
        "bank": {"n_lessons": bank["n_lessons"], "n_train": bank["n_train"],
                 "n_test": bank["n_test"], "sha256": bank["sha256"]},
        "runs": runs,
        "pooled": pooled,
        "total_seconds": round(time.time() - t_all, 2),
        "rss_go_peak": round(peak.peak, 4),
        "memory_guard_go": MEMORY_GUARD_GO,
        "memory_guard_ok": bool(peak.peak < MEMORY_GUARD_GO),
    }
    save_json(Path(args.out), result)
    print(f"[mesures_raffinage_solide] ecrit {args.out} en {result['total_seconds']}s "
          f"(RSS pic {result['rss_go_peak']} Go)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
