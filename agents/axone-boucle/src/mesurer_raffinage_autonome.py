"""Mesure du raffinage autonome (agent C, section 8) sur le vrai socle v6.

Aucun mecanisme de raffinage mesure ici n'utilise `expected` : il ne sert qu'a
calculer la similarite apres coup. 40 cas faux apparies (16 test + 24 train),
controle = meme cas sans raffinage (sim_before), p-value appariee.

1 thread, memoire faible. Ecrit mesures/mesures_raffinage_autonome.json.
"""
from __future__ import annotations

import argparse
import math
import sys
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
from raffinage import (refine_constrained_greedy, refine_iterative_likelihood,  # noqa: E402
                       refine_question_seed, refine_select_likelihood)
from verification import normalize_answer, similarity  # noqa: E402


def rss_go() -> float | None:
    if psutil is None:
        return None
    return round(psutil.Process().memory_info().rss / (1024 ** 3), 4)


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cases", type=int, default=40)
    ap.add_argument("--n-candidates", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "mesures" / "mesures_raffinage_autonome.json"))
    args = ap.parse_args()
    t_all = time.time()
    tok = load_tokenizer()
    bank = load_bank()
    pool = bank["test"] + bank["train"]
    model = load_boucle_model(args.seed)
    model.eval()
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(init)

    cases = []
    for r in pool:
        if len(cases) >= args.cases:
            break
        bad = generate_greedy(model, tok, r["question"], max_new_tokens=16)
        sim0 = similarity(bad, r["answer"])
        if sim0 >= 0.5:
            continue
        cases.append({"question": r["question"], "expected": r["answer"],
                      "bad": bad, "sim_before": sim0,
                      "split": "test" if r in bank["test"] else "train"})
    print(f"cas faux apparies : {len(cases)} "
          f"(test={sum(1 for c in cases if c['split'] == 'test')}, "
          f"train={sum(1 for c in cases if c['split'] == 'train')})", flush=True)

    variants = {
        "piste1_decodage_contraint_greedy": lambda q, b: refine_constrained_greedy(
            model, tok, q, b, max_new_tokens=16),
        "piste1_amorce_question_extractive": lambda q, b: refine_question_seed(
            model, tok, q, b),
        "piste2_selection_vraisemblance_N4": lambda q, b: refine_select_likelihood(
            model, tok, q, b, n_candidates=args.n_candidates, max_new_tokens=16,
            include_bad=False),
        "piste2_selection_vraisemblance_N4_avec_original": lambda q, b: refine_select_likelihood(
            model, tok, q, b, n_candidates=args.n_candidates, max_new_tokens=16,
            include_bad=True),
        "piste3_iteratif_3_cycles_vraisemblance": lambda q, b: refine_iterative_likelihood(
            model, tok, q, b, cycles=3, max_new_tokens=16),
    }
    results = {}
    for name, fn in variants.items():
        t0 = time.time()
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
        st["seconds"] = round(time.time() - t0, 2)
        st["rows"] = rows
        results[name] = st
        print(f"  [{name}] n={st['n']} sim {st['sim_before_mean']:.3f}->"
              f"{st['sim_after_mean']:.3f} delta={st['delta_mean']:+.3f} "
              f"SE={st['delta_se']:.3f} t={st['t']:.2f} p={st['p_normal']:.4f} "
              f"W/L/T={st['wins']}/{st['losses']}/{st['ties']} "
              f"exact={st['exact_after_count']} [{st['seconds']}s]", flush=True)

    result = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "threads": torch.get_num_threads(),
        "seed": args.seed,
        "uses_expected_in_refinement": False,
        "expected_use": "mesure de similarite uniquement, apres raffinage",
        "n_candidates": args.n_candidates,
        "bank": {"n_lessons": bank["n_lessons"], "n_train": bank["n_train"],
                 "n_test": bank["n_test"], "sha256": bank["sha256"]},
        "cases": len(cases),
        "n_test": sum(1 for c in cases if c["split"] == "test"),
        "n_train": sum(1 for c in cases if c["split"] == "train"),
        "variants": results,
        "total_seconds": round(time.time() - t_all, 2),
        "rss_go_peak": rss_go(),
    }
    save_json(Path(args.out), result)
    print(f"[mesures_raffinage_autonome] ecrit {args.out} en {result['total_seconds']}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
