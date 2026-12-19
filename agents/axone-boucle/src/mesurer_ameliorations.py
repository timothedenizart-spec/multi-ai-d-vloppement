"""Mesures des ameliorations de l'agent C sur le vrai socle v6.

1. Correction humaine contrastive : bonne reponse monte ET mauvaise reponse baisse
   (3 graines, 16 lecons test, poids remis a l'etat v6 avant chaque essai).
2. Raffinage : variantes autonomes + variante supervisee par gradient, mesurees
   sur 40 cas faux apparies (controle = meme cas sans raffinage).

1 thread, memoire faible. Ecrit mesures/mesures_ameliorations.json.

Commande : cd agents/axone-boucle && python src/mesurer_ameliorations.py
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

from boucle import bank_loss, generate_greedy, run_boucle  # noqa: E402
from common import WORK, load_boucle_model, load_json, load_tokenizer, save_json  # noqa: E402
from feedback import VersionStore, answer_nll, apply_feedback, state_hash  # noqa: E402
from predifinies import build_bank  # noqa: E402
from raffinage import (refine_candidates_confidence, refine_current,  # noqa: E402
                       refine_prompt_feedback)
from raffinage_supervise import refine_gradient_supervise  # noqa: E402
from verification import Verifier, normalize_answer, similarity  # noqa: E402


def rss_go() -> float | None:
    if psutil is None:
        return None
    return round(psutil.Process().memory_info().rss / (1024 ** 3), 4)


def load_bank() -> dict:
    p = WORK / "predefinies_bank.json"
    return load_json(p) if p.exists() else build_bank()


def fresh_weights(model) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def paired_stats(before: list[float], after: list[float]) -> dict:
    n = len(before)
    deltas = [a - b for a, b in zip(after, before)]
    mean = sum(deltas) / max(n, 1)
    var = sum((d - mean) ** 2 for d in deltas) / max(n - 1, 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    se = sd / math.sqrt(n) if n > 0 else 0.0
    t = (mean / se) if se > 0 else 0.0
    # p bilateral approche normale (n ~ 40) : erfc(|t|/sqrt(2))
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


def measure_correction_contrastive(seeds: list[int], bank: dict, tok,
                                   lr=1e-3, steps=1) -> list[dict]:
    out = []
    for seed in seeds:
        model = load_boucle_model(seed)
        init = fresh_weights(model)
        rows = []
        t0 = time.time()
        for r in bank["test"]:
            model.load_state_dict(init)
            bad = generate_greedy(model, tok, r["question"], max_new_tokens=16)
            if normalize_answer(bad) == normalize_answer(r["answer"]):
                bad = "reponse fausse sans rapport avec la question"
            res = apply_feedback(model, tok, r["question"], "correction", r["answer"],
                                 lr=lr, steps=steps, wrong_answer=bad)
            rows.append({
                "question": r["question"],
                "prob_good_before": res["prob_before"], "prob_good_after": res["prob_after"],
                "prob_bad_before": res["wrong_prob_before"], "prob_bad_after": res["wrong_prob_after"],
                "good_up": bool(res["prob_after"] > res["prob_before"]),
                "bad_down": bool(res["wrong_decreased"]),
            })
        # rollback et portes sur le meme modele que le dernier essai
        h_after = state_hash(model)
        gates = model.gates_info()
        n = len(rows)
        rec = {
            "seed": seed, "lr": lr, "steps": steps, "n": n,
            "prob_good_before_mean": sum(x["prob_good_before"] for x in rows) / n,
            "prob_good_after_mean": sum(x["prob_good_after"] for x in rows) / n,
            "prob_bad_before_mean": sum(x["prob_bad_before"] for x in rows) / n,
            "prob_bad_after_mean": sum(x["prob_bad_after"] for x in rows) / n,
            "good_up_count": sum(1 for x in rows if x["good_up"]),
            "bad_down_count": sum(1 for x in rows if x["bad_down"]),
            "gates_after": gates,
            "rows": rows,
            "seconds": round(time.time() - t0, 2),
        }
        out.append(rec)
        print(f"  [correction contrastive s{seed}] good "
              f"{rec['prob_good_before_mean']:.5f}->{rec['prob_good_after_mean']:.5f} "
              f"good_up={rec['good_up_count']}/{n} | bad "
              f"{rec['prob_bad_before_mean']:.5f}->{rec['prob_bad_after_mean']:.5f} "
              f"bad_down={rec['bad_down_count']}/{n} | gates="
              f"{gates['latent_gate_norm']}/{gates['feedback_gate_norm']}", flush=True)
        del h_after
    return out


def measure_rollback_after_correction(bank: dict, tok, lr=1e-3, steps=1) -> dict:
    model = load_boucle_model(0)
    r = bank["test"][0]
    bad = generate_greedy(model, tok, r["question"], max_new_tokens=16)
    store = VersionStore(WORK / "versions" / "mesures_ameliorations")
    h0 = state_hash(model)
    v0 = store.save(model, "avant_correction_contrastive")
    res = apply_feedback(model, tok, r["question"], "correction", r["answer"],
                         lr=lr, steps=steps, wrong_answer=bad)
    v1 = store.save(model, "correction_contrastive")
    rb = store.rollback(model, v0["version"])
    return {
        "version_changed": v0["sha256"] != v1["sha256"],
        "rollback_bit_exact": bool(rb["restored"] and state_hash(model) == h0),
        "good_up": bool(res["prob_after"] > res["prob_before"]),
        "bad_down": bool(res["wrong_decreased"]),
    }


def measure_boucle_correction(bank: dict, tok, lr=1e-3, steps=1) -> dict:
    """Integration reelle dans run_boucle : la mauvaise reponse baisse aussi."""
    model = load_boucle_model(0)
    r = bank["test"][0]
    run_dir = WORK / "runs" / "mesures_ameliorations" / "correction"
    run_dir.mkdir(parents=True, exist_ok=True)
    store = VersionStore(run_dir / "versions")
    jp = run_dir / "journal.jsonl"
    if jp.exists():
        jp.unlink()
    rec = run_boucle(model, tok, store, r["question"], expected=r["answer"],
                     correction=r["answer"], verifier=Verifier(), lr=lr, steps=steps,
                     max_new_tokens=16, eval_rows=bank["test"][:5], journal_path=jp)
    fbr = rec["feedback"]
    return {
        "wrong_answer_trim": (fbr.get("wrong_answer") or "")[:120],
        "prob_good_before": fbr.get("prob_before"), "prob_good_after": fbr.get("prob_after"),
        "prob_bad_before": fbr.get("wrong_prob_before"),
        "prob_bad_after": fbr.get("wrong_prob_after"),
        "good_up": fbr.get("effect_ok"), "bad_down": fbr.get("wrong_decreased"),
        "version_changed": rec["version_before"]["sha256"] != rec["version_after"]["sha256"],
        "eval_delta": rec.get("eval_delta"),
        "journal_lines": len(jp.read_text(encoding="utf-8").splitlines()) if jp.exists() else 0,
    }


def measure_raffinage(bank: dict, tok, seed: int = 0, n_cases: int = 40,
                      grad_lr: float = 3e-3, grad_steps: int = 10) -> dict:
    """Variantes de raffinage sur des cas faux apparies (meme cas sans raffinage)."""
    pool = bank["test"] + bank["train"]
    model = load_boucle_model(seed)
    init = fresh_weights(model)
    model.load_state_dict(init)
    cases = []
    t0 = time.time()
    for r in pool:
        if len(cases) >= n_cases:
            break
        bad = generate_greedy(model, tok, r["question"], max_new_tokens=16)
        sim0 = similarity(bad, r["answer"])
        if sim0 >= 0.5:
            continue
        cases.append({"question": r["question"], "expected": r["answer"],
                      "bad": bad, "sim_before": sim0,
                      "split": "test" if r in bank["test"] else "train"})
    gen_seconds = time.time() - t0
    variants = {
        "baseline_actuel": lambda m, q, bad, exp: refine_current(m, tok, q, bad, 16),
        "prompt_feedback_32": lambda m, q, bad, exp: refine_prompt_feedback(m, tok, q, bad, 32),
        "candidats_confiance": lambda m, q, bad, exp: refine_candidates_confidence(m, tok, q, bad),
        "gradient_supervise_10pas": lambda m, q, bad, exp: refine_gradient_supervise(
            m, tok, q, bad, exp, lr=grad_lr, steps=grad_steps),
    }
    results = {}
    for name, fn in variants.items():
        t1 = time.time()
        before, after = [], []
        rows = []
        for c in cases:
            model.load_state_dict(init)
            out = fn(model, c["question"], c["bad"], c["expected"])
            sim_after = similarity(out, c["expected"])
            before.append(c["sim_before"])
            after.append(sim_after)
            rows.append({
                "split": c["split"], "question": c["question"],
                "sim_before": c["sim_before"], "sim_after": sim_after,
                "delta": sim_after - c["sim_before"],
                "exact_after": normalize_answer(out) == normalize_answer(c["expected"]),
                "output_trim": out[:120],
            })
        st = paired_stats(before, after)
        st["exact_after_count"] = sum(1 for r in rows if r["exact_after"])
        st["seconds"] = round(time.time() - t1, 2)
        st["uses_expected"] = name.startswith("gradient")
        st["rows"] = rows
        results[name] = st
        print(f"  [raffinage {name}] n={st['n']} sim {st['sim_before_mean']:.3f}"
              f"->{st['sim_after_mean']:.3f} delta={st['delta_mean']:+.3f} "
              f"SE={st['delta_se']:.3f} t={st['t']:.2f} p={st['p_normal']:.4f} "
              f"W/L/T={st['wins']}/{st['losses']}/{st['ties']} "
              f"exact_after={st['exact_after_count']} [{st['seconds']}s]", flush=True)
    return {
        "seed": seed, "n_cases": len(cases),
        "n_test": sum(1 for c in cases if c["split"] == "test"),
        "n_train": sum(1 for c in cases if c["split"] == "train"),
        "grad_lr": grad_lr, "grad_steps": grad_steps,
        "generation_seconds": round(gen_seconds, 2),
        "variants": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--refine-seed", type=int, default=0)
    ap.add_argument("--refine-cases", type=int, default=40)
    ap.add_argument("--out", default=str(ROOT / "mesures" / "mesures_ameliorations.json"))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    t_all = time.time()
    tok = load_tokenizer()
    bank = load_bank()
    result: dict = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "threads": torch.get_num_threads(),
        "bank": {"n_lessons": bank["n_lessons"], "n_train": bank["n_train"],
                 "n_test": bank["n_test"], "sha256": bank["sha256"]},
        "correction_contrastive": [],
        "correction_rollback": {},
        "correction_boucle": {},
        "raffinage": {},
        "rss_go_peak": rss_go(),
    }
    result["correction_contrastive"] = measure_correction_contrastive(seeds, bank, tok)
    result["correction_rollback"] = measure_rollback_after_correction(bank, tok)
    print(f"  [rollback] {result['correction_rollback']}", flush=True)
    result["correction_boucle"] = measure_boucle_correction(bank, tok)
    print(f"  [boucle correction] {result['correction_boucle']}", flush=True)
    result["raffinage"] = measure_raffinage(bank, tok, seed=args.refine_seed,
                                           n_cases=args.refine_cases)
    result["total_seconds"] = round(time.time() - t_all, 2)
    result["rss_go_peak"] = rss_go()
    save_json(Path(args.out), result)
    print(f"[mesures_ameliorations] ecrit {args.out} en {result['total_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
