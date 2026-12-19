"""Mesures reelles des agents B (distillation) et C (like/dislike, verification)
sur le vrai socle v6 (ref_v6_s<seed>.pt) et le tokenizer BPE 1024.

1 thread, empreinte memoire faible, aucun autre entrainement lourd touche.
Ecrit mesures/mesures_reelles.json.

Commande : cd agents/axone-boucle && python src/mesurer_reelles.py --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import copy
import json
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
from common import (WORK, encode_socle, load_boucle_model, load_tokenizer,  # noqa: E402
                    load_json, load_v6_model, save_json)
from couches import signal_tensor  # noqa: E402
from distillation import distill_answer, distill_text  # noqa: E402
from feedback import VersionStore, answer_nll, apply_feedback, state_hash  # noqa: E402
from predifinies import build_bank  # noqa: E402
from verification import (Verifier, evaluate_verifier, normalize_answer,  # noqa: E402
                          refine_if_error, similarity)

LR = 1e-3
STEPS = 1
WEIGHT = 1.0


def rss_go() -> float | None:
    if psutil is None:
        return None
    return round(psutil.Process().memory_info().rss / (1024 ** 3), 4)


def load_bank() -> dict:
    p = WORK / "predefinies_bank.json"
    if p.exists():
        return load_json(p)
    return build_bank()


def fresh_weights(model) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def check_gates_and_logits(seed: int) -> dict:
    """Controle des portes a zero : logits identiques a la reference v6 (ecart 0.0)."""
    from couches import PulseAxoneBoucle

    m_b = load_boucle_model(seed)
    ref = load_v6_model(seed, weights="ref_v6")
    x = torch.tensor([[12, 45, 88, 130, 7, 3, 250, 64]], dtype=torch.long)
    m_b.eval()
    ref.eval()
    with torch.no_grad():
        a = m_b(x)["logits"]
        b = ref(x)["logits"]
        c = m_b(x, signal=signal_tensor(["explique la photosynthese"]),
                feedback_vec=torch.ones(1, 4))["logits"]
    diff_ref = float((a - b).abs().max())
    diff_sig = float((a - c).abs().max())
    info = m_b.gates_info()
    n_params = int(sum(p.numel() for p in m_b.parameters()))
    return {
        "seed": seed,
        "params_total": n_params,
        "params_liaison": m_b.liaison_params(),
        "liaison_keys_kept_at_init": list(getattr(m_b, "liaison_keys_kept_at_init", [])),
        "latent_gate_norm": info["latent_gate_norm"],
        "feedback_gate_norm": info["feedback_gate_norm"],
        "logits_max_abs_diff_vs_ref_v6": diff_ref,
        "logits_max_abs_diff_with_signal_feedback": diff_sig,
        "logits_bit_equal_vs_ref_v6": bool(torch.equal(a, b)),
        "logits_bit_equal_with_signal_feedback": bool(torch.equal(a, c)),
    }


def measure_distillation(seed: int, bank: dict, tok, lr=LR, steps=STEPS,
                         weight=WEIGHT, limit_train: int | None = None) -> dict:
    """Distillation texte sur la banque (entrainement sur train, mesure train/test)."""
    train = bank["train"][:limit_train] if limit_train else bank["train"]
    test = bank["test"]
    model = load_boucle_model(seed)
    model.train()
    t0 = time.time()
    before_train = bank_loss(model, tok, train)
    before_test = bank_loss(model, tok, test)
    per_lesson = []
    losses = []
    for i, r in enumerate(train):
        res = distill_text(model, tok, r["question"], r["answer"],
                           lr=lr, steps=steps, weight=weight)
        per_lesson.append({"nll_before": res["nll_before"], "nll_after": res["nll_after"],
                           "delta_nll": res["delta_nll"]})
        losses.extend(res["losses"])
        if (i + 1) % 50 == 0 or i + 1 == len(train):
            print(f"  [distill s{seed}] {i + 1}/{len(train)} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    after_train = bank_loss(model, tok, train)
    after_test = bank_loss(model, tok, test)
    elapsed = time.time() - t0
    deltas = [p["delta_nll"] for p in per_lesson]
    improved = sum(1 for d in deltas if d < 0)
    # retention du signal de retour : gates restees a zero (aucun signal passe)
    gates = model.gates_info()
    # variante distribution : honnetement indisponible sans logits enseignant
    unavailable = distill_answer(model, tok, train[0]["question"], train[0]["answer"],
                                 mode="distribution")
    return {
        "seed": seed, "lr": lr, "steps": steps, "weight": weight,
        "n_train": len(train), "n_test": len(test),
        "train_mean_nll_before": before_train["mean_nll"],
        "train_mean_nll_after": after_train["mean_nll"],
        "train_delta_nll": after_train["mean_nll"] - before_train["mean_nll"],
        "test_mean_nll_before": before_test["mean_nll"],
        "test_mean_nll_after": after_test["mean_nll"],
        "test_delta_nll": after_test["mean_nll"] - before_test["mean_nll"],
        "lessons_improved": improved,
        "lessons_total": len(per_lesson),
        "lesson_delta_mean": sum(deltas) / max(len(deltas), 1),
        "lesson_delta_min": min(deltas) if deltas else None,
        "lesson_delta_max": max(deltas) if deltas else None,
        "gates_after": gates,
        "distribution_variant": unavailable,
        "seconds": round(elapsed, 2),
        "rss_go": rss_go(),
    }


def measure_like_dislike(seed: int, bank: dict, tok, lr=LR, steps=STEPS,
                         weight=WEIGHT) -> dict:
    """Like / dislike / correction sur chaque lecon de test, modele remis a l'etat v6."""
    model = load_boucle_model(seed)
    init_sd = fresh_weights(model)
    out = {}
    for kind in ("like", "dislike", "correction"):
        rows = []
        t0 = time.time()
        for r in bank["test"]:
            model.load_state_dict(init_sd)
            res = apply_feedback(model, tok, r["question"], kind, r["answer"],
                                 lr=lr, steps=steps, weight=weight)
            rows.append({
                "question": r["question"],
                "nll_before": res["nll_before"], "nll_after": res["nll_after"],
                "prob_before": res["prob_before"], "prob_after": res["prob_after"],
                "delta_prob": res["delta_prob"], "effect_ok": res["effect_ok"],
            })
        n = len(rows)
        dir_ok = (sum(1 for x in rows if x["effect_ok"]) / n) if n else None
        out[kind] = {
            "n": n, "lr": lr, "steps": steps, "weight": weight,
            "prob_before_mean": sum(x["prob_before"] for x in rows) / max(n, 1),
            "prob_after_mean": sum(x["prob_after"] for x in rows) / max(n, 1),
            "delta_prob_mean": sum(x["delta_prob"] for x in rows) / max(n, 1),
            "delta_prob_min": min(x["delta_prob"] for x in rows) if rows else None,
            "delta_prob_max": max(x["delta_prob"] for x in rows) if rows else None,
            "nll_before_mean": sum(x["nll_before"] for x in rows) / max(n, 1),
            "nll_after_mean": sum(x["nll_after"] for x in rows) / max(n, 1),
            "effect_ok_count": sum(1 for x in rows if x["effect_ok"]),
            "effect_ok_rate": dir_ok,
            "rows": rows,
            "seconds": round(time.time() - t0, 2),
        }
        print(f"  [{kind} s{seed}] before={out[kind]['prob_before_mean']:.6g} "
              f"after={out[kind]['prob_after_mean']:.6g} "
              f"ok={out[kind]['effect_ok_count']}/{n}", flush=True)
    return out


def measure_verification(seed: int, bank: dict, tok, max_new_tokens=16) -> dict:
    """Verification sur les reponses generees reelles (test 16) + cas controle."""
    model = load_boucle_model(seed)
    model.eval()
    verifier = Verifier()
    records = []
    rows = []
    t0 = time.time()
    for r in bank["test"]:
        ans = generate_greedy(model, tok, r["question"], max_new_tokens=max_new_tokens)
        check = verifier.check(ans, expected=r["answer"])
        really_wrong = normalize_answer(ans) != normalize_answer(r["answer"])
        records.append({"has_error": check["has_error"], "really_wrong": really_wrong})
        rows.append({
            "question": r["question"], "generated": ans,
            "expected_trim": r["answer"][:160],
            "similarity": check["score"], "has_error": check["has_error"],
            "really_wrong": really_wrong,
        })
    ev = evaluate_verifier(records)
    # raffinage : n'appelle regen que si erreur detectee
    calls = {"n": 0}

    def make_regen(q, bad):
        calls["n"] += 1
        return generate_greedy(model, tok, q + " Reponse : " + bad + " Correction :",
                               max_new_tokens=max_new_tokens)

    gained = []
    for r, row in zip(bank["test"], rows):
        if not row["has_error"]:
            continue
        res = refine_if_error(r["question"], row["generated"], verifier, make_regen,
                              expected=r["answer"])
        gained.append({
            "question": r["question"],
            "sim_before": similarity(row["generated"], r["answer"]),
            "sim_after": similarity(res["final"], r["answer"]),
            "refined": res["refined"],
        })
    bank_regen_calls = calls["n"]
    # controles : bonne reponse laissee telle quelle, mauvaise detectee
    q0, a0 = bank["test"][0]["question"], bank["test"][0]["answer"]
    ctrl_good = refine_if_error(q0, a0, verifier, make_regen, expected=a0)
    ctrl_bad = refine_if_error(q0, "reponse sans rapport avec le sujet", verifier,
                               make_regen, expected=a0)
    return {
        "seed": seed, "max_new_tokens": max_new_tokens,
        "n_test": len(rows),
        "verifier_eval": ev,
        "rows": rows,
        "refine_calls_bank": bank_regen_calls,
        "refine_calls_only_on_detected_error": bank_regen_calls,
        "refined_count": len(gained),
        "refine_gain": {
            "sim_before_mean": (sum(g["sim_before"] for g in gained) / len(gained)) if gained else None,
            "sim_after_mean": (sum(g["sim_after"] for g in gained) / len(gained)) if gained else None,
            "rows": gained,
        },
        "control_correct_answer": {
            "has_error": ctrl_good["check"]["has_error"],
            "refined": ctrl_good["refined"],
        },
        "control_wrong_answer": {
            "has_error": ctrl_bad["check"]["has_error"],
            "refined": ctrl_bad["refined"],
        },
        "seconds": round(time.time() - t0, 2),
    }


def measure_correction_versions(seed: int, bank: dict, tok, lr=LR, steps=STEPS) -> dict:
    """Correction humaine reelle : bonne reponse monte, mauvaise baisse, rollback au bit."""
    model = load_boucle_model(seed)
    r = bank["test"][0]
    good, bad = r["answer"], generate_greedy(model, tok, r["question"], max_new_tokens=16)
    if normalize_answer(bad) == normalize_answer(good):
        bad = "reponse fausse sans rapport avec la question"
    prob_good_before = float(torch.exp(-answer_nll(model, tok, r["question"], good)))
    prob_bad_before = float(torch.exp(-answer_nll(model, tok, r["question"], bad)))
    version_dir = WORK / "versions" / "mesures_reelles"
    store = VersionStore(version_dir)
    v0 = store.save(model, "avant_correction")
    h0 = state_hash(model)
    res = apply_feedback(model, tok, r["question"], "correction", good, lr=lr, steps=steps)
    prob_good_after = float(torch.exp(-answer_nll(model, tok, r["question"], good)))
    prob_bad_after = float(torch.exp(-answer_nll(model, tok, r["question"], bad)))
    v1 = store.save(model, "correction")
    rb = store.rollback(model, v0["version"])
    return {
        "seed": seed, "question": r["question"], "good_answer_trim": good[:160],
        "bad_answer": bad, "lr": lr, "steps": steps,
        "prob_good_before": prob_good_before, "prob_good_after": prob_good_after,
        "prob_bad_before": prob_bad_before, "prob_bad_after": prob_bad_after,
        "correction_prob_before": res["prob_before"],
        "correction_prob_after": res["prob_after"],
        "version_before": v0["sha256"][:16], "version_after": v1["sha256"][:16],
        "version_changed": v0["sha256"] != v1["sha256"],
        "rollback_bit_exact": bool(rb["restored"] and state_hash(model) == h0),
    }


def measure_boucle_e2e(seed: int, bank: dict, tok, limit=5, lr=LR, steps=STEPS) -> dict:
    """Boucle complete A->B->C sur quelques exemples reels."""
    model = load_boucle_model(seed)
    rows = bank["test"][:limit]
    run_dir = WORK / "runs" / "mesures_reelles"
    run_dir.mkdir(parents=True, exist_ok=True)
    store = VersionStore(run_dir / "versions")
    journal = run_dir / "journal.jsonl"
    if journal.exists():
        journal.unlink()
    verifier = Verifier()
    out = []
    t0 = time.time()
    for i, r in enumerate(rows):
        fb = "like" if i % 2 == 0 else "dislike"
        rec = run_boucle(model, tok, store, r["question"], expected=r["answer"],
                         feedback=fb, verifier=verifier, lr=lr, steps=steps,
                         max_new_tokens=16, eval_rows=rows, journal_path=journal)
        fbr = rec["feedback"]
        out.append({
            "question": r["question"], "feedback": fb,
            "answer_generated": rec["answer"][:120],
            "verification_has_error": rec["verification"]["has_error"],
            "similarity": rec["verification"]["score"],
            "refined": rec["refined"],
            "prob_before": fbr.get("prob_before"), "prob_after": fbr.get("prob_after"),
            "delta_prob": fbr.get("delta_prob"), "effect_ok": fbr.get("effect_ok"),
            "eval_nll_before": rec["eval_before"]["mean_nll"],
            "eval_nll_after": rec["eval_after"]["mean_nll"],
            "eval_delta": rec["eval_delta"],
            "version_changed": rec["version_before"]["sha256"] != rec["version_after"]["sha256"],
            "seconds": rec["seconds"],
        })
        print(f"  [boucle s{seed}] {i + 1}/{len(rows)} {fb} "
              f"ok={rec['feedback'].get('effect_ok')} delta={rec['eval_delta']}", flush=True)
    journal_lines = len(journal.read_text(encoding="utf-8").splitlines()) if journal.exists() else 0
    return {
        "seed": seed, "limit": limit, "lr": lr, "steps": steps,
        "rows": out, "journal_lines": journal_lines,
        "journal_path": str(journal),
        "seconds": round(time.time() - t0, 2),
        "rss_go": rss_go(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--weight", type=float, default=WEIGHT)
    ap.add_argument("--distill-limit", type=int, default=0,
                    help="0 = toute la banque train (289)")
    ap.add_argument("--e2e-limit", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "mesures" / "mesures_reelles.json"))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    t_all = time.time()
    tok = load_tokenizer()
    bank = load_bank()
    result: dict = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "lr": args.lr, "steps": args.steps, "weight": args.weight,
        "bank": {"n_lessons": bank["n_lessons"], "n_train": bank["n_train"],
                 "n_test": bank["n_test"], "leak_shared": bank["leak"]["shared"],
                 "sha256": bank["sha256"]},
        "gates": [], "distillation": [], "like_dislike": [], "verification": [],
        "correction_versions": [], "boucle_e2e": [],
        "rss_go_peak": rss_go(),
    }
    for seed in seeds:
        print(f"=== seed {seed} ===", flush=True)
        g = check_gates_and_logits(seed)
        result["gates"].append(g)
        print(f"  gates lat={g['latent_gate_norm']} fb={g['feedback_gate_norm']} "
              f"diff={g['logits_max_abs_diff_vs_ref_v6']} bit_equal={g['logits_bit_equal_vs_ref_v6']}",
              flush=True)
        d = measure_distillation(seed, bank, tok, lr=args.lr, steps=args.steps,
                                 weight=args.weight,
                                 limit_train=args.distill_limit or None)
        result["distillation"].append(d)
        print(f"  distill train {d['train_mean_nll_before']:.4f} -> {d['train_mean_nll_after']:.4f} "
              f"(delta {d['train_delta_nll']:+.4f}) | test {d['test_mean_nll_before']:.4f} -> "
              f"{d['test_mean_nll_after']:.4f} ({d['test_delta_nll']:+.4f}) "
              f"[{d['seconds']}s]", flush=True)
        ld = measure_like_dislike(seed, bank, tok, lr=args.lr, steps=args.steps,
                                  weight=args.weight)
        result["like_dislike"].append({"seed": seed, **ld})
        v = measure_verification(seed, bank, tok)
        result["verification"].append(v)
        print(f"  verification detected={v['verifier_eval']['detected']}/"
              f"{v['verifier_eval']['n_wrong']} false_alarms="
              f"{v['verifier_eval']['false_alarms']}/{v['verifier_eval']['n_right']}", flush=True)
        c = measure_correction_versions(seed, bank, tok, lr=args.lr, steps=args.steps)
        result["correction_versions"].append(c)
        print(f"  correction good {c['prob_good_before']:.6g}->{c['prob_good_after']:.6g} "
              f"bad {c['prob_bad_before']:.6g}->{c['prob_bad_after']:.6g} "
              f"rollback={c['rollback_bit_exact']}", flush=True)
        if seed == seeds[0]:
            e2e = measure_boucle_e2e(seed, bank, tok, limit=args.e2e_limit,
                                     lr=args.lr, steps=args.steps)
            result["boucle_e2e"].append(e2e)
        r = rss_go()
        if r is not None and (result["rss_go_peak"] is None or r > result["rss_go_peak"]):
            result["rss_go_peak"] = r
    result["total_seconds"] = round(time.time() - t_all, 2)
    result["rss_go_peak"] = rss_go()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json(out, result)
    print(f"[mesures_reelles] ecrit {out} en {result['total_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
