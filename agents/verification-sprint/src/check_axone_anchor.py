"""Verifie l'ancrage AXONE : recapture par lecon vs ancrage fixe aux poids v6.

Reproduit le protocole des sections 13/14 de axone-boucle sur 10 lecons, 3 graines.
Variante `fixe_v6` : a chaque lecon, apres le pas AdamW (sans ancrage interne),
p <- (1-alpha)*p + alpha*p_v6_origine avec alpha=0.1. C'est l'operation que le
rapport decrit ; le code actuel recapure les poids avant chaque appel, donc
ancre vers la lecon precedente.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
AX = WORKSPACE / "axone-boucle" / "agents" / "axone-boucle"
sys.path.insert(0, str(AX / "src"))
torch.set_num_threads(1)

from boucle import generate_greedy  # noqa: E402
from common import (evaluate_phrases_batched, evaluate_val_batched,  # noqa: E402
                    load_bench_rows, load_boucle_model, load_json, load_tokenizer,
                    load_val_corpus, save_json)
from feedback import VersionStore, answer_nll, apply_feedback, state_hash  # noqa: E402
from predifinies import build_bank  # noqa: E402
from verification import normalize_answer  # noqa: E402

ALPHA = 0.1
LESSONS = 10


def prob_of(model, tok, q, a):
    return float(torch.exp(-answer_nll(model, tok, q, a)))


def main() -> int:
    tok = load_tokenizer()
    bank = build_bank()
    data = load_val_corpus()
    benches = load_bench_rows()
    R = load_json(AX / "mesures" / "mesures_retention.json")["entries"]
    A = load_json(AX / "mesures" / "mesures_ancrage.json")["entries"]
    results = {"fixed_v6_anchor10": {},
               "meta": {"alpha": ALPHA, "lessons": LESSONS,
                        "definition": "p <- (1-alpha)*p + alpha*p_v6_origine apres chaque lecon"}}
    for seed in (0, 1, 2):
        model = load_boucle_model(seed)
        model.eval()
        sd0 = {k: v.detach().clone() for k, v in model.named_parameters()}
        h0 = state_hash(model)
        td = tempfile.mkdtemp(prefix="axone_anchor_")
        store = VersionStore(Path(td))
        v0 = store.save(model, "avant")
        prepared = []
        for r in bank["test"][:LESSONS]:
            bad = generate_greedy(model, tok, r["question"], max_new_tokens=16)
            if normalize_answer(bad) == normalize_answer(r["answer"]):
                bad = "reponse fausse sans rapport avec la question"
            prepared.append((r["question"], r["answer"], bad))
        corrections = []
        for i, (q, good, bad) in enumerate(prepared):
            gb, bb = prob_of(model, tok, q, good), prob_of(model, tok, q, bad)
            res = apply_feedback(model, tok, q, "correction", good,
                                 lr=1e-3, steps=1, weight=1.0,
                                 wrong_answer=bad, wrong_weight=1.0,
                                 anchor_alpha=0.0)
            with torch.no_grad():
                for n, p in model.named_parameters():
                    p.mul_(1.0 - ALPHA).add_(sd0[n], alpha=ALPHA)
            ga, ba = prob_of(model, tok, q, good), prob_of(model, tok, q, bad)
            corrections.append({
                "lesson_index": i, "question": q,
                "good_before": gb, "good_after": ga,
                "bad_before": bb, "bad_after": ba,
                "good_rose": bool(ga > gb), "bad_decreased": bool(ba < bb),
                "effect_ok": bool(res["effect_ok"])})
        val = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=16)
        ret = {"val_full_bpc": val["val_bpc"], "val_full_top1": val["val_top1"],
               "val_full_tokens": val["val_tokens"], "val_full_windows": val["windows"]}
        for key in ("test40", "test_large", "test_ext"):
            r = evaluate_phrases_batched(model, tok, benches[key], batch_size=16)
            ret[f"{key}_bpc"] = r["test_bpc"]
            ret[f"{key}_top1"] = r["test_top1"]
        base = R[f"s{seed}"]["baseline"]["retention"]
        cur = A[f"s{seed}"]["anchor10"]["k10"]["retention"]
        sha_end = state_hash(model)
        rb = store.rollback(model, v0["version"])
        hr = state_hash(model)
        equal = all(torch.equal(dict(model.named_parameters())[k], sd0[k]) for k in sd0)
        shutil.rmtree(td, ignore_errors=True)
        d = {
            "val_full": ret["val_full_bpc"] - base["val_full_bpc"],
            "test40": ret["test40_bpc"] - base["test40_bpc"],
            "test_large": ret["test_large_bpc"] - base["test_large_bpc"],
            "test_ext": ret["test_ext_bpc"] - base["test_ext_bpc"],
            "top1_val": ret["val_full_top1"] - base["val_full_top1"],
        }
        results["fixed_v6_anchor10"][f"s{seed}"] = {
            "seed": seed, "corrections": corrections, "retention": ret, "deltas": d,
            "sha_initial": h0, "sha_after": sha_end,
            "weights_changed": bool(sha_end != h0),
            "sha_after_rollback": hr,
            "rollback_bit_exact": bool(rb["restored"] and hr == h0 and equal),
        }
        print(f"[s{seed}] fixed anchor10 k10 deltas " +
              " ".join(f"{k}={v:+.6f}" for k, v in d.items()), flush=True)
        print(f"  rollback_bit_exact={results['fixed_v6_anchor10'][f's{seed}']['rollback_bit_exact']} "
              f"good_bad_ok={sum(c['good_rose'] and c['bad_decreased'] for c in corrections)}/10", flush=True)
        print(f"  rapport actuel anchor10 k10 deltas "
              f"val={cur['val_full_bpc']-base['val_full_bpc']:+.6f} "
              f"ext={cur['test_ext_bpc']-base['test_ext_bpc']:+.6f} "
              f"top1={cur['val_full_top1']-base['val_full_top1']:+.6f}", flush=True)
    keys = ("val_full", "test40", "test_large", "test_ext", "top1_val")
    summ = {k: sum(results["fixed_v6_anchor10"][f"s{s}"]["deltas"][k] for s in (0, 1, 2)) / 3
            for k in keys}
    results["summary_mean"] = summ
    # valeurs du rapport actuel pour comparaison directe
    cur_summ = {}
    for k, field in (("val_full", "val_full_bpc"), ("test40", "test40_bpc"),
                     ("test_large", "test_large_bpc"), ("test_ext", "test_ext_bpc"),
                     ("top1_val", "val_full_top1")):
        cur_summ[k] = sum(A[f"s{s}"]["anchor10"]["k10"]["retention"][field]
                          - R[f"s{s}"]["baseline"]["retention"][field]
                          for s in (0, 1, 2)) / 3
    results["report_current_anchor10_k10_mean"] = cur_summ
    print("moyenne 3 graines fixed_v6:", {k: round(v, 6) for k, v in summ.items()}, flush=True)
    print("moyenne 3 graines rapport  :", {k: round(v, 6) for k, v in cur_summ.items()}, flush=True)
    out = HERE.parent / "mesures" / "axone_anchor_fixed_v6.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json(out, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
