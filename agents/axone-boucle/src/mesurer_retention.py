"""Retention apres correction contrastive sur le vrai socle v6 (section 10).

Un run = un couple (graine, mode). Chaque run :
- charge ref_v6_s<seed> dans PulseAxoneBoucle (portes a zero) ;
- applique 0, 1 ou 3 corrections contrastives (lecons test, wrong_answer = sortie
  gloutonne reelle du modele avant correction) ; mode masque : softmax de la perte
  restreinte aux tokens de la bonne et de la mauvaise reponse ;
- mesure avant/apres sur val_full (e10_tok.pt, toutes les fenetres), test40,
  test_large, test_ext ;
- rollback via VersionStore puis controle SHA256 des poids identique au depart
  (bit-exact) ;
- fusionne son resultat dans le JSON de sortie.

1 thread, garde memoire 5,80 Go. N'annonce aucun temps machine (une tranche
d'entrainement lourde tourne en parallele). Aucun poids n'est ecrit dans le depot.
"""
from __future__ import annotations

import argparse
import hashlib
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
from common import (WORK, encode_socle, evaluate_phrases_batched,  # noqa: E402
                    evaluate_val_batched, load_bench_rows, load_boucle_model,
                    load_json, load_tokenizer, load_val_corpus, save_json)
from feedback import (VersionStore, answer_nll, apply_feedback, encode_qa,  # noqa: E402
                      state_hash)
from predifinies import build_bank  # noqa: E402
from verification import normalize_answer  # noqa: E402

MEMORY_GUARD_GO = 5.80


def rss_go() -> float | None:
    if psutil is None:
        return None
    return round(psutil.Process().memory_info().rss / (1024 ** 3), 4)


def load_bank() -> dict:
    p = WORK / "predefinies_bank.json"
    return load_json(p) if p.exists() else build_bank()


def weights_sha256(model) -> str:
    return state_hash(model)


def tensor_bytes_equal(model, init_sd: dict) -> bool:
    sd = model.state_dict()
    if set(sd) != set(init_sd):
        return False
    return all(torch.equal(sd[k], init_sd[k]) for k in init_sd)


def eval_retention(model, tok, data, benches) -> dict:
    val = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=16)
    out = {
        "val_full_bpc": val["val_bpc"],
        "val_full_top1": val["val_top1"],
        "val_full_tokens": val["val_tokens"],
        "val_full_windows": val["windows"],
    }
    for key in ("test40", "test_large", "test_ext"):
        r = evaluate_phrases_batched(model, tok, benches[key], batch_size=16)
        out[f"{key}_bpc"] = r["test_bpc"]
        out[f"{key}_top1"] = r["test_top1"]
        out[f"{key}_phrases"] = r["test_phrases"]
    return out


def prob_of(model, tok, q: str, a: str) -> float:
    return float(torch.exp(-answer_nll(model, tok, q, a)))


def answer_token_ids(tok, question: str, answer: str) -> list[int]:
    ids, start = encode_qa(tok, question, answer)
    return list(ids[max(0, start - 1):])


def run_entry(seed: int, mode: str, bank: dict, tok, data, benches) -> dict:
    model = load_boucle_model(seed)
    model.eval()
    init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    h0 = weights_sha256(model)
    store = VersionStore(WORK / "versions" / "retention")
    v_init = store.save(model, f"s{seed}_{mode}_avant_correction")

    lessons = bank["test"][:3]
    prepared = []
    for r in lessons:
        bad = generate_greedy(model, tok, r["question"], max_new_tokens=16)
        if normalize_answer(bad) == normalize_answer(r["answer"]):
            bad = "reponse fausse sans rapport avec la question"
        prepared.append({"question": r["question"], "good": r["answer"], "bad": bad})

    k = {"baseline": 0, "corr1": 1, "corr3": 3, "corr1_masked": 1}[mode]
    masked = mode == "corr1_masked"
    corrections = []
    for i in range(k):
        p = prepared[i]
        allowed = None
        if masked:
            allowed = sorted(set(answer_token_ids(tok, p["question"], p["good"])) |
                             set(answer_token_ids(tok, p["question"], p["bad"])))
        gb, bb = prob_of(model, tok, p["question"], p["good"]), prob_of(model, tok, p["question"], p["bad"])
        res = apply_feedback(model, tok, p["question"], "correction", p["good"],
                             lr=1e-3, steps=1, weight=1.0, wrong_answer=p["bad"],
                             wrong_weight=1.0, allowed_token_ids=allowed)
        ga, ba = prob_of(model, tok, p["question"], p["good"]), prob_of(model, tok, p["question"], p["bad"])
        corrections.append({
            "lesson_index": i, "question": p["question"],
            "bad_answer_trim": p["bad"][:160],
            "prob_good_before": gb, "prob_good_after": ga,
            "prob_bad_before": bb, "prob_bad_after": ba,
            "good_rose": bool(ga > gb), "bad_decreased": bool(ba < bb),
            "allowed_vocab_size": len(allowed) if allowed else None,
            "effect_ok": res["effect_ok"], "wrong_decreased": res.get("wrong_decreased"),
        })
        print(f"  [s{seed} {mode}] lecon {i} : bonne {gb:.6g}->{ga:.6g}, "
              f"mauvaise {bb:.6g}->{ba:.6g}", flush=True)

    h_after = weights_sha256(model)
    retention_after = eval_retention(model, tok, data, benches)

    # rollback de l'etat corrige vers la version initiale + controle SHA256 bit-exact
    rb = store.rollback(model, v_init["version"])
    h_rb = weights_sha256(model)
    bytes_equal = tensor_bytes_equal(model, init_sd)

    return {
        "seed": seed, "mode": mode, "lessons_corrected": k, "masked": masked,
        "corrections": corrections,
        "weights_changed_by_correction": bool(h_after != h0),
        "sha256_initial": h0,
        "sha256_after_correction": h_after,
        "sha256_after_rollback": h_rb,
        "rollback_bit_exact": bool(rb["restored"] and h_rb == h0 and bytes_equal),
        "tensor_bytes_equal_initial": bytes_equal,
        "retention": retention_after,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mode", required=True,
                    choices=["baseline", "corr1", "corr3", "corr1_masked"])
    ap.add_argument("--out", default=str(ROOT / "mesures" / "mesures_retention.json"))
    args = ap.parse_args()

    out_path = Path(args.out)
    existing = load_json(out_path) if out_path.exists() else {}
    existing.setdefault("entries", {})
    meta = {
        "note": "un run = un couple (graine, mode) ; modes baseline/corr1/corr3/corr1_masked",
        "lr": 1e-3, "steps": 1, "weight": 1.0, "wrong_weight": 1.0,
        "runs": ["0:baseline", "0:corr1", "0:corr3", "0:corr1_masked",
                 "1:baseline", "1:corr1", "1:corr3", "1:corr1_masked",
                 "2:baseline", "2:corr1", "2:corr3", "2:corr1_masked"],
        "masked_definition": "softmax de la perte de correction restreinte aux tokens "
                             "de la bonne et de la mauvaise reponse",
    }
    tok = load_tokenizer()
    bank = load_bank()
    data = load_val_corpus()
    benches = load_bench_rows()

    entry = run_entry(args.seed, args.mode, bank, tok, data, benches)
    existing["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
    existing["threads"] = torch.get_num_threads()
    existing["meta"] = meta
    existing["bank"] = {"n_lessons": bank["n_lessons"], "n_train": bank["n_train"],
                        "n_test": bank["n_test"], "sha256": bank["sha256"]}
    existing["memory_guard_go"] = MEMORY_GUARD_GO
    rss = rss_go()
    existing.setdefault("rss_go_values", []).append(rss)
    existing["rss_go_peak"] = max([x for x in existing["rss_go_values"] if x is not None] or [0.0])
    existing["memory_guard_ok"] = bool(existing["rss_go_peak"] < MEMORY_GUARD_GO)
    existing["entries"].setdefault(f"s{args.seed}", {})[args.mode] = entry
    save_json(out_path, existing)
    r = entry["retention"]
    print(f"[s{args.seed} {args.mode}] val_full_bpc={r['val_full_bpc']:.6f} "
          f"test40={r['test40_bpc']:.6f} test_large={r['test_large_bpc']:.6f} "
          f"test_ext={r['test_ext_bpc']:.6f} rollback_bit_exact="
          f"{entry['rollback_bit_exact']} RSS={rss} Go", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
