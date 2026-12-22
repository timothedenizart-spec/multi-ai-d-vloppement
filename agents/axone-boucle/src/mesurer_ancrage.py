"""Reduire le degat de retention de la correction contrastive (section 11).

Un run = un couple (graine, mode). Meme protocole que la section 10 :
correction contrastive (wrong_answer = sortie gloutonne reelle avant correction),
1 ou 3 lecons de test, mesure sur val_full (toutes les fenetres de e10_tok.pt),
test40, test_large, test_ext, plus effet sur la bonne et la mauvaise reponse.

Modes :
- `anchor10`, `anchor20`, `anchor30`, `anchor50`, `anchor70` : ancrage L2 decouple
  apres chaque pas (rappel 10 a 70 %). Les modes historiques recapturaient l'ancre
  a chaque lecon ; les modes `fixed10`, `fixed30` figent l'ancre une seule fois aux
  poids v6 d'origine au debut de la serie (`anchor_to="original"` +
  `capture_anchor_state`, meme ancre pour toutes les lecons).
- `head` : mise a jour de la seule couche de sortie (poids + biais, poids lies).
- `vocab_anchor` : mise a jour des seules lignes de la couche de sortie des tokens
  de la bonne et de la mauvaise reponse, avec ancrage 30 %.

Baselines (aucune correction) et correction pleine (corr1, corr3) : reprises de
`mesures_retention.json` (memes poids, memes fenetres).
1 thread, garde memoire 5,80 Go. Aucune mesure de temps machine.
"""
from __future__ import annotations

import argparse
import sys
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
from common import (WORK, evaluate_phrases_batched, evaluate_val_batched,  # noqa: E402
                    load_bench_rows, load_boucle_model, load_json, load_tokenizer,
                    load_val_corpus, save_json)
from feedback import (VersionStore, answer_nll, apply_feedback, capture_anchor_state,  # noqa: E402
                      encode_qa, state_hash)
from predifinies import build_bank  # noqa: E402
from verification import normalize_answer  # noqa: E402

MEMORY_GUARD_GO = 5.80
ANCHOR_ALPHA = {"anchor10": 0.1, "anchor20": 0.2, "anchor30": 0.3,
               "anchor50": 0.5, "anchor70": 0.7}
FIXED_ALPHA = {"fixed10": 0.1, "fixed30": 0.3}
MODES = ["anchor10", "anchor20", "anchor30", "anchor50", "anchor70",
         "fixed10", "fixed30", "head", "vocab_anchor"]


def rss_go() -> float | None:
    if psutil is None:
        return None
    return round(psutil.Process().memory_info().rss / (1024 ** 3), 4)


def load_bank() -> dict:
    p = WORK / "predefinies_bank.json"
    return load_json(p) if p.exists() else build_bank()


def eval_retention(model, tok, data, benches) -> dict:
    val = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=16)
    out = {
        "val_full_bpc": val["val_bpc"], "val_full_top1": val["val_top1"],
        "val_full_tokens": val["val_tokens"], "val_full_windows": val["windows"],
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


def run_entry(seed: int, mode: str, k: int, bank: dict, tok, data, benches) -> dict:
    model = load_boucle_model(seed)
    model.eval()
    init_sd = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
    # Ancre figee: capturee une seule fois aux poids v6 d'origine, avant toute lecon.
    anchor_sd = capture_anchor_state(model) if mode in FIXED_ALPHA else None
    h0 = state_hash(model)
    # Magasin isole par run : evite toute collision de journal/version entre
    # processus lances en parallele (rollback bit-exact par construction).
    store = VersionStore(WORK / "versions" / "ancrage_fixe" / f"s{seed}_{mode}_k{k}")
    v_init = store.save(model, f"s{seed}_{mode}_k{k}_avant")

    prepared = []
    for r in bank["test"][:max(3, k)]:
        bad = generate_greedy(model, tok, r["question"], max_new_tokens=16)
        if normalize_answer(bad) == normalize_answer(r["answer"]):
            bad = "reponse fausse sans rapport avec la question"
        prepared.append({"question": r["question"], "good": r["answer"], "bad": bad})

    corrections = []
    for i in range(k):
        p = prepared[i]
        kwargs = {}
        if mode in ANCHOR_ALPHA:
            kwargs["anchor_alpha"] = ANCHOR_ALPHA[mode]
        elif mode in FIXED_ALPHA:
            kwargs["anchor_alpha"] = FIXED_ALPHA[mode]
            kwargs["anchor_to"] = "original"
            kwargs["anchor_state"] = anchor_sd
        elif mode == "head":
            kwargs["update_scope"] = "head"
        elif mode == "vocab_anchor":
            rows = sorted(set(answer_token_ids(tok, p["question"], p["good"])) |
                          set(answer_token_ids(tok, p["question"], p["bad"])))
            kwargs["update_scope"] = "head"
            kwargs["head_rows"] = rows
            kwargs["anchor_alpha"] = 0.3
        gb = prob_of(model, tok, p["question"], p["good"])
        bb = prob_of(model, tok, p["question"], p["bad"])
        res = apply_feedback(model, tok, p["question"], "correction", p["good"],
                             lr=1e-3, steps=1, weight=1.0, wrong_answer=p["bad"],
                             wrong_weight=1.0, **kwargs)
        ga = prob_of(model, tok, p["question"], p["good"])
        ba = prob_of(model, tok, p["question"], p["bad"])
        corrections.append({
            "lesson_index": i, "question": p["question"],
            "bad_answer_trim": p["bad"][:160],
            "prob_good_before": gb, "prob_good_after": ga,
            "prob_bad_before": bb, "prob_bad_after": ba,
            "good_rose": bool(ga > gb), "bad_decreased": bool(ba < bb),
            "effect_ok": res["effect_ok"], "wrong_decreased": res.get("wrong_decreased"),
        })
        print(f"  [s{seed} {mode} k{k}] lecon {i} : bonne {gb:.6g}->{ga:.6g}, "
              f"mauvaise {bb:.6g}->{ba:.6g}", flush=True)

    h_after = state_hash(model)
    retention = eval_retention(model, tok, data, benches)
    rb = store.rollback(model, v_init["version"])
    h_rb = state_hash(model)
    bytes_equal = all(torch.equal(model.state_dict()[kk], init_sd[kk]) for kk in init_sd)
    return {
        "seed": seed, "mode": mode, "lessons_corrected": k,
        "corrections": corrections,
        "weights_changed_by_correction": bool(h_after != h0),
        "sha256_initial": h0, "sha256_after_correction": h_after,
        "sha256_after_rollback": h_rb,
        "rollback_bit_exact": bool(rb["restored"] and h_rb == h0 and bytes_equal),
        "retention": retention,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--lessons", type=int, default=1, choices=[1, 3, 5, 10])
    ap.add_argument("--out", default=str(ROOT / "mesures" / "mesures_ancrage.json"))
    args = ap.parse_args()

    out_path = Path(args.out)
    existing = load_json(out_path) if out_path.exists() else {}
    existing.setdefault("entries", {})
    tok = load_tokenizer()
    bank = load_bank()
    data = load_val_corpus()
    benches = load_bench_rows()
    entry = run_entry(args.seed, args.mode, args.lessons, bank, tok, data, benches)
    existing["threads"] = torch.get_num_threads()
    existing["meta"] = {
        "lr": 1e-3, "steps": 1, "weight": 1.0, "wrong_weight": 1.0,
        "anchor_alpha": {**ANCHOR_ALPHA, **FIXED_ALPHA},
        "anchor_definition": "ancrage L2 decouple (p <- (1-alpha)*p + alpha*p_depart) "
                             "apres chaque pas ; modes fixed10/fixed30 : ancre figee une "
                             "seule fois aux poids v6 d'origine via anchor_to='original' "
                             "+ capture_anchor_state ; modes anchor* : ancre recapturee a "
                             "chaque appel (historique, defaut de la section 11 a 14)",
        "head": "seule la couche de sortie (poids + biais, lies a ctm.readout) est mise a jour",
        "vocab_anchor": "seules les lignes de la couche de sortie des tokens de la bonne "
                        "et de la mauvaise reponse sont mises a jour, avec ancrage 0.3",
        "reference": "baselines et correction pleine reprises de mesures_retention.json "
                     "(memes poids, memes fenetres)",
        "memory_guard_go": MEMORY_GUARD_GO,
    }
    existing.setdefault("rss_go_values", []).append(rss_go())
    existing["rss_go_peak"] = max([x for x in existing["rss_go_values"] if x is not None] or [0.0])
    existing["memory_guard_ok"] = bool(existing["rss_go_peak"] < MEMORY_GUARD_GO)
    existing["bank"] = {"n_lessons": bank["n_lessons"], "n_train": bank["n_train"],
                        "n_test": bank["n_test"], "sha256": bank["sha256"]}
    existing["entries"].setdefault(f"s{args.seed}", {}).setdefault(args.mode, {})[f"k{args.lessons}"] = entry
    save_json(out_path, existing)
    r = entry["retention"]
    print(f"[s{args.seed} {args.mode} k{args.lessons}] val_full={r['val_full_bpc']:.6f} "
          f"test40={r['test40_bpc']:.6f} test_large={r['test_large_bpc']:.6f} "
          f"test_ext={r['test_ext_bpc']:.6f} rollback={entry['rollback_bit_exact']} "
          f"RSS={rss_go()} Go", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
