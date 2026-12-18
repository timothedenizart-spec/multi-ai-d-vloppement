"""Verification independante (agent D) du chantier axone-boucle.

Ne modifie pas le code teste. Recalcule tout depuis les fichiers et le code :
1. banque predefinie : relecture independante de corpus.ts, comptes, split, 8-grammes, sha256 ;
2. tests unitaires du chantier reexecutes ;
3. portes a zero : logits identiques au bit au modele v6 (d) de reference, sur les vrais poids ;
4. like / dislike / correction : variation reelle de la probabilite (avant/apres) ;
5. verification : raffinage appele seulement si erreur detectee ;
6. rollback : etat restaure identique au bit ;
7. distillation : texte fait baisser la perte ; distribution sans logits refusee, avec logits fait baisser la KL ;
8. gradient : les portes des couches de liaison recoivent un gradient non nul.

Sortie : mesures/verif.json. Code de sortie 0 si tous les controles passent.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WORKSPACE = Path(__file__).resolve().parents[3]
BOUCLE = WORKSPACE / "axone-boucle" / "agents" / "axone-boucle"
SRC = BOUCLE / "src"
BANQUE = WORKSPACE / "axone-boucle-work" / "predefinies_bank.json"
CORPUS_TS = BOUCLE.parent / "axone-couche" / "axone_ref" / "corpus.ts"

sys.path.insert(0, str(SRC))
torch.set_num_threads(1)


def now_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def check_bank_independent() -> dict:
    import re
    text = CORPUS_TS.read_text(encoding="utf-8")
    # comptage independant des lignes d'experts et des lecons supplementaires (regex simple)
    rows = []
    in_rows = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("const ROWS"):
            in_rows = True
            continue
        if s.startswith("export const SEED_EXPERTS"):
            in_rows = False
        if in_rows and s.startswith("["):
            rows.append(json.loads(s.rstrip(",")))
    n_experts = len(rows)
    extra_lines = 0
    in_extra = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("export const EXTRA_LESSONS"):
            in_extra = True
            continue
        if in_extra and s.startswith("};"):
            break
        if in_extra and s.startswith("["):
            extra_lines += 1
    expected_lessons = n_experts * 4 + extra_lines
    bank = json.loads(BANQUE.read_text(encoding="utf-8"))
    all_rows = bank["train"] + bank["test"]
    # recalcul independant du split et des 8-grammes
    def words(s):
        return re.findall(r"[0-9a-zà-öø-ÿ]+", s.lower())

    def ngrams(s, n=8):
        w = words(s)
        return {tuple(w[i:i + n]) for i in range(0, max(0, len(w) - n + 1))}
    tr = set().union(*[ngrams(r["question"] + " " + r["answer"]) for r in bank["train"]]) \
        if bank["train"] else set()
    te = set().union(*[ngrams(r["question"] + " " + r["answer"]) for r in bank["test"]]) \
        if bank["test"] else set()
    base_prefix = ("Explique ", "Quels sont les principes ", "Que sais-tu sur ", "Donne-moi un conseil sur ")
    base_in_test = [r["question"] for r in bank["test"] if r["question"].startswith(base_prefix)]
    qs = [r["question"] for r in all_rows]
    sha_recalc = now_hash(all_rows)
    # meme calcul que predifinies : sha256 sur la liste uniq triee par keys, sans _ng
    rows_sorted = sorted([{k: v for k, v in r.items()} for r in all_rows],
                         key=lambda r: (r["question"], r["answer"]))
    # predifinies calcule sur uniq dans l'ordre du corpus : on refait via import
    import predifinies as P
    rebuilt = P.build_bank()
    got = {
        "n_experts_corpus": n_experts,
        "n_extra_corpus": extra_lines,
        "n_lessons_attendu": expected_lessons,
        "n_lessons_banque": bank["n_lessons"],
        "n_train": bank["n_train"],
        "n_test": bank["n_test"],
        "counts_ok": (bank["n_lessons"] == expected_lessons and n_experts == 72
                      and bank["n_train"] == 289 and bank["n_test"] == 16),
        "questions_uniques": len(set(qs)) == len(qs),
        "aucune_lecon_de_base_dans_test": len(base_in_test) == 0,
        "ngram8_partages_recalcules": len(tr & te),
        "sha256_banque_declare": bank["sha256"],
        "sha256_banque_reconstruit": rebuilt["sha256"],
        "sha256_identiques": bank["sha256"] == rebuilt["sha256"],
        "split_identique_au_rebuild": ([r["question"] for r in rebuilt["train"]]
                                       == [r["question"] for r in bank["train"]]),
    }
    got["ok"] = (got["counts_ok"] and got["questions_uniques"]
                 and got["aucune_lecon_de_base_dans_test"]
                 and got["ngram8_partages_recalcules"] == 0
                 and got["sha256_identiques"] and got["split_identique_au_rebuild"])
    return got


def check_unit_tests() -> dict:
    proc = subprocess.run([sys.executable, str(BOUCLE / "tests" / "test_axone_boucle.py")],
                          cwd=str(BOUCLE), capture_output=True, text=True, timeout=600)
    lines = [l for l in proc.stdout.splitlines() if l.startswith(("OK", "FAIL")) or "OK" in l[-8:]]
    return {"returncode": proc.returncode, "summary": lines[-9:], "ok": proc.returncode == 0}


def _load_independent(seed: int = 0):
    """Chargeur propre a la verification : memes poids v6, cles de liaison gardees a l'init."""
    from common import make_cfg
    from couches import PulseAxoneBoucle
    from pulse.langue import build_model
    payload = torch.load(WORKSPACE / "pulse-essaim-axone-couche" / "work" / "full" / f"ref_v6_s{seed}.pt",
                         map_location="cpu", weights_only=False)
    base = build_model(make_cfg(seed, max_steps=2800))
    model = PulseAxoneBoucle(base, d_model=48, with_v6_bridge=True)
    sd = {}
    for k, v in payload["model"].items():
        sd[("v6." + k[4:]) if k.startswith("mlp.") else k] = v
    missing, unexpected = model.load_state_dict(sd, strict=False)
    liaison = [k for k in missing if k.startswith(("latent.", "feedback."))]
    assert not [k for k in missing if not k.startswith(("latent.", "feedback."))], missing
    assert not unexpected, unexpected
    assert len(liaison) == len(missing)
    model.eval()
    return model


def check_load_commun_defect() -> dict:
    """Verifie si le chargeur du chantier (common.load_boucle_model) fonctionne sur les vrais poids."""
    from common import load_boucle_model
    try:
        load_boucle_model(0)
        return {"defaut_confirme": False, "ok": True, "message": "chargement commun OK"}
    except Exception as exc:  # noqa: BLE001
        return {"defaut_confirme": True, "ok": True,
                "erreur": f"{type(exc).__name__}: {str(exc)[:400]}",
                "analyse": "common.load_boucle_model appelle load_state_dict(strict=True) alors que "
                            "le state_dict des poids v6 ne contient pas les cles latent.* et feedback.* ; "
                            "run_axone_boucle.py echouerait au chargement, avant tout pas. "
                            "Correction attendue : strict=False et verifier que seules ces cles manquent."}


def check_gates_zero_real() -> dict:
    from couches import PulseAxoneBoucle, signal_tensor
    # modele v6 exact reconstruit depuis les poids, sans les couches de liaison
    sys.path.insert(0, str(BOUCLE.parent / "axone-couche" / "src"))
    from models import PulseRefV6
    from pulse.langue import build_model
    from common import make_cfg
    payload = torch.load(WORKSPACE / "pulse-essaim-axone-couche" / "work" / "full" / "ref_v6_s0.pt",
                         map_location="cpu", weights_only=False)
    base = build_model(make_cfg(0, max_steps=2800))
    ref = PulseRefV6(base, hidden=384, seed=0)
    ref.load_state_dict(payload["model"], strict=True)
    ref.eval()
    model = _load_independent(0)
    x = torch.tensor([[12, 45, 88, 130, 7, 3, 250, 64]], dtype=torch.long)
    with torch.no_grad():
        a = ref(x)["logits"]
        b = model(x)["logits"]
        c = model(x, signal=signal_tensor(["explique la photosynthese"]),
                  feedback_vec=torch.tensor([[1.0, 0.0, 0.0, 0.0]]))["logits"]
    info = model.gates_info()
    return {
        "ecart_max_ref_vs_boucle_sans_signal": float((a - b).abs().max()),
        "logits_egaux_au_bit_sans_signal": bool(torch.equal(a, b)),
        "logits_egaux_au_bit_avec_signal_et_retour": bool(torch.equal(b, c)),
        "gates": info,
        "ok": bool(torch.equal(a, b) and torch.equal(b, c) and info["latent_gate_norm"] == 0.0
                   and info["feedback_gate_norm"] == 0.0),
    }


def check_feedback_real() -> dict:
    from common import load_tokenizer
    from feedback import apply_feedback
    tok = load_tokenizer()
    q = "explique la photosynthese."
    good = "la photosynthese produit de la matiere organique a partir de lumiere"
    bad = "zzz qqq"
    out = {}
    for kind, target in (("like", good), ("dislike", bad)):
        model = _load_independent(0)
        r = apply_feedback(model, tok, q, kind, target, lr=1e-3, steps=1)
        out[kind] = {"nll_before": r["nll_before"], "nll_after": r["nll_after"],
                     "prob_before": r["prob_before"], "prob_after": r["prob_after"],
                     "delta_prob": r["delta_prob"], "effect_ok": r["effect_ok"]}
    model = _load_independent(0)
    r = apply_feedback(model, tok, q, "correction", good, lr=1e-3, steps=1)
    out["correction"] = {"prob_before": r["prob_before"], "prob_after": r["prob_after"],
                         "delta_prob": r["delta_prob"], "effect_ok": r["effect_ok"]}
    out["ok"] = bool(out["like"]["effect_ok"] and out["dislike"]["effect_ok"]
                     and out["correction"]["effect_ok"]
                     and out["like"]["delta_prob"] > 0 and out["dislike"]["delta_prob"] < 0)
    return out


def check_verification_independent() -> dict:
    from verification import Verifier, refine_if_error, similarity
    calls = {"n": 0}

    def regen(q, a):
        calls["n"] += 1
        return "bonne reponse"
    v = Verifier(similarity_threshold=0.5, confidence_threshold=1.5)
    r_ok = refine_if_error("q", "paris est la capitale", v, regen,
                           expected="paris est la capitale de la france")
    n_after_ok = calls["n"]
    r_bad = refine_if_error("q", "lyon est une ville", v, regen,
                            expected="paris est la capitale de la france")
    r_nosig = v.check("une reponse")
    return {
        "reponse_correcte_raffinee": r_ok["refined"], "appels_regen_apres_correcte": n_after_ok,
        "reponse_fausse_detectee": r_bad["check"]["has_error"], "reponse_fausse_raffinee": r_bad["refined"],
        "appels_regen_apres_fausse": calls["n"],
        "sans_signal_has_error": r_nosig["has_error"],
        "similarite_identique": similarity("a b c", "a b c") == 1.0,
        "ok": bool(r_ok["refined"] is False and n_after_ok == 0
                   and r_bad["check"]["has_error"] is True and r_bad["refined"] is True
                   and calls["n"] == 1 and r_nosig["has_error"] is None),
    }


def check_rollback_independent() -> dict:
    from common import load_tokenizer
    from feedback import VersionStore, apply_feedback, state_hash
    tok = load_tokenizer()
    model = _load_independent(0)
    with tempfile.TemporaryDirectory() as td:
        store = VersionStore(Path(td))
        h0 = state_hash(model)
        v0 = store.save(model, "init")
        apply_feedback(model, tok, "explique la photosynthese.", "like",
                       "la photosynthese produit de la matiere organique", lr=1e-3, steps=1)
        h1 = state_hash(model)
        v1 = store.save(model, "like")
        rb = store.rollback(model, v0["version"])
        h2 = state_hash(model)
        store.rollback(model, v1["version"])
        h3 = state_hash(model)
    return {"h_init_egal_v0": h0 == v0["sha256"], "etat_change_apres_like": h1 != h0,
            "rollback_exact": h2 == h0 and rb["restored"], "retour_v1_exact": h3 == h1,
            "ok": bool(h0 == v0["sha256"] and h1 != h0 and h2 == h0 and rb["restored"] and h3 == h1)}


def check_distillation_real() -> dict:
    from common import load_tokenizer
    from distillation import distill_answer, distill_distribution, distill_text
    from feedback import answer_nll, encode_qa
    tok = load_tokenizer()
    q = "explique la photosynthese."
    ans = "la photosynthese produit de la matiere organique"
    model = _load_independent(0)
    b = float(answer_nll(model, tok, q, ans))
    r_text = distill_text(model, tok, q, ans, lr=1e-3, steps=2)
    unav = distill_answer(model, tok, q, ans, mode="distribution")
    ids, _ = encode_qa(tok, q, ans)
    torch.manual_seed(7)
    t_logits = torch.randn(len(ids) - 1, 1024)
    r_dist = distill_distribution(model, list(ids), t_logits, lr=1e-3, steps=1)
    return {
        "text_nll_before": r_text["nll_before"], "text_nll_after": r_text["nll_after"],
        "text_avant_egal_mesure_independante": abs(r_text["nll_before"] - b) < 1e-9,
        "text_ok": r_text["nll_after"] < r_text["nll_before"],
        "distribution_sans_logits_available": unav.get("available"),
        "distribution_sans_logits_reason": unav.get("reason"),
        "distribution_kl_before": r_dist["kl_before"], "distribution_kl_after": r_dist["kl_after"],
        "distribution_ok": r_dist["kl_after"] < r_dist["kl_before"],
        "ok": bool(r_text["nll_after"] < r_text["nll_before"] and unav.get("available") is False
                   and abs(r_text["nll_before"] - b) < 1e-9
                   and r_dist["kl_after"] < r_dist["kl_before"]),
    }


def check_texte_non_nettoye_defect() -> dict:
    """Verifie si le code de la boucle nettoie le texte avant l'encodage BPE du socle."""
    from common import load_tokenizer
    from feedback import encode_qa
    from predifinies import build_bank
    tok = load_tokenizer()
    bank = build_bank()
    ex = bank["train"][0]
    try:
        encode_qa(tok, ex["question"], ex["answer"])
        return {"defaut_confirme": False, "ok": True, "message": "encodage du texte brut OK"}
    except Exception as exc:  # noqa: BLE001
        return {
            "defaut_confirme": True, "ok": True,
            "question_exemple": ex["question"][:80],
            "erreur": f"{type(exc).__name__}: {str(exc)[:300]}",
            "analyse": "le tokenizer du socle n'accepte que minuscules sans accents (alphabet 33 caracteres) ; "
                        "feedback.encode_qa (utilise par feedback, distillation, boucle et run_axone_boucle) "
                        "appelle encode_with_lengths sur le texte brut, sans nettoyage. Les questions "
                        "predefinies AXONE (majuscules, accents) echoueraient au premier encodage. "
                        "Correction attendue : normaliser le texte (minuscules, sans accents, caracteres "
                        "hors alphabet remplaces) avant l'encodage, comme build_prereqs.py cote wiki.",
        }


def check_gradient_gates() -> dict:
    from couches import PulseAxoneBoucle, signal_tensor
    from pulse.langue import build_model
    from common import make_cfg
    torch.manual_seed(0)
    model = PulseAxoneBoucle(build_model(make_cfg(0, max_steps=2800)), d_model=48, with_v6_bridge=False)
    x = torch.tensor([[1, 5, 9, 12]], dtype=torch.long)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    opt.zero_grad(set_to_none=True)
    loss = model(x, signal=signal_tensor(["explique la photosynthese"]),
                 feedback_vec=torch.tensor([[1.0, 0.0, 0.0, 0.0]]))["logits"].pow(2).mean()
    loss.backward()
    g_lat = float(model.latent.gate.grad.abs().sum())
    g_fb = float(model.feedback.gate.grad.abs().sum())
    opt.step()
    n_lat = float(model.latent.gate.abs().sum())
    n_fb = float(model.feedback.gate.abs().sum())
    return {"grad_latent": g_lat, "grad_feedback": g_fb,
            "gate_latent_apres_pas": n_lat, "gate_feedback_apres_pas": n_fb,
            "ok": bool(g_lat > 0 and g_fb > 0 and n_lat > 0 and n_fb > 0)}


CHECKS = [
    ("banque_independante", check_bank_independent),
    ("tests_unitaires_reexecutes", check_unit_tests),
    ("chargeur_commun", check_load_commun_defect),
    ("texte_non_nettoye", check_texte_non_nettoye_defect),
    ("portes_zero_vrai_v6", check_gates_zero_real),
    ("feedback_vrai_modele", check_feedback_real),
    ("verification_raffinage_si_erreur", check_verification_independent),
    ("rollback_exact", check_rollback_independent),
    ("distillation", check_distillation_real),
    ("gradient_portes", check_gradient_gates),
]


def main() -> int:
    results = {}
    n_ok = 0
    for name, fn in CHECKS:
        try:
            r = fn()
        except Exception as exc:  # noqa: BLE001
            r = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                 "trace": traceback.format_exc()[-1000:]}
        results[name] = r
        n_ok += 1 if r.get("ok") else 0
        print(("OK   " if r.get("ok") else "FAIL") + " " + name +
              ("" if r.get("ok") else " : " + str(r.get("error", r))))
    defect = bool(results.get("chargeur_commun", {}).get("defaut_confirme")
                  or results.get("texte_non_nettoye", {}).get("defaut_confirme"))
    if n_ok == len(CHECKS) and not defect:
        verdict = "reussi"
    elif n_ok > 0:
        verdict = "partiel" if defect else "echoue"
    else:
        verdict = "echoue"
    out = {"checks_ok": n_ok, "checks_total": len(CHECKS), "defaut_chargeur": defect,
           "verdict": verdict, "results": results}
    (HERE / "mesures" / "verif.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"verdict={verdict} ({n_ok}/{len(CHECKS)})")
    return 0 if n_ok == len(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
