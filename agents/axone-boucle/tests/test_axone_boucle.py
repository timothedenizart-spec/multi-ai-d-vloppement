"""Tests unitaires de la boucle AXONE (sans reseau, calcul leger, jouets ~605k params).

Commande : cd agents/axone-boucle && python tests/test_axone_boucle.py
Ecrit mesures/tests.json.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boucle import bank_loss, generate_greedy, run_boucle  # noqa: E402
from common import load_tokenizer, make_cfg  # noqa: E402
from couches import (AxoneLatentAdapter, ExpertRouter, FeedbackInjector,  # noqa: E402
                     PulseAxoneBoucle, signal_tensor)
from distillation import distill_answer, distill_distribution, distill_text  # noqa: E402
from feedback import (VersionStore, answer_nll, apply_feedback, capture_anchor_state,  # noqa: E402
                      state_hash)
from predifinies import build_bank  # noqa: E402
from verification import Verifier, evaluate_verifier, refine_if_error, similarity  # noqa: E402
from pulse.langue import build_model  # noqa: E402


class ToyTok:
    """Tokenizer jouet deterministe (ids 0..1023)."""
    eos_id = 0

    def encode_with_lengths(self, text: str):
        ids = [1 + (ord(c) % 1023) for c in text][:64] or [1]
        return ids, [1] * len(ids)

    def decode(self, ids):
        return "reponse generee"


def tiny_model(with_bridge: bool = True):
    torch.manual_seed(0)
    base = build_model(make_cfg(0, max_steps=2800))
    return PulseAxoneBoucle(base, d_model=48, with_v6_bridge=with_bridge)


def test_predefinies_bank():
    bank = build_bank()
    assert bank["n_experts"] == 72, bank["n_experts"]
    assert bank["n_lessons"] == 305, bank["n_lessons"]
    assert bank["n_train"] + bank["n_test"] == bank["n_lessons"]
    assert bank["n_test"] > 0 and bank["n_train"] > bank["n_test"]
    assert bank["leak"]["shared"] == 0
    assert bank["leak"]["n"] == 8
    assert len({r["question"] for r in bank["train"] + bank["test"]}) == bank["n_lessons"]
    assert len(bank["sha256"]) == 64


def test_router():
    r = ExpertRouter()
    out = r.route("Explique la photosynthese.")
    assert out["selected"] is not None and len(out["top"]) == 3
    assert out["score"] is not None


def test_gates_zero_bitexact():
    model = tiny_model()
    x = torch.tensor([[1, 5, 9, 12]], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        a = model(x)["logits"]
        b = model(x, signal=signal_tensor(["bonjour le monde"]),
                  feedback_vec=torch.ones(1, 4))["logits"]
    assert torch.equal(a, b), (a - b).abs().max()
    info = model.gates_info()
    assert info["latent_gate_norm"] == 0.0 and info["feedback_gate_norm"] == 0.0
    c = model.liaison_params()
    assert c["adapter"] > 0 and c["feedback"] > 0


def test_gates_trainable():
    model = tiny_model(with_bridge=False)
    x = torch.tensor([[1, 5, 9, 12]], dtype=torch.long)
    sig = signal_tensor(["explique la photosynthese"])
    fb = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    opt.zero_grad(set_to_none=True)
    loss = model(x, signal=sig, feedback_vec=fb)["logits"].pow(2).mean()
    loss.backward()
    g_lat = model.latent.gate.grad.abs().sum().item()
    g_fb = model.feedback.gate.grad.abs().sum().item()
    assert g_lat > 0 and g_fb > 0, (g_lat, g_fb)
    opt.step()
    assert model.latent.gate.abs().sum() > 0 and model.feedback.gate.abs().sum() > 0


def test_feedback_and_versions():
    tok = ToyTok()
    model = tiny_model(with_bridge=False)
    q, good, bad = "question test", "le chat dort", "xyz abc"
    r_like = apply_feedback(model, tok, q, "like", good, lr=5e-3, steps=3)
    assert r_like["effect_ok"] and r_like["prob_after"] > r_like["prob_before"], r_like
    r_dis = apply_feedback(model, tok, q, "dislike", bad, lr=5e-3, steps=3)
    assert r_dis["prob_after"] < r_dis["prob_before"], r_dis
    r_cor = apply_feedback(model, tok, q, "correction", good, lr=5e-3, steps=2)
    assert r_cor["prob_after"] > r_cor["prob_before"], r_cor
    with tempfile.TemporaryDirectory() as td:
        store = VersionStore(Path(td))
        v0 = store.save(model, "init")
        h0 = state_hash(model)
        r2 = apply_feedback(model, tok, q, "like", good, lr=5e-3, steps=1)
        v1 = store.save(model, "like")
        assert v1["sha256"] != v0["sha256"]
        rb = store.rollback(model, v0["version"])
        assert rb["restored"] and state_hash(model) == h0
        assert len(store.list()) == 2
        assert r2["kind"] == "like"


def test_correction_contrastive_deux_effets():
    """Correction humaine avec mauvaise reponse : bonne monte ET mauvaise baisse."""
    tok = ToyTok()
    model = tiny_model(with_bridge=False)
    q, good, bad = "question test", "le chat dort", "xyz abc"
    r = apply_feedback(model, tok, q, "correction", good, lr=5e-3, steps=2,
                       wrong_answer=bad)
    assert r["effect_ok"] and r["prob_after"] > r["prob_before"], r
    assert r["wrong_decreased"] and r["wrong_prob_after"] < r["wrong_prob_before"], r
    # sans wrong_answer : comportement precedent inchange (pas de cle wrong_decreased)
    model2 = tiny_model(with_bridge=False)
    r2 = apply_feedback(model2, tok, q, "correction", good, lr=5e-3, steps=2)
    assert r2["effect_ok"] and "wrong_decreased" not in r2


def test_ancrage_ancre_figee():
    """anchor_to='original' garde la meme ancre sur toute une serie de lecons."""
    tok = ToyTok()
    model = tiny_model(with_bridge=False)
    q, good, bad = "question test", "le chat dort", "xyz abc"
    anchor = capture_anchor_state(model)
    h_anchor = {k: state_hash_tensor(v) for k, v in anchor.items()}
    h0 = state_hash(model)
    r0 = apply_feedback(model, tok, q, "correction", good, lr=5e-3, steps=1,
                        wrong_answer=bad, anchor_alpha=0.3,
                        anchor_to="original", anchor_state=anchor)
    assert r0["effect_ok"], r0
    for _ in range(2):
        r = apply_feedback(model, tok, q, "correction", good, lr=5e-3, steps=1,
                           wrong_answer=bad, anchor_alpha=0.3,
                           anchor_to="original", anchor_state=anchor)
        assert r["steps"] == 1
    # l'ancre n'a pas bouge : elle reste egale aux poids d'origine
    assert {k: state_hash_tensor(v) for k, v in anchor.items()} == h_anchor
    assert h_anchor != {k: state_hash_tensor(v) for k, v in model.named_parameters()}
    # avec ancre figee a alpha=1, le modele revient exactement aux poids d'origine
    model2 = tiny_model(with_bridge=False)
    anchor2 = capture_anchor_state(model2)
    apply_feedback(model2, tok, q, "correction", good, lr=5e-3, steps=1,
                   wrong_answer=bad, anchor_alpha=1.0,
                   anchor_to="original", anchor_state=anchor2)
    assert all(torch.equal(dict(model2.named_parameters())[k], v)
               for k, v in anchor2.items())
    # sans anchor_state : erreur explicite (pas de recapture silencieuse)
    model3 = tiny_model(with_bridge=False)
    try:
        apply_feedback(model3, tok, q, "correction", good, lr=5e-3, steps=1,
                       anchor_alpha=0.3, anchor_to="original")
        raise AssertionError("anchor_to='original' sans anchor_state doit echouer")
    except ValueError:
        pass
    # comportement historique inchange : ancre recapturee a chaque appel
    r_hist = apply_feedback(model3, tok, q, "correction", good, lr=5e-3, steps=1,
                            anchor_alpha=0.3)
    assert r_hist["effect_ok"]
    assert state_hash(model3) != h0


def state_hash_tensor(t: torch.Tensor) -> str:
    import hashlib
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def test_distillation():
    tok = ToyTok()
    model = tiny_model(with_bridge=False)
    q, ans = "question distillation", "reponse enseignant"
    before = float(answer_nll(model, tok, q, ans))
    r = distill_text(model, tok, q, ans, lr=5e-3, steps=4)
    assert r["nll_after"] < r["nll_before"] and r["nll_before"] == before, r
    # distribution : enseignant jouet (logits alignes sur les cibles)
    ids, _ = tok.encode_with_lengths(q + " " + ans)
    torch.manual_seed(1)
    t_logits = torch.randn(len(ids) - 1, 1024)
    r2 = distill_distribution(model, list(ids), t_logits, lr=5e-3, steps=4)
    assert r2["kl_after"] < r2["kl_before"], r2
    unav = distill_answer(model, tok, q, ans, mode="distribution")
    assert unav["available"] is False and "AXONE" in unav["reason"]
    r3 = distill_answer(model, tok, q, ans, mode="text", lr=5e-3, steps=1)
    assert r3["mode"] == "text"


def test_verification():
    assert similarity("le chat dort", "le chat dort") == 1.0
    assert similarity("le chat dort", "xyz abc") == 0.0
    v = Verifier(similarity_threshold=0.5, confidence_threshold=1.5)
    c_ok = v.check("Paris est la capitale", expected="Paris est la capitale de la France")
    assert c_ok["has_error"] is False, c_ok
    c_bad = v.check("Lyon est une ville", expected="Paris est la capitale de la France")
    assert c_bad["has_error"] is True, c_bad
    calls = {"n": 0}

    def regen(q, a):
        calls["n"] += 1
        return "reponse corrigee"
    r_ok = refine_if_error("q", "Paris est la capitale", v, regen,
                           expected="Paris est la capitale de la France")
    assert r_ok["refined"] is False and calls["n"] == 0
    r_bad = refine_if_error("q", "Lyon est une ville", v, regen,
                            expected="Paris est la capitale de la France")
    assert r_bad["refined"] is True and calls["n"] == 1 and r_bad["final"] == "reponse corrigee"
    assert v.check("texte", model_conf=0.2)["has_error"] is False
    assert v.check("texte", model_conf=2.0)["has_error"] is True
    assert v.check("texte")["has_error"] is None
    ev = evaluate_verifier([{"has_error": True, "really_wrong": True},
                            {"has_error": False, "really_wrong": True},
                            {"has_error": True, "really_wrong": False},
                            {"has_error": False, "really_wrong": False}])
    assert ev["detected"] == 1 and ev["missed"] == 1 and ev["false_alarms"] == 1, ev


def test_boucle_complete():
    tok = ToyTok()
    model = tiny_model(with_bridge=False)
    rows = [{"question": "question un", "answer": "reponse un"},
            {"question": "question deux", "answer": "reponse deux"}]
    with tempfile.TemporaryDirectory() as td:
        store = VersionStore(Path(td) / "versions")
        jp = Path(td) / "journal.jsonl"
        rec = run_boucle(model, tok, store, "question un", expected="reponse un", feedback="like",
                         verifier=Verifier(), lr=5e-3, steps=2, max_new_tokens=4,
                         eval_rows=rows, journal_path=jp)
        assert rec["feedback"]["kind"] == "like"
        assert "prob_before" in rec["feedback"] and "prob_after" in rec["feedback"]
        assert rec["refined"] in (True, False)
        assert rec["version_after"]["sha256"] != rec["version_before"]["sha256"]
        assert "eval_before" in rec and "eval_after" in rec
        assert jp.exists() and len(jp.read_text(encoding="utf-8").splitlines()) == 1
        # correction humaine : entrainable, versionnee, rollback possible
        before_v = rec["version_after"]
        rec2 = run_boucle(model, tok, store, "question deux", expected="reponse deux", correction="bonne reponse",
                          verifier=Verifier(), lr=5e-3, steps=2, max_new_tokens=4)
        assert rec2["feedback"]["kind"] == "correction"
        assert rec2["feedback"]["prob_after"] > rec2["feedback"]["prob_before"]
        assert rec2["version_after"]["sha256"] != rec2["version_before"]["sha256"]
        store.rollback(model, before_v["version"])
        assert state_hash(model) == before_v["sha256"]
    assert bank_loss(model, tok, rows)["n"] == 2
    assert isinstance(generate_greedy(model, tok, "q", max_new_tokens=2), str)


def test_chargement_vrai_v6():
    from common import AXONE_WORK, load_boucle_model
    import run_axone_boucle  # noqa: F401  (le module d'entree doit s'importer)
    w = AXONE_WORK / "full" / "ref_v6_s0.pt"
    if not w.exists():
        return  # poids non presents dans un clone nu : rien a charger
    model = load_boucle_model(0)
    kept = getattr(model, "liaison_keys_kept_at_init", [])
    assert kept and all(k.startswith(("latent.", "feedback.")) for k in kept), kept
    info = model.gates_info()
    assert info["latent_gate_norm"] == 0.0 and info["feedback_gate_norm"] == 0.0
    x = torch.tensor([[12, 45, 88, 130, 7, 3, 250, 64]], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        logits = model(x)["logits"]
    assert logits.shape == (1, x.shape[1], 1024)
    assert torch.isfinite(logits).all()


def test_sanitize_et_encodage_reel():
    from common import encode_socle, sanitize_for_socle
    from feedback import encode_qa
    assert sanitize_for_socle("Explique la conversation.") == "explique la conversation."
    assert sanitize_for_socle("Quels sont les principes de l'été ?") == "quels sont les principes de l'ete ?"
    assert sanitize_for_socle("Réponse accentuée : cœur, naïve, à côté.") == "reponse accentuee coeur, naive, a cote."
    tok = load_tokenizer()
    rows = [
        ("Explique la conversation.", "la conversation commence par ecouter."),
        ("Quels sont les principes de la cuisine ?", "la cuisine repose sur le sel, l'acidite et la cuisson."),
        ("Réponse accentuée : été, cœur, naïve.", "l'été est une saison chaude."),
    ]
    for q, a in rows:
        ids, start = encode_qa(tok, q, a)
        assert 0 < start < len(ids), (q, start, len(ids))
    ids, _ = encode_socle(tok, "Été à côté : œuvre, déjà.")
    assert len(ids) > 0


TESTS = [test_predefinies_bank, test_router, test_gates_zero_bitexact, test_gates_trainable,
         test_feedback_and_versions, test_correction_contrastive_deux_effets,
         test_ancrage_ancre_figee, test_distillation, test_verification, test_boucle_complete,
         test_chargement_vrai_v6, test_sanitize_et_encodage_reel]


def main() -> int:
    results = []
    ok = 0
    for fn in TESTS:
        try:
            fn()
            results.append({"test": fn.__name__, "ok": True})
            ok += 1
        except Exception as exc:  # noqa: BLE001
            import traceback
            results.append({"test": fn.__name__, "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "trace": traceback.format_exc()[-800:]})
    out = ROOT / "mesures" / "tests.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results, "ok": ok, "total": len(TESTS)}, indent=1),
                   encoding="utf-8")
    for r in results:
        print(("OK  " if r["ok"] else "FAIL") + " " + r["test"] +
              ("" if r["ok"] else " : " + r["error"]))
        if not r["ok"]:
            print(r.get("trace", ""))
    print(f"{ok}/{len(TESTS)} OK")
    return 0 if ok == len(TESTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
