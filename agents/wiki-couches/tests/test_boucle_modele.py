"""Tests sans reseau et sans calcul lourd de la boucle ou le modele choisit la page.

Commande : cd agents/wiki-couches && python tests/test_boucle_modele.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import boucle_modele  # noqa: E402
from ignorance import IgnoranceConfig, IgnoranceGate  # noqa: E402


class TinyLM(nn.Module):
    """Petit modele jouet qui renvoie {"logits"}."""

    def __init__(self, vocab: int = 12, d: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        return {"logits": self.head(self.emb(x))}


class FixedModel(nn.Module):
    """Modele qui aime le jeton 2 (logit 12) et deteste les autres."""

    def forward(self, x):
        b, t = x.shape
        logits = torch.zeros(b, t, 8)
        logits[..., 2] = 12.0
        return {"logits": logits}

    def train(self, mode=True):
        return self


class FakeTok:
    """Encode un texte : commence par 'a' -> jeton 2, par 'b' -> jeton 5."""

    eos_id = -1

    def encode_with_lengths(self, text: str):
        if text[:1].lower() == "a":
            ids = [2] * 12
        elif text[:1].lower() == "b":
            ids = [5] * 12
        else:
            ids = [1] * 12
        return ids, [1.0] * len(ids)

    def decode(self, pieces):
        return "reponse " + str(list(pieces)[:3])


class FakeClient:
    def __init__(self, bank: dict, titles: list[str]):
        self.bank = bank
        self.titles = titles

    def search(self, query: str, limit: int = 5):
        return {"url": "fake", "from_cache": True, "query": query,
                "results": [{"title": t} for t in self.titles[:limit]]}

    def summary(self, title: str):
        text = self.bank.get(title, "")
        return {"title": title, "text": text, "url": f"fake/{title}",
                "fetched_at": "2026-12-20T00:00:00", "from_cache": True,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "chars": len(text)}


class FakeData:
    def __init__(self):
        n = 129 * 2
        ids = (torch.arange(n) % 10) + 1
        self.val_ids = ids
        self.val_lens = torch.ones(n)


BENCHES = {"test40": [{"text": "A texte"}], "test_large": [{"text": "A texte"}],
           "test_ext": [{"text": "A texte"}]}


def test_perte_seule_choisit_la_page_la_moins_perdue():
    model = FixedModel()
    tok = FakeTok()
    bank = {"B page": "B texte long", "A page": "A texte long"}
    client = FakeClient(bank, ["B page", "A page"])
    sel = boucle_modele.classer_pages_modele(model, tok, "question", [{"title": "B page"},
                                                                      {"title": "A page"}],
                                             client, set(), 128, "perte")
    assert sel["selected"] == "A page", sel
    assert sel["classement_perte_seule"][0] == "A page"
    assert sel["classement"][0]["perte_modele"] < sel["classement"][1]["perte_modele"]
    assert "raison" in sel and sel["raison"]


def test_score_combine_compte_la_correspondance():
    """La perte seule choisit B ; le score combine choisit A qui repond a la question."""
    model = FixedModel()
    tok = FakeTok()
    bank = {"Autre page": "a texte long", "Alpha beta": "b texte long"}
    client = FakeClient(bank, ["Autre page", "Alpha beta"])
    hits = [{"title": "Autre page"}, {"title": "Alpha beta"}]
    sel_perte = boucle_modele.classer_pages_modele(model, tok, "alpha beta", hits, client,
                                                   set(), 128, "perte")
    sel_comb = boucle_modele.classer_pages_modele(model, tok, "alpha beta", hits, client,
                                                  set(), 128, "combine")
    assert sel_perte["selected"] == "Autre page", sel_perte
    assert sel_comb["selected"] == "Alpha beta", sel_comb
    assert sel_comb["classement_combine"][0] == "Alpha beta"
    assert sel_comb["classement_perte_seule"][0] == "Autre page"
    row = sel_comb["classement"][0]
    assert row["correspondance"] == 1.0
    assert row["titre_hits"] == ["alpha", "beta"]
    assert abs(row["score_combine"] - (1.0 - 0.05 * row["perte_modele"])) < 1e-5


def test_classement_exclut_deja_vues():
    model = FixedModel()
    tok = FakeTok()
    bank = {"A page": "A texte long", "B page": "B texte long"}
    client = FakeClient(bank, ["A page", "B page"])
    sel = boucle_modele.classer_pages_modele(model, tok, "q", [{"title": "A page"},
                                                               {"title": "B page"}],
                                             client, {"a page"}, 128, "combine")
    assert sel["selected"] == "B page", sel
    skipped = [r for r in sel["classement"] if r.get("skipped") == "deja_vue"]
    assert len(skipped) == 1 and skipped[0]["title"] == "A page"


def test_boucle_complete_et_rollback():
    torch.manual_seed(0)
    model = TinyLM()
    tok = FakeTok()
    titles = ["Page 1", "Page 2", "Page 3", "Page 4", "Page 5"]
    bank = {t: "A " + ("texte " * 6) for t in titles}
    client = FakeClient(bank, titles)
    gate = IgnoranceGate(IgnoranceConfig(threshold=0.0))  # force search
    cfg = {"pages_target": 5, "epochs_per_page": 3, "lr": 1e-2, "seq_len": 128,
           "search_limit": 5, "lang": "fr", "max_new_tokens": 4, "threshold": 0.0,
           "score": "combine", "guard_plan_bytes": 2_000_000_000}
    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td)
        res = boucle_modele.run_boucle("question", model, gate, client, cfg, run_dir,
                                       seed=0, tok=tok, data=FakeData(), benches=BENCHES)
        assert res["status"] == "completed", res
        pages = [p for p in res["pages"] if "title" in p]
        assert len(pages) == 5, pages
        assert len({p["title"] for p in pages}) == 5
        for p in pages:
            assert p["classement"] and p["raison_choix"]
            assert "classement_perte_seule" in p and "classement_combine" in p
            assert p["passages"] >= 1 and p["epochs"] == 3
            assert "val_bpc_full" in p["retention_apres"]
            assert "test_ext_bpc" in p["retention_apres"]
            assert p["loss_before"] is not None and p["loss_after"] is not None
        assert res["rollback"]["ok"] is True
        assert res["final"]["text"]
        # fichiers de garde memoire
        plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
        assert plan["guard_bytes"] == 2_000_000_000
        assert plan["guard_info"]["source"] == "plan"
        summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summ["guard_bytes"] == 2_000_000_000
        rows = [json.loads(x) for x in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if x]
        page_rows = [r for r in rows if str(r.get("stage_id", "")).startswith("page_")]
        assert len(page_rows) == 5
        assert all(r["guard_bytes"] == 2_000_000_000 and r["killed_by_guard"] is False for r in page_rows)
        # un resultat final n'est jamais rejoue
        res2 = boucle_modele.run_boucle("question", model, gate, client, cfg, run_dir,
                                        seed=0, tok=tok, data=FakeData(), benches={})
        assert res2["total_seconds"] == res["total_seconds"]


def test_garde_dynamique_formule():
    info = boucle_modele.resolve_guard(None)
    total, avail = info["system_total_bytes"], info["system_available_bytes"]
    expected = max(boucle_modele.MIN_GUARD_BYTES,
                   min(total - boucle_modele.OS_RESERVE_BYTES,
                       avail - boucle_modele.SAFETY_MARGIN_BYTES,
                       boucle_modele.FALLBACK_CEILING_BYTES))
    assert info["dynamic_bytes"] == expected
    assert info["effective_bytes"] == expected and info["source"] == "dynamic"
    brid = boucle_modele.resolve_guard(2_000_000_000)
    assert brid["effective_bytes"] == 2_000_000_000 and brid["source"] == "plan"
    haut = boucle_modele.resolve_guard(50_000_000_000)
    assert haut["effective_bytes"] == haut["dynamic_bytes"] and haut["source"] == "dynamic"
    assert haut["capped_by_plan"] is False


def test_garde_memoire_bloque():
    torch.manual_seed(0)
    model = TinyLM()
    tok = FakeTok()
    client = FakeClient({"Page 1": "A texte long"}, ["Page 1"])
    gate = IgnoranceGate(IgnoranceConfig(threshold=0.0))
    cfg = {"pages_target": 5, "epochs_per_page": 1, "lr": 1e-2, "seq_len": 128,
           "search_limit": 5, "lang": "fr", "max_new_tokens": 4, "threshold": 0.0,
           "score": "combine", "guard_plan_bytes": 1}
    with tempfile.TemporaryDirectory() as td:
        res = boucle_modele.run_boucle("question", model, gate, client, cfg, Path(td),
                                       seed=0, tok=tok, data=FakeData(), benches=BENCHES)
        assert res["status"] == "blocked_memoire", res
        assert "RSS" in res["error"]


def test_heavy_active_ignore_soi_meme():
    assert boucle_modele.heavy_active() == []


def _regle(question, bank, titles):
    return boucle_modele.classer_pages_modele(FixedModel(), FakeTok(), question,
                                              [{"title": t} for t in titles],
                                              FakeClient(bank, titles), set(), 128, "regle")


def test_porte_q001_garde_capitale_de_la_france():
    bank = {"Capitale de la France": "a capitale france.",
            "Liste des pays ayant plusieurs capitales": "a capitales pays."}
    titles = ["Liste des pays ayant plusieurs capitales", "Capitale de la France"]
    sel = _regle("quelle est la capitale de la france ?", bank, titles)
    assert sel["entite_cle"] == "france"
    assert sel["selected"] == "Capitale de la France", sel
    assert any(e["title"] == "Liste des pays ayant plusieurs capitales" for e in sel["elimines"])


def test_porte_q002_paris_devant_niger():
    bank = {"Niger (fleuve)": "a traverse fleuve en afrique.",
            "Paris": "a paris est une ville."}
    titles = ["Niger (fleuve)", "Paris"]
    sel = _regle("quel fleuve traverse paris ?", bank, titles)
    assert sel["entite_cle"] == "paris"
    assert sel["selected"] == "Paris", sel
    assert sel["classement_regle"] == ["Paris"]
    assert [e["title"] for e in sel["elimines"]] == ["Niger (fleuve)"]


def test_porte_q004_ocean_pacifique_devant_rev_ocean():
    bank = {"REV Ocean": "a organisation ocean.",
            "Océan Pacifique": "a grand ocean du monde."}
    titles = ["REV Ocean", "Océan Pacifique"]
    sel = _regle("quel est le plus grand ocean du monde ?", bank, titles)
    assert sel["entite_cle"] == "ocean"
    assert sel["selected"] == "Océan Pacifique", sel
    assert [e["title"] for e in sel["elimines"]] == ["REV Ocean"]


def test_porte_q005_joconde_departagee_par_la_perte():
    bank = {"La Joconde (copie du musée du Prado)": "b copie joconde peint.",
            "La Joconde": "a joconde peint."}
    titles = ["La Joconde (copie du musée du Prado)", "La Joconde"]
    sel = _regle("qui a peint la joconde ?", bank, titles)
    assert sel["entite_cle"] == "joconde"
    assert sel["selected"] == "La Joconde", sel
    assert sel["classement_regle"][0] == "La Joconde"
    r = next(x for x in sel["classement"] if x["title"] == "La Joconde")
    rc = next(x for x in sel["classement"] if x["title"] == "La Joconde (copie du musée du Prado)")
    assert r["correspondance"] == rc["correspondance"] == 1.0
    assert r["perte_modele"] < rc["perte_modele"]


def test_trois_classements_journalises():
    bank = {"B page": "B texte long", "A page": "A texte long"}
    titles = ["B page", "A page"]
    sel = _regle("question question", bank, titles)
    for k in ("classement_perte_seule", "classement_combine", "classement_regle"):
        assert k in sel, k
    # aucun mot utile dans la question -> pas de porte, repli explicite
    assert sel["repli_sans_porte"] is True


def test_aucune_reponse_attendue_dans_le_code():
    src = (ROOT / "src" / "boucle_modele.py").read_text(encoding="utf-8").lower()
    assert "expected" not in src
    assert "reponse_attendue" not in src


TESTS = [test_perte_seule_choisit_la_page_la_moins_perdue,
         test_score_combine_compte_la_correspondance,
         test_classement_exclut_deja_vues, test_boucle_complete_et_rollback,
         test_garde_dynamique_formule, test_garde_memoire_bloque,
         test_heavy_active_ignore_soi_meme,
         test_porte_q001_garde_capitale_de_la_france,
         test_porte_q002_paris_devant_niger,
         test_porte_q004_ocean_pacifique_devant_rev_ocean,
         test_porte_q005_joconde_departagee_par_la_perte,
         test_trois_classements_journalises,
         test_aucune_reponse_attendue_dans_le_code]


def main() -> int:
    ok = 0
    for fn in TESTS:
        try:
            fn()
            print("OK  " + fn.__name__)
            ok += 1
        except Exception as exc:  # noqa: BLE001
            print("FAIL " + fn.__name__ + " : " + type(exc).__name__ + ": " + str(exc))
    print(f"{ok}/{len(TESTS)} OK")
    return 0 if ok == len(TESTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
