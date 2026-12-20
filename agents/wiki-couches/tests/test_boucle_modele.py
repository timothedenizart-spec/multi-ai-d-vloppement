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
    """Encode un texte en jetons : 'A' -> jeton 2 repete, 'B' -> jeton 5 repete."""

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


def test_modele_choisit_la_page_la_moins_perdue():
    model = FixedModel()
    tok = FakeTok()
    bank = {"B page": "B texte long", "A page": "A texte long"}
    client = FakeClient(bank, ["B page", "A page"])
    sel = boucle_modele.classer_pages_modele(model, tok, "question", [{"title": "B page"},
                                                                      {"title": "A page"}],
                                             client, set(), 128)
    assert sel["selected"] == "A page", sel
    assert sel["ranking"][0]["title"] == "A page"
    assert sel["ranking"][0]["perte_modele"] < sel["ranking"][1]["perte_modele"]
    assert "raison" in sel and sel["raison"]


def test_classement_exclut_deja_vues():
    model = FixedModel()
    tok = FakeTok()
    bank = {"A page": "A texte long", "B page": "B texte long"}
    client = FakeClient(bank, ["A page", "B page"])
    sel = boucle_modele.classer_pages_modele(model, tok, "q", [{"title": "A page"},
                                                               {"title": "B page"}],
                                             client, {"a page"}, 128)
    assert sel["selected"] == "B page", sel
    skipped = [r for r in sel["ranking"] if r.get("skipped") == "deja_vue"]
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
           "guard_memoire_go": 1000.0}
    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td)
        res = boucle_modele.run_boucle("question", model, gate, client, cfg, run_dir,
                                       seed=0, tok=tok, data=FakeData(),
                                       benches={"test40": [{"text": "A texte"}],
                                                "test_large": [{"text": "A texte"}],
                                                "test_ext": [{"text": "A texte"}]})
        assert res["status"] == "completed", res
        pages = [p for p in res["pages"] if "title" in p]
        assert len(pages) == 5, pages
        assert len({p["title"] for p in pages}) == 5
        for p in pages:
            assert p["ranking"] and p["raison_choix"]
            assert p["passages"] >= 1 and p["epochs"] == 3
            assert "val_bpc_full" in p["retention_apres"]
            assert "test_ext_bpc" in p["retention_apres"]
            assert p["loss_before"] is not None and p["loss_after"] is not None
        assert res["rollback"]["ok"] is True
        assert res["final"]["text"]
        # un resultat final n'est jamais rejoue
        res2 = boucle_modele.run_boucle("question", model, gate, client, cfg, run_dir,
                                        seed=0, tok=tok, data=FakeData(), benches={})
        assert res2["total_seconds"] == res["total_seconds"]


def test_garde_memoire_bloque():
    torch.manual_seed(0)
    model = TinyLM()
    tok = FakeTok()
    client = FakeClient({"Page 1": "A texte long"}, ["Page 1"])
    gate = IgnoranceGate(IgnoranceConfig(threshold=0.0))
    cfg = {"pages_target": 5, "epochs_per_page": 1, "lr": 1e-2, "seq_len": 128,
           "search_limit": 5, "lang": "fr", "max_new_tokens": 4, "threshold": 0.0,
           "guard_memoire_go": 1e-9}
    with tempfile.TemporaryDirectory() as td:
        res = boucle_modele.run_boucle("question", model, gate, client, cfg, Path(td),
                                       seed=0, tok=tok, data=FakeData(),
                                       benches={"test40": [{"text": "A texte"}]})
        assert res["status"] == "blocked_memoire", res
        assert "RSS" in res["error"]


def test_heavy_active_ignore_soi_meme():
    assert boucle_modele.heavy_active() == []


TESTS = [test_modele_choisit_la_page_la_moins_perdue, test_classement_exclut_deja_vues,
         test_boucle_complete_et_rollback, test_garde_memoire_bloque,
         test_heavy_active_ignore_soi_meme]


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
