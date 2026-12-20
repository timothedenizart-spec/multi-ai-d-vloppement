"""Tests unitaires sans reseau et sans calcul lourd du chantier Wikipedia.

Commande : cd agents/wiki-couches && python tests/test_wiki_couches.py
Ecrit mesures/tests.json.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ignorance import IgnoranceConfig, IgnoranceGate, confidence_features, rate_errors  # noqa: E402
from train_page import (evaluate_passages, passages_from_ids, restore_state, save_state,  # noqa: E402
                        state_hash, train_on_passages)
from wiki_api import (WikipediaClient, build_query, rank_and_select, score_page,  # noqa: E402
                      tokenize_words)


class TinyLM(nn.Module):
    """Petit modele jouet : embedding + projection, renvoie {"logits"}."""

    def __init__(self, vocab: int = 16, d: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        return {"logits": self.head(self.emb(x))}


def test_query():
    q = build_query("Quelle est la capitale de la France ?")
    assert q == "capitale france", q
    assert build_query("  ") == ""


def test_page_selection():
    def summary_fn(title):
        bank = {
            "Paris": {"title": "Paris", "text": "Paris est la capitale de la France.", "sha256": "a"},
            "Lyon": {"title": "Lyon", "text": "Lyon est une ville de France.", "sha256": "b"},
        }
        return bank[title]
    cands = [{"title": "Lyon"}, {"title": "Paris"}]
    r = rank_and_select("Quelle est la capitale de la France ?", cands, summary_fn)
    assert r["selected"] == "Paris", r
    r2 = rank_and_select("Quelle est la capitale de la France ?", cands, summary_fn,
                         exclude_titles={"Paris"})
    assert r2["selected"] == "Lyon", r2
    sc = score_page(tokenize_words("capitale france"), "Paris", "Paris est la capitale de la France.")
    assert 0.0 < sc["score"] <= 1.0


def test_ignorance():
    # logits tres surs (ilt) vs logits uniformes (l'ignore)
    sure = torch.tensor([[10.0, 0.0] for _ in range(4)])
    unk = torch.tensor([[0.0, 0.0] for _ in range(4)])
    f_sure = confidence_features(sure)
    f_unk = confidence_features(unk)
    gate = IgnoranceGate(IgnoranceConfig(threshold=0.5, feature="mean_neg_logprob"))
    assert gate.decide(f_sure) == "answer"
    assert gate.decide(f_unk) == "search"
    t = gate.calibrate([f_sure], [f_unk])
    assert gate.decide(f_sure) == "answer" and gate.decide(f_unk) == "search"
    rates = rate_errors(gate, [(f_sure, True), (f_unk, False)])
    assert rates["false_trigger_rate"] == 0.0 and rates["missed_rate"] == 0.0, rates
    assert t >= 0.0


def test_passages():
    ids = list(range(1, 130 * 2 + 5))
    p = passages_from_ids(ids, 128)
    assert len(p) == 3, len(p)
    assert all(len(x) == len(y) and len(x) >= 3 for x, y in p)
    assert [len(x) for x, _ in p] == [128, 128, 7], [len(x) for x, _ in p]
    assert passages_from_ids([1, 2, 3], 128) == []
    short = list(range(1, 24))
    assert len(passages_from_ids(short, 128)) == 1


def test_train_and_rollback():
    torch.manual_seed(0)
    model = TinyLM()
    passages = [([1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]),
                ([4, 5, 6, 7, 8, 9, 10, 11], [5, 6, 7, 8, 9, 10, 11, 12])]
    before = evaluate_passages(model, passages)["loss_nats"]
    with tempfile.TemporaryDirectory() as td:
        snap = Path(td) / "snap.pt"
        h0 = save_state(model, snap)
        tr = train_on_passages(model, passages, epochs=5, lr=5e-2, log=[])
        after = evaluate_passages(model, passages)["loss_nats"]
        assert after < before, (before, after)
        h1 = state_hash(model)
        assert h1 != h0
        h2 = restore_state(model, snap)
        assert h2 == h0
        assert evaluate_passages(model, passages)["loss_nats"] == before
    assert tr["epochs"] == 5 and tr["steps"] == 10


def test_cache_offline():
    with tempfile.TemporaryDirectory() as td:
        client = WikipediaClient(Path(td), lang="fr")
        assert client._cache_get("page", "Paris") is None
        # ecriture directe dans le cache (simule un ancien appel reseau)
        import hashlib
        text = "Paris est la capitale de la France."
        obj = {"url": "https://fr.wikipedia.org/api/rest_v1/page/summary/Paris",
               "fetched_at": "2026-12-18T00:00:00", "lang": "fr", "title": "Paris",
               "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest(),
               "chars": len(text)}
        client._cache_put("page", "Paris", obj)
        got = client.summary("Paris")
        assert got["from_cache"] is True
        assert got["sha256"] == obj["sha256"]
        assert client.network_calls == 0


TESTS = [test_query, test_page_selection, test_ignorance, test_passages,
         test_train_and_rollback, test_cache_offline]


def main() -> int:
    results = []
    ok = 0
    for fn in TESTS:
        try:
            fn()
            results.append({"test": fn.__name__, "ok": True})
            ok += 1
        except Exception as exc:  # noqa: BLE001
            results.append({"test": fn.__name__, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    out = ROOT / "mesures" / "tests.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results, "ok": ok, "total": len(TESTS)}, indent=1),
                   encoding="utf-8")
    for r in results:
        print(("OK  " if r["ok"] else "FAIL") + " " + r["test"] + ("" if r["ok"] else " : " + r["error"]))
    print(f"{ok}/{len(TESTS)} OK")
    return 0 if ok == len(TESTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
