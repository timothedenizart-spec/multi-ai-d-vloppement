"""Etape 2 : bras de mesure sur q001, memes donnees (page 1 en cache), meme graine.

Bras : sans apprentissage (epochs=0), lr=1e-5, lr=3e-5, lr=1e-4.
Mesure : perte page avant/apres, retention val_full / test_ext avant/apres.
"""
from __future__ import annotations

import json
import sys
import time

import torch

from common import (WORK, load_bench_rows, load_tokenizer, load_val_corpus, load_v6_model,
                    normaliser_texte, retention_report)
from train_page import evaluate_passages, passages_from_ids, train_on_passages
from wiki_api import WikipediaClient

ARMS = [
    {"name": "sans_apprentissage", "epochs": 0, "lr": 1e-4},
    {"name": "lr_1e-5", "epochs": 200, "lr": 1e-5},
    {"name": "lr_3e-5", "epochs": 200, "lr": 3e-5},
    {"name": "lr_1e-4", "epochs": 200, "lr": 1e-4},
]


def main() -> int:
    torch.set_num_threads(4)
    tok = load_tokenizer()
    data = load_val_corpus()
    benches = load_bench_rows()
    client = WikipediaClient(WORK / "cache" / "wikipedia_fr", lang="fr")
    page = client.summary("Capitale de la France")
    norm = normaliser_texte(page["text"])
    ids, lens = tok.encode_with_lengths(norm)
    passages = passages_from_ids(list(ids), 128)
    decoded = tok.decode(list(ids)) if hasattr(tok, "decode") else "<no decode>"
    print(f"page: chars={page['chars']} norm_chars={len(norm)} tokens={len(ids)} passages={len(passages)}", flush=True)
    print(f"texte normalise[:160]={norm[:160]!r}", flush=True)
    print(f"decode[:160]={decoded[:160]!r}", flush=True)
    out = {"page": {"chars": page["chars"], "tokens": len(ids), "passages": len(passages)},
           "arms": []}
    for arm in ARMS:
        t0 = time.time()
        model = load_v6_model(seed=0, weights="ref_v6")
        before = retention_report(model, tok, data, benches)
        lb = evaluate_passages(model, passages)["loss_nats"]
        tr = {"epochs": 0, "steps": 0, "loss_first": None, "loss_last": None, "seconds": 0.0}
        if arm["epochs"] > 0:
            log = []
            tr = train_on_passages(model, passages, epochs=arm["epochs"], lr=arm["lr"],
                                   seed=0 + 1, log=log)
            tr["epoch_log"] = log
        la = evaluate_passages(model, passages)["loss_nats"]
        after = retention_report(model, tok, data, benches)
        rec = {
            "name": arm["name"], "epochs": arm["epochs"], "lr": arm["lr"],
            "loss_before": lb, "loss_after": la, "train": tr,
            "before": before, "after": after,
            "delta_val_bpc": after["val_bpc_full"] - before["val_bpc_full"],
            "delta_test_ext_bpc": after["test_ext_bpc"] - before["test_ext_bpc"],
            "seconds": round(time.time() - t0, 1),
        }
        out["arms"].append(rec)
        (WORK / "arms_q001.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"ARM {arm['name']}: loss {lb:.4f}->{la:.4f} | val_bpc {before['val_bpc_full']:.4f}->{after['val_bpc_full']:.4f} "
              f"| test_ext {before['test_ext_bpc']:.4f}->{after['test_ext_bpc']:.4f} | {rec['seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
