"""Test leger du levier ``eval-paquets`` : pertes d'evaluation identiques.

Compare le chemin d'origine de phase1_train (evaluate_val / evaluate_phrases)
au chemin par paquets, sur un sous-ensemble de fenetres de validation et sur
des phrases reelles (test40 + debut de test_large), avec un paquet force a
2 lots pour traverser plusieurs paquets et deux appels pour verifier le cache.
Seuls les temps (`duree_s`) different ; toutes les valeurs de pertes, comptes
et exactitudes doivent etre identiques au bit pres.

Option --full : lance la validation complete (lourd, machine libre seulement).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
AGENT = HERE.parents[1]
SRC = AGENT / "src"
WORKSPACE = HERE.parents[4]
sys.path.insert(0, str(SRC))

import phase1_train as p1  # noqa: E402
import paquets_eval  # noqa: E402
from optimisations import Optimisations  # noqa: E402
from systeme_common import load_tokenizer  # noqa: E402
from systeme_model import build_extended  # noqa: E402
from systeme_corpus import ShardedCorpus  # noqa: E402


def corpus_frwiki() -> Path:
    for p in (AGENT / "work" / "shards" / "frwiki_livres_100m",
              WORKSPACE / "systeme-deux-phases" / "agents" / "systeme-deux-phases"
              / "work" / "shards" / "frwiki_livres_100m"):
        if (p / "manifest.json").exists():
            return p
    raise FileNotFoundError("corpus frwiki_livres_100m introuvable")


def meme_valeurs(a: dict, b: dict) -> tuple[bool, list[str]]:
    ignores = {"duree_s"}
    ecarts = []
    for k in sorted(set(a) | set(b)):
        if k in ignores:
            continue
        if a.get(k) != b.get(k):
            ecarts.append(k)
    return len(ecarts) == 0, ecarts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--phrases-large", type=int, default=96)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    model, _, _ = build_extended(seed=0)
    tok = load_tokenizer()
    model.set_tok(tok)
    model.train()
    corpus = ShardedCorpus(corpus_frwiki())
    max_windows = None if args.full else args.windows

    rows40 = list(csv.DictReader(p1.TEST40_PATH.open(encoding="utf-8")))
    rows_large = list(csv.DictReader(p1.TEST_LARGE_PATH.open(encoding="utf-8")))[:args.phrases_large]

    # Chemin d'origine (aucun levier).
    val_ref = p1.evaluate_val(model, corpus, max_windows, batch_size=16)
    phr40_ref = p1.evaluate_phrases(model, tok, rows40, batch_size=16)
    phrl_ref = p1.evaluate_phrases(model, tok, rows_large, batch_size=16)

    # Chemin par paquets, avec paquet force a 2 lots et deux appels (cache).
    ancien_paquet = paquets_eval.PAQUET_LOTS
    paquets_eval.PAQUET_LOTS = 2
    opt = Optimisations(("eval-paquets",)).activer(model)
    try:
        val_new = p1.evaluate_val(model, corpus, max_windows, batch_size=16)
        phr40_new = p1.evaluate_phrases(model, tok, rows40, batch_size=16)
        phrl_new = p1.evaluate_phrases(model, tok, rows_large, batch_size=16)
        val_new2 = p1.evaluate_val(model, corpus, max_windows, batch_size=16)
        phr40_new2 = p1.evaluate_phrases(model, tok, rows40, batch_size=16)
    finally:
        opt.fermer()
        paquets_eval.PAQUET_LOTS = ancien_paquet

    checks = {"windows": max_windows, "phrases_large": len(rows_large),
              "paquet_lots_force": 2}
    ok_glob = True
    for nom, ref, new in (("validation", val_ref, val_new),
                          ("test40", phr40_ref, phr40_new),
                          ("test_large_part", phrl_ref, phrl_new),
                          ("validation_cache", val_ref, val_new2),
                          ("test40_cache", phr40_ref, phr40_new2)):
        ok, ecarts = meme_valeurs(ref, new)
        checks[nom] = {"identiques": ok, "champs_differents": ecarts}
        ok_glob &= ok
    checks["val_loss"] = val_new["val_loss"]
    checks["val_bpc_full"] = val_new["val_bpc_full"]
    checks["test40_bpc"] = phr40_new["bpc"]
    checks["test_large_part_bpc"] = phrl_new["bpc"]
    checks["verdict"] = "PASS" if ok_glob else "FAIL"
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if ok_glob else 1


if __name__ == "__main__":
    raise SystemExit(main())
