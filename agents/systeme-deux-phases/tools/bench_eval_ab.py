"""Banc A/B alterne pour le levier ``eval-paquets`` (chronometrage seulement).

Compare le chemin d'origine de phase1_train (evaluate_val / evaluate_phrases)
au chemin par paquets ``eval-paquets`` sur les MEMES donnees, dans le meme
processus, avec 1 thread et la meme garde memoire.  Alternance A/B sur plusieurs
passages (A = origine, B = paquets, cache conserve entre les passages B comme
dans un processus d'entrainement).  Verifie que toutes les valeurs de pertes,
comptes et exactitudes sont identiques au bit pres entre A et B ; si un seul
champ differe, le banc s'arrete en erreur.

Le script refuse de demarrer si lancer_tranches.py ou phase1_train.py tourne
(meme garde-fou que tools/bench_abba.py) : un chronometrage pendant qu'un
entrainement tourne serait faux.

Usage (machine libre seulement) :
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python \
    agents/systeme-deux-phases/tools/bench_eval_ab.py --passes 3 --windows 512
  # validation complete (plus long, ~136 s par passage) :
  ... bench_eval_ab.py --passes 2 --full
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
TOOLS = HERE.parent
AGENT = TOOLS.parent
SRC = AGENT / "src"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(SRC))

from bench_abba import corpus_frwiki, processus_lourds  # noqa: E402
import phase1_train as p1  # noqa: E402
import paquets_eval  # noqa: E402
from optimisations import Optimisations  # noqa: E402
from systeme_common import garde_memoire, load_tokenizer, rss_mo  # noqa: E402
from systeme_model import build_extended  # noqa: E402
from systeme_corpus import ShardedCorpus  # noqa: E402


def mesurer_passage(model, tok, corpus, rows_sets, pm, max_windows: int | None,
                    mode: str, orig_val, orig_phr) -> dict:
    """Un passage complet d'evaluation : validation + jeux de phrases."""
    t0 = time.perf_counter()
    if mode == "A":
        val = orig_val(model, corpus, max_windows, batch_size=16)
    else:
        val = pm.evaluer_val(model, corpus, max_windows, batch_size=16)
    phrases = {}
    for nom, rows in rows_sets.items():
        if mode == "A":
            r = orig_phr(model, tok, rows, batch_size=16)
        else:
            r = pm.evaluer_phrases(model, tok, rows, batch_size=16)
        phrases[nom] = r
    total = time.perf_counter() - t0
    return {
        "mode": mode,
        "duree_totale_s": round(total, 4),
        "duree_val_s": float(val.get("duree_s", 0.0)),
        "duree_phrases_s": round(total - float(val.get("duree_s", 0.0)), 4),
        "val": {k: v for k, v in val.items() if k != "duree_s"},
        "phrases": phrases,
        "rss_mo": rss_mo(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=3, help="nombre de passages A et de passages B")
    ap.add_argument("--windows", type=int, default=512, help="fenetres de validation (ignore avec --full)")
    ap.add_argument("--full", action="store_true", help="validation complete (4085 fenetres)")
    ap.add_argument("--out", default=str(AGENT / "mesures" / "accelerateur_paquets" / "eval_ab" / "resume_eval_ab.json"))
    args = ap.parse_args()
    if args.passes < 2:
        ap.error("--passes doit etre >= 2 pour alterner A/B")
    lourds = processus_lourds()
    if lourds:
        print(json.dumps({"refus": "processus lourd en cours : aucune mesure lancee",
                          "processus": lourds}, ensure_ascii=False, indent=2))
        return 2

    torch.set_num_threads(1)
    corpus = ShardedCorpus(corpus_frwiki())
    model, _, _ = build_extended(seed=0)
    tok = load_tokenizer()
    model.set_tok(tok)
    model.eval()
    rows_sets = {}
    for nom, path in (("test40", p1.TEST40_PATH), ("test_large", p1.TEST_LARGE_PATH),
                      ("test_ext", p1.TEST_EXT_PATH)):
        if path.exists():
            rows_sets[nom] = list(csv.DictReader(path.open(encoding="utf-8")))
    max_windows = None if args.full else args.windows

    # Chemin d'origine sauvegarde, puis activation de eval-paquets pour B.
    orig_val = p1.evaluate_val
    orig_phr = p1.evaluate_phrases
    pm = paquets_eval.PaquetsEval(tok)
    opt = Optimisations(("eval-paquets",)).activer(model)
    garde_avant = garde_memoire()
    passages = []
    try:
        for i in range(1, args.passes + 1):
            a = mesurer_passage(model, tok, corpus, rows_sets, pm, max_windows, "A", orig_val, orig_phr)
            b = mesurer_passage(model, tok, corpus, rows_sets, pm, max_windows, "B", orig_val, orig_phr)
            same = (a["val"] == b["val"] and a["phrases"] == b["phrases"])
            passages.append({"passage": i, "A": a, "B": b,
                             "ratio_A_sur_B": round(a["duree_totale_s"] / max(b["duree_totale_s"], 1e-9), 4),
                             "val_et_phrases_identiques": bool(same)})
            print(f"passage {i}/{args.passes} A={a['duree_totale_s']:.2f}s "
                  f"B={b['duree_totale_s']:.2f}s ratio={passages[-1]['ratio_A_sur_B']:.3f} "
                  f"identiques={same}", flush=True)
            if not same:
                raise AssertionError(f"identite bit a bit rompue au passage {i}")
    finally:
        opt.fermer()
        p1.evaluate_val = orig_val
        p1.evaluate_phrases = orig_phr
    garde_apres = garde_memoire()

    durees_a = [x["A"]["duree_totale_s"] for x in passages]
    durees_b = [x["B"]["duree_totale_s"] for x in passages]
    ratios = [x["ratio_A_sur_B"] for x in passages]
    gains = [x["A"]["duree_totale_s"] - x["B"]["duree_totale_s"] for x in passages]
    resume = {
        "protocole": f"{args.passes} passages alternes A/B (A=origine, B=eval-paquets), "
                     f"validation={'complete (4085 fenetres)' if args.full else f'{args.windows} fenetres'}, "
                     f"jeux de phrases={list(rows_sets)}, 1 thread, batch 16, meme garde",
        "fenetres_validation": None if args.full else args.windows,
        "passes": args.passes,
        "passages": passages,
        "secondes_A_median": round(statistics.median(durees_a), 3),
        "secondes_B_median": round(statistics.median(durees_b), 3),
        "gain_s_median_paire": round(statistics.median(gains), 3),
        "ratio_A_sur_B_median": round(statistics.median(ratios), 4),
        "ratio_A_sur_B_min_max": [round(min(ratios), 4), round(max(ratios), 4)],
        "val_et_phrases_identiques": all(x["val_et_phrases_identiques"] for x in passages),
        "garde_avant": {k: garde_avant[k] for k in ("garde_octets",) if k in garde_avant},
        "garde_apres": {k: garde_apres[k] for k in ("garde_octets",) if k in garde_apres},
        "rss_mo_max": max(max(x["A"]["rss_mo"], x["B"]["rss_mo"]) for x in passages),
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(resume, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: resume[k] for k in ("fenetres_validation", "passes", "secondes_A_median",
                                            "secondes_B_median", "gain_s_median_paire",
                                            "ratio_A_sur_B_median", "val_et_phrases_identiques")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
