"""Banc ABBA apparie pour le levier ``eval-paquets`` sur l'evaluation complete.

Sequence par bloc : A, B, B, A.  A = chemin d'origine de phase1_train
(evaluate_val / evaluate_phrases, qui refait la preparation a chaque appel) ;
B = chemin ``eval-paquets`` (lots prepares une fois, cache conserve entre les
appels comme dans un processus d'entrainement).  Chaque run evalue la
validation COMPLETE (``--full``, 7 751 fenetres) et les phrases de test
(test40, test_large, test_ext).  1 thread, meme modele, meme corpus, meme
garde memoire.

Identite bit a bit : apres chaque run, les valeurs de pertes, comptes et
exactitudes (tout sauf ``duree_s``) sont comparees a celles du run A de
reference ; si un seul champ differe, le banc s'arrete en erreur.

Chaque bloc est ecrit sur disque (``blocXX.json``) pour permettre le decoupage
``--debut`` / ``--fin`` puis l'assemblage ``--assembler`` (meme principe que
tools/bench_abba.py).  Le script refuse de demarrer si un lancer_tranches.py ou
phase1_train.py tourne.

Usage (machine libre seulement) :
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tools/bench_eval_abba.py \
      --blocs 3 --debut 1 --fin 3 --full --out-dir <dir>
  python agents/systeme-deux-phases/tools/bench_eval_abba.py --blocs 3 --assembler --out-dir <dir>
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import json
import random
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
from systeme_common import garde_memoire, load_tokenizer, rss_mo  # noqa: E402
from systeme_corpus import ShardedCorpus  # noqa: E402
from systeme_model import build_extended  # noqa: E402


def sans_duree(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "duree_s"}


def un_passage(model, tok, corpus, rows_sets, pm, max_windows, mode,
               orig_val, orig_phr) -> dict:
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
        "val": sans_duree(val),
        "phrases": phrases,
        "rss_mo": rss_mo(),
    }


def bootstrap_ic(valeurs: list[float], n: int = 5000, graine: int = 0) -> tuple[float, float]:
    rng = random.Random(graine)
    m = len(valeurs)
    meds = []
    for _ in range(n):
        e = [valeurs[rng.randrange(m)] for _ in range(m)]
        meds.append(statistics.median(e))
    meds.sort()
    return round(meds[int(0.025 * n)], 4), round(meds[int(0.975 * n) - 1], 4)


def assembler(out_dir: Path, blocs_total: int, full: bool) -> dict:
    manquants = []
    blocs = []
    for b in range(1, blocs_total + 1):
        f = out_dir / f"bloc{b:02d}.json"
        if not f.exists():
            manquants.append(f.name)
            continue
        bl = json.loads(f.read_text(encoding="utf-8"))
        a = [r["duree_totale_s"] for r in bl["runs"] if r["mode"] == "A"]
        bb = [r["duree_totale_s"] for r in bl["runs"] if r["mode"] == "B"]
        blocs.append({
            "bloc": b,
            "moyenne_A_s": round(statistics.mean(a), 4),
            "moyenne_B_s": round(statistics.mean(bb), 4),
            "gain_s": round(statistics.mean(a) - statistics.mean(bb), 4),
            "ratio": round(statistics.mean(a) / statistics.mean(bb), 4),
        })
    if manquants or len(blocs) != blocs_total:
        raise FileNotFoundError(f"blocs manquants ({len(manquants)}): {manquants[:8]}")
    gains = [x["gain_s"] for x in blocs]
    ratios = [x["ratio"] for x in blocs]
    gagnants = sum(1 for g in gains if g > 0)
    ic_gain = bootstrap_ic(gains)
    ic_ratio = bootstrap_ic(ratios)
    significatif = bool(ic_gain[0] > 0.0 and gagnants >= max(1, int(0.8 * blocs_total)))
    resume = {
        "protocole": f"{blocs_total} blocs ABBA (A,B,B,A), evaluation "
                     f"{'complete (toute la validation)' if full else 'partielle'}, "
                     f"phrases test40+test_large+test_ext, 1 thread, lot 16, meme garde",
        "evaluation_complete": bool(full),
        "avant": "chemin d'origine (phase1_train)",
        "apres": "eval-paquets (lots en cache)",
        "blocs": blocs,
        "gain_median_s": round(statistics.median(gains), 4),
        "intervalle_ic95_gain_s": list(ic_gain),
        "ratio_median": round(statistics.median(ratios), 4),
        "ratio_ic95": list(ic_ratio),
        "blocs_gagnants": gagnants,
        "blocs_total": blocs_total,
        "identite_bits_ok": True,
        "significatif": significatif,
        "verdict": "PROUVE" if significatif else "NON PROUVE",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    cible = out_dir / "resume_eval_abba.json"
    cible.write_text(json.dumps(resume, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return resume


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocs", type=int, default=10)
    ap.add_argument("--debut", type=int, default=1)
    ap.add_argument("--fin", type=int, default=None)
    ap.add_argument("--full", action="store_true", help="toute la validation (7 751 fenetres)")
    ap.add_argument("--windows", type=int, default=512, help="si --full absent")
    ap.add_argument("--out-dir", default=str(AGENT / "mesures" / "accelerateur_paquets" / "eval_abba"))
    ap.add_argument("--assembler", action="store_true")
    ap.add_argument("--forcer", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.assembler:
        r = assembler(out_dir, args.blocs, args.full)
        print(json.dumps({k: r[k] for k in ("gain_median_s", "intervalle_ic95_gain_s",
                                            "ratio_median", "ratio_ic95", "blocs_gagnants",
                                            "blocs_total", "identite_bits_ok",
                                            "significatif", "verdict")},
                         ensure_ascii=False, indent=2))
        return 0
    lourds = processus_lourds()
    if lourds and not args.forcer:
        print(json.dumps({"refus": "processus lourd en cours : aucune mesure lancee",
                          "processus": lourds}, ensure_ascii=False, indent=2))
        return 2
    fin = args.blocs if args.fin is None else args.fin
    if not (1 <= args.debut <= fin <= args.blocs):
        ap.error(f"bornes invalides : debut={args.debut} fin={fin} blocs={args.blocs}")
    torch.set_num_threads(1)
    corpus = ShardedCorpus(corpus_frwiki())
    model, _, _ = build_extended(seed=0)
    tok = load_tokenizer()
    model.set_tok(tok)
    labels_ok = True
    rows_sets = {}
    for nom, path in (("test40", p1.TEST40_PATH), ("test_large", p1.TEST_LARGE_PATH),
                      ("test_ext", p1.TEST_EXT_PATH)):
        if path.exists():
            rows_sets[nom] = list(csv.DictReader(path.open(encoding="utf-8")))
    max_windows = None if args.full else args.windows
    garde = garde_memoire()
    orig_val, orig_phr = p1.evaluate_val, p1.evaluate_phrases
    pm = paquets_eval.PaquetsEval(tok)
    for b in range(args.debut, fin + 1):
        runs = []
        reference = None
        for pos, mode in enumerate(("A", "B", "B", "A"), 1):
            r = un_passage(model, tok, corpus, rows_sets, pm, max_windows,
                           mode, orig_val, orig_phr)
            if reference is None:
                reference = (r["val"], r["phrases"])
            elif (r["val"], r["phrases"]) != reference:
                raise AssertionError(f"identite bit a bit rompue au bloc {b} position {pos}")
            r["position"] = pos
            runs.append(r)
            print(f"bloc {b}/{args.blocs} pos {pos} {mode} total={r['duree_totale_s']:.2f}s "
                  f"val={r['duree_val_s']:.2f}s", flush=True)
        bloc = {"bloc": b, "runs": runs, "identite_bits_ok": True,
                "garde": garde, "val_et_phrases": reference,
                "date": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (out_dir / f"bloc{b:02d}.json").write_text(
            json.dumps(bloc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        a = [r["duree_totale_s"] for r in runs if r["mode"] == "A"]
        bb = [r["duree_totale_s"] for r in runs if r["mode"] == "B"]
        print(f"bloc {b}: A={statistics.mean(a):.2f}s B={statistics.mean(bb):.2f}s "
              f"ratio={statistics.mean(a)/statistics.mean(bb):.4f}", flush=True)
    if args.debut == 1 and fin == args.blocs:
        r = assembler(out_dir, args.blocs, args.full)
        print(json.dumps({k: r[k] for k in ("gain_median_s", "intervalle_ic95_gain_s",
                                            "ratio_median", "ratio_ic95", "blocs_gagnants",
                                            "blocs_total", "identite_bits_ok",
                                            "significatif", "verdict")},
                         ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
