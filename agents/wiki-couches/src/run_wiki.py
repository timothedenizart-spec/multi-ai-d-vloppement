"""Point d'entree du chantier Wikipedia (a lancer apres la chaine AXONE).

Verifications avant tout calcul lourd (preflight) :
- fichier de questions de test present (colonnes : question) ;
- poids v6 (d) presents pour chaque graine ;
- aucun autre entrainement lourd actif.
Si un prerequis manque, le script ecrit un etat « bloque » explicite et sort
avec le code 3, sans rien inventer ni lancer.

Usage :
  python src/run_wiki.py --questions ../.../wiki-work/questions.csv --seeds 0
"""
from __future__ import annotations

import argparse
import csv
import datetime
import sys
import time
from pathlib import Path

import torch

from common import (AXONE_WORK, WORK, ensure_dirs, load_bench_rows, load_json, load_tokenizer,
                    load_v6_model, load_val_corpus, normaliser_texte, save_json)
from ignorance import IgnoranceConfig, IgnoranceGate
from loop import DEFAULT_CFG, run_cycle
from wiki_api import WikipediaClient

HEAVY_MARKERS = ("run_palier2.py", "supervise_palier2.py", "chain_axone_ablations.py",
                 "train_arms.py", "train_sgjepa.py", "base_train_local.py", "run_wiki.py")


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def heavy_active() -> list[dict]:
    import os
    import psutil
    me = os.getpid()
    # ignorer aussi les processus parents (leur ligne de commande contient
    # le texte du shell qui a lance run_wiki.py, et non un autre entrainement)
    ancestors = {me}
    try:
        cur = psutil.Process(me)
        while cur is not None:
            ancestors.add(cur.pid)
            cur = cur.parent()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] in ancestors:
                continue
            name = (p.info.get("name") or "").lower()
            cmd = " ".join(p.info.get("cmdline") or [])
            if "python" not in name:
                continue
            if any(m in cmd for m in HEAVY_MARKERS):
                out.append({"pid": p.info["pid"], "cmd": cmd[:200]})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def preflight(questions: Path, seeds: list[int]) -> list[str]:
    reasons = []
    if not questions.exists():
        reasons.append(
            f"fichier de questions de test absent : {questions} "
            "(le plan exige des questions dont la reponse est dans les pages ; "
            "aucun jeu de questions n'est fourni dans le depot)")
    else:
        try:
            with questions.open(encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = [r for r in reader if (r.get("question") or "").strip()]
            if not rows or "question" not in (reader.fieldnames or []):
                reasons.append(f"fichier de questions invalide (colonne 'question' vide) : {questions}")
        except OSError as exc:
            reasons.append(f"lecture impossible de {questions} : {exc}")
    for s in seeds:
        w = AXONE_WORK / "full" / f"ref_v6_s{s}.pt"
        if not w.exists():
            reasons.append(f"poids de reference v6 (d) absent : {w}")
    other = heavy_active()
    if other:
        reasons.append(f"autre entrainement lourd actif : {[h['pid'] for h in other]}")
    return reasons


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(WORK / "questions.csv"))
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=DEFAULT_CFG["epochs_per_page"])
    ap.add_argument("--pages", type=int, default=DEFAULT_CFG["pages_target"])
    ap.add_argument("--lr", type=float, default=DEFAULT_CFG["lr"])
    ap.add_argument("--lang", default=DEFAULT_CFG["lang"])
    ap.add_argument("--threshold", type=float, default=1.5)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    torch.set_num_threads(1)

    seeds = [int(s) for s in args.seeds.replace(",", " ").split()]
    questions = Path(args.questions)
    reasons = preflight(questions, seeds)
    if args.dry_run:
        reasons = [r for r in reasons if not r.startswith("autre entrainement lourd actif")]
    if reasons:
        save_json(WORK / "wiki_blocked.json", {"updated": now(), "blocked": True,
                                               "reasons": reasons})
        print("[wiki] BLOQUE :", flush=True)
        for r in reasons:
            print("  - " + r, flush=True)
        return 3
    (WORK / "wiki_blocked.json").unlink(missing_ok=True)

    with questions.open(encoding="utf-8") as f:
        qrows = [r for r in csv.DictReader(f) if (r.get("question") or "").strip()]
    run_id = args.run_id or datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
    print(f"[wiki] run_id={run_id} ; {len(qrows)} question(s) ; {len(seeds)} graine(s)", flush=True)

    cfg = {**DEFAULT_CFG, "epochs_per_page": args.epochs, "pages_target": args.pages,
           "lr": args.lr, "lang": args.lang}
    tok = load_tokenizer()
    # verification de chargement : chaque question doit s'encoder dans l'alphabet du socle
    bad = []
    for i, row in enumerate(qrows):
        q = row["question"].strip()
        try:
            ids, _ = tok.encode_with_lengths(normaliser_texte(q))
            if not ids:
                bad.append((i + 1, q, "encodage vide"))
            elif args.dry_run:
                print(f"[wiki] dry-run q{i + 1:03d} ok ({len(ids)} jetons) : {normaliser_texte(q)}", flush=True)
        except Exception as exc:
            bad.append((i + 1, q, f"{type(exc).__name__}: {exc}"))
    if bad:
        print(f"[wiki] {len(bad)} question(s) non encodable(s) :", flush=True)
        for idx, q, err in bad:
            print(f"  - q{idx:03d} {q[:60]!r} : {err}", flush=True)
        return 2
    print(f"[wiki] {len(qrows)}/{len(qrows)} questions encodables", flush=True)
    if args.dry_run:
        print("[wiki] dry-run termine, aucun calcul lourd lance", flush=True)
        return 0
    data = load_val_corpus()
    benches = load_bench_rows()
    gate = IgnoranceGate(IgnoranceConfig(threshold=args.threshold))
    client = WikipediaClient(WORK / "cache" / f"wikipedia_{args.lang}", lang=args.lang)
    results = []
    t0 = time.time()
    for seed in seeds:
        model = load_v6_model(seed=seed, weights="ref_v6")
        for i, row in enumerate(qrows):
            q = row["question"].strip()
            q_norm = normaliser_texte(q)
            run_dir = WORK / "runs" / run_id / f"seed{seed}" / f"q{i + 1:03d}"
            print(f"[wiki] graine {seed} question {i + 1}/{len(qrows)} : {q[:80]}", flush=True)
            res = run_cycle(q_norm, model, gate, client, cfg, run_dir, seed=seed, tok=tok,
                            data=data, benches=benches)
            print(f"[wiki] statut={res.get('status')} ; {res.get('finished')}", flush=True)
            results.append({"seed": seed, "question_index": i + 1, "question": q,
                            "status": res.get("status"), "run_dir": str(run_dir),
                            "pages": [p.get("title") for p in res.get("pages", [])
                                      if "title" in p]})
            save_json(WORK / "runs" / run_id / "summary.json",
                      {"run_id": run_id, "updated": now(), "seconds": round(time.time() - t0, 1),
                       "results": results})
    print(f"[wiki] fini : {len(results)} cycle(s) en {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
