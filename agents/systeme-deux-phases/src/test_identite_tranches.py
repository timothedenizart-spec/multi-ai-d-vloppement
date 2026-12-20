"""Test d'identite bit a bit : 200 pas continus contre 2 x 100 pas avec reprise.

Meme corpus, meme graine, meme protocole, 1 thread. Compare :
- le sha256 d'etat du modele final (state_hash sur tous les tenseurs) ;
- les pertes de chaque pas du journal (maximum d'ecart absolu) ;
- le modele final recharge (tous les tenseurs torch.equal).
Ecrit mesures/etape5_identite_bits.json (ou --pas-de-mesure pour un test).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
SRC = HERE.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from systeme_common import (AGENT, MESURES, WORK_DIR, atomic_write_json, rss_mo, state_hash)
from systeme_model import build_extended


def run_phase1(out: Path, steps: int, slice_start: int | None, slice_tag: str,
               corpus: Path, seed: int, fresh: bool = False) -> dict:
    cmd = [sys.executable, str(SRC / "phase1_train.py"),
           "--steps", str(steps), "--threads", "1", "--seed", str(seed),
           "--corpus", str(corpus), "--out", str(out),
           "--slice-tag", slice_tag, "--pas-de-mesure",
           "--checkpoint-every", "25"]
    if slice_start is not None:
        cmd += ["--slice-start", str(slice_start)]
    if fresh:
        cmd += ["--fresh"]
    print("[identite] commande:", " ".join(cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(AGENT.parents[1]))
    if r.returncode != 0:
        raise RuntimeError(f"phase1_train a echoue (code {r.returncode}) pour {out}")
    res = json.loads((out / f"resultat_{slice_tag}.json").read_text(encoding="utf-8"))
    res["_duree_processus_s"] = round(time.time() - t0, 3)
    return res


def load_journal(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(WORK_DIR / "shards" / "frwiki_livres_100m"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--half", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pas-de-mesure", action="store_true")
    args = ap.parse_args()
    corpus = Path(args.corpus)
    if not corpus.is_absolute():
        corpus = (AGENT / corpus).resolve()
    if args.steps != 2 * args.half:
        raise SystemExit("--steps doit valoir 2 * --half")
    root = WORK_DIR / "identite_tranches"
    cont = root / "continu"
    split = root / "decoupe"
    for d in (cont, split):
        if d.exists():
            import shutil
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    res_cont = run_phase1(cont, args.steps, None, "continu", corpus, args.seed, fresh=True)
    res_s1 = run_phase1(split, args.half, 0, str(args.half), corpus, args.seed, fresh=True)
    res_s2 = run_phase1(split, args.steps, args.half, str(args.steps), corpus, args.seed, fresh=False)

    j_cont = load_journal(cont / "journal.jsonl")
    j_split = load_journal(split / "journal.jsonl")
    j_split_sorted = sorted(j_split, key=lambda r: int(r["step"]))
    steps_ok = (len(j_cont) == args.steps and len(j_split_sorted) == args.steps
                and [int(r["step"]) for r in j_cont] == list(range(args.steps))
                and [int(r["step"]) for r in j_split_sorted] == list(range(args.steps)))
    max_diff = {k: 0.0 for k in ("l_lm", "l_rec", "l_jepa", "total")}
    exact = True
    for a, b in zip(j_cont, j_split_sorted):
        for k in max_diff:
            fa, fb = float(a[k]), float(b[k])
            if fa != fb:
                exact = False
            max_diff[k] = max(max_diff[k], abs(fa - fb))
        if a.get("checkpoint_sha256") is not None or b.get("checkpoint_sha256") is not None:
            pass

    # Recharger les deux modeles finaux et comparer chaque tenseur.
    model_c, _, _ = build_extended(seed=args.seed)
    model_d, _, _ = build_extended(seed=args.seed)
    ck_c = torch.load(cont / "checkpoint.pt", map_location="cpu", weights_only=False)
    ck_d = torch.load(split / "checkpoint.pt", map_location="cpu", weights_only=False)
    model_c.load_state_dict(ck_c["model"], strict=True)
    model_d.load_state_dict(ck_d["model"], strict=True)
    tenseurs_ok = all(torch.equal(ck_c["model"][k], ck_d["model"][k]) for k in ck_c["model"])
    # Comparaison explicite des etats d'optimiseurs (tenseurs + scalaires).
    opt_ok = True
    for on in ("trunk", "jepa", "reco"):
        sc, sd = ck_c["optimizers"][on]["state"], ck_d["optimizers"][on]["state"]
        if set(sc.keys()) != set(sd.keys()):
            opt_ok = False
            break
        for sk in sc:
            if set(sc[sk].keys()) != set(sd[sk].keys()):
                opt_ok = False
                break
            for k in sc[sk]:
                a, b = sc[sk][k], sd[sk][k]
                if torch.is_tensor(a):
                    if not torch.equal(a, b):
                        opt_ok = False
                elif a != b:
                    opt_ok = False
        if not opt_ok:
            break
    hash_c = state_hash(model_c)
    hash_d = state_hash(model_d)
    verdict = "reussi" if (steps_ok and exact and tenseurs_ok and opt_ok and hash_c == hash_d
                           and res_cont["checkpoint_sha256"] == res_s2["checkpoint_sha256"]) else "echoue"
    report = {
        "etape": 5,
        "test": "identite_bits_continu_vs_tranches",
        "verdict": verdict,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "corpus": str(corpus),
        "seed": args.seed,
        "threads": 1,
        "protocole": {"continu_pas": args.steps, "decoupe": [args.half, args.half],
                      "commande": "phase1_train.py --steps N --slice-start ... --threads 1 --seed 0 --pas-de-mesure"},
        "hash_continu": hash_c,
        "hash_decoupe": hash_d,
        "hashes_identiques": hash_c == hash_d,
        "modeles_tenseurs_identiques": tenseurs_ok,
        "optimiseurs_identiques": opt_ok,
        "journal_steps_ok": steps_ok,
        "journal_nb_steps": {"continu": len(j_cont), "decoupe": len(j_split_sorted)},
        "pertes_exactes": exact,
        "perte_ecart_absolu_max": max_diff,
        "resumes": {
            "continu": {"checkpoint_sha256": res_cont["checkpoint_sha256"],
                        "secondes_par_pas_moyenne": res_cont["secondes_par_pas_moyenne"],
                        "duree_pas_s_tranche": res_cont["duree_pas_s_tranche"],
                        "rss_mo": res_cont["rss_mo"]},
            "tranche_1": {"checkpoint_sha256": res_s1["checkpoint_sha256"],
                          "secondes_par_pas_moyenne": res_s1["secondes_par_pas_moyenne"]},
            "tranche_2": {"checkpoint_sha256": res_s2["checkpoint_sha256"],
                          "reprise": res_s2["reprise"],
                          "secondes_par_pas_moyenne": res_s2["secondes_par_pas_moyenne"]},
        },
        "duree_totale_s": round(time.time() - t0, 3),
        "rss_mo_fin": rss_mo(),
    }
    out_path = (root / "identite_bits.json") if args.pas_de_mesure else (MESURES / "etape5_identite_bits.json")
    atomic_write_json(out_path, report)
    print(json.dumps({k: report[k] for k in ("verdict", "hashes_identiques", "modeles_tenseurs_identiques",
                                              "optimiseurs_identiques", "journal_steps_ok", "pertes_exactes",
                                              "perte_ecart_absolu_max", "hash_continu", "hash_decoupe",
                                              "duree_totale_s")}, ensure_ascii=False, indent=2))
    return 0 if verdict == "reussi" else 1


if __name__ == "__main__":
    raise SystemExit(main())
