"""Banc ABBA apparie pour trancher le gain du levier ``paquets``.

Sequence : blocs ABBA (= 4 runs chacun : A, B, B, A).  Chaque run :
``--steps 20 --warmup 5`` dans un processus separe via tools/bench_systeme.py.
Dans un bloc ABBA, la derive lente de la machine touche autant A que B ; on
calcule la difference moyenne (A - B) du bloc.  Sortie : mediane, intervalle
(IC 95 % bootstrap), nombre de blocs gagnants, identite des SHA256 (meme pas
de depart).  Le script refuse de demarrer si lancer_tranches.py ou
phase1_train.py tourne.

Pour rester sous 10 min par commande, le banc peut etre decoupe en morceaux
avec ``--debut`` / ``--fin`` (les fichiers de run restent dans ``--out-dir``),
puis assemble avec ``--assembler`` :

  python tools/bench_abba.py --blocs 10 --debut 1 --fin 5 --steps 20 --warmup 5
  python tools/bench_abba.py --blocs 10 --debut 6 --fin 10 --steps 20 --warmup 5
  python tools/bench_abba.py --blocs 10 --assembler
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve()
TOOLS = HERE.parent
AGENT = TOOLS.parent
SRC = AGENT / "src"
WORKSPACE = HERE.parents[4]
BENCH = TOOLS / "bench_systeme.py"
ANCIEN = "delta-ctm,gru-fusion,stats"
NOUVEAU = "delta-ctm,gru-fusion,stats,paquets"


def processus_lourds() -> list[dict]:
    out = []
    me = os.getpid()
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if int(p.info["pid"]) == me:
                continue
            if "python" not in (p.info["name"] or "").lower():
                continue
            cmd = " ".join(p.info["cmdline"] or [])
            if "lancer_tranches.py" in cmd or "phase1_train.py" in cmd:
                out.append({"pid": int(p.info["pid"]), "cmd": cmd[-160:]})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out


def corpus_frwiki() -> Path:
    for p in (AGENT / "work" / "shards" / "frwiki_livres_100m",
              WORKSPACE / "systeme-deux-phases" / "agents" / "systeme-deux-phases"
              / "work" / "shards" / "frwiki_livres_100m"):
        if (p / "manifest.json").exists():
            return p
    raise FileNotFoundError("corpus frwiki_livres_100m introuvable")


def run_bench(lev: str, steps: int, warmup: int, start_step: int,
              corpus: Path, out: Path) -> dict:
    cmd = [sys.executable, str(BENCH), "--leveaux", lev,
           "--steps", str(steps), "--warmup", str(warmup),
           "--start-step", str(start_step), "--corpus", str(corpus),
           "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"banc en echec ({lev}): {r.stderr[-800:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def bootstrap_ic(valeurs: list[float], n: int = 5000, graine: int = 0) -> tuple[float, float]:
    rng = random.Random(graine)
    m = len(valeurs)
    meds = []
    for _ in range(n):
        e = [valeurs[rng.randrange(m)] for _ in range(m)]
        meds.append(statistics.median(e))
    meds.sort()
    lo = meds[int(0.025 * n)]
    hi = meds[int(0.975 * n) - 1]
    return round(lo, 4), round(hi, 4)


def assembler(out_dir: Path, blocs_total: int, steps: int, warmup: int,
              out_resume: Path | None = None) -> dict:
    """Reconstruit le resume final depuis les 4 * blocs runs sur disque."""
    manquants = []
    blocs = []
    for b in range(1, blocs_total + 1):
        items = {}
        for pos in (1, 2, 3, 4):
            tag = "A" if pos in (1, 4) else "B"
            f = out_dir / f"bloc{b:02d}_{pos}_{tag}.json"
            if not f.exists():
                manquants.append(f.name)
                continue
            r = json.loads(f.read_text(encoding="utf-8"))
            attendu = ANCIEN if tag == "A" else NOUVEAU
            if list(r["leveaux"]) != list(attendu.split(",")):
                raise AssertionError(f"{f.name}: leveaux inattendus {r['leveaux']}")
            items[(pos, tag)] = r
        if len(items) != 4:
            continue
        ref = items[(1, "A")]
        for (pos, tag), r in items.items():
            if (r["model_sha256"], r["optimizers_sha256"], r["pertes_sha256"]) != (
                    ref["model_sha256"], ref["optimizers_sha256"], ref["pertes_sha256"]):
                raise AssertionError(f"identite bit a bit rompue au bloc {b}")
        a = [items[(pos, tag)]["secondes_par_pas_median"] for pos, tag in items if tag == "A"]
        bb = [items[(pos, tag)]["secondes_par_pas_median"] for pos, tag in items if tag == "B"]
        blocs.append({"bloc": b, "moyenne_A": round(statistics.mean(a), 4),
                      "moyenne_B": round(statistics.mean(bb), 4),
                      "gain_s_pas": round(statistics.mean(a) - statistics.mean(bb), 4),
                      "ratio": round(statistics.mean(a) / statistics.mean(bb), 4)})
    if manquants or len(blocs) != blocs_total:
        raise FileNotFoundError(f"runs manquants ({len(manquants)}): {manquants[:8]}")
    gains = [x["gain_s_pas"] for x in blocs]
    ratios = [x["ratio"] for x in blocs]
    gagnants = sum(1 for g in gains if g > 0)
    ic = bootstrap_ic(gains)
    med = round(statistics.median(gains), 4)
    significatif = bool(ic[0] > 0.0 and gagnants >= max(1, int(0.8 * blocs_total)))
    resume = {
        "protocole": f"{blocs_total} blocs ABBA, {steps} pas chronometres apres {warmup} d'echauffement, 1 thread, lot 8x128",
        "avant": ANCIEN, "apres": NOUVEAU,
        "blocs": blocs,
        "gain_median_s_pas": med,
        "intervalle_ic95_gain_s_pas": list(ic),
        "ratio_median": round(statistics.median(ratios), 4),
        "ratio_ic95": list(bootstrap_ic(ratios)),
        "blocs_gagnants": gagnants,
        "blocs_total": blocs_total,
        "identite_bits_ok": True,
        "significatif": significatif,
        "verdict": "PROUVE" if significatif else "NON PROUVE",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    cible = out_resume or (out_dir / "resume_abba.json")
    cible.write_text(json.dumps(resume, ensure_ascii=False, indent=2), encoding="utf-8")
    return resume


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocs", type=int, default=10, help="nombre total de blocs ABBA (>=10)")
    ap.add_argument("--debut", type=int, default=1, help="premier bloc a executer")
    ap.add_argument("--fin", type=int, default=None, help="dernier bloc a executer (defaut: --blocs)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--start-step", type=int, default=1000)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--out-dir", default=str(AGENT / "mesures" / "accelerateur_paquets" / "abba"))
    ap.add_argument("--assembler", action="store_true",
                    help="ne lance rien : assemble resume_abba.json depuis les runs deja sur disque")
    ap.add_argument("--forcer", action="store_true", help="ignorer le controle de processus (deconseille)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.assembler:
        resume = assembler(out_dir, args.blocs, args.steps, args.warmup)
        print(json.dumps({k: resume[k] for k in ("gain_median_s_pas", "intervalle_ic95_gain_s_pas",
                                                "ratio_median", "ratio_ic95", "blocs_gagnants",
                                                "blocs_total", "identite_bits_ok", "significatif",
                                                "verdict")}, ensure_ascii=False, indent=2))
        return 0
    lourds = processus_lourds()
    if lourds and not args.forcer:
        print(json.dumps({"refus": "processus lourd en cours : aucune mesure lancee",
                          "processus": lourds}, ensure_ascii=False, indent=2))
        return 2
    fin = args.blocs if args.fin is None else args.fin
    if not (1 <= args.debut <= fin <= args.blocs):
        ap.error(f"bornes de blocs invalides : debut={args.debut} fin={fin} blocs={args.blocs}")
    corpus = Path(args.corpus) if args.corpus else corpus_frwiki()
    for b in range(args.debut, fin + 1):
        bloc = []
        # ABBA : A, B, B, A
        for pos, lev in enumerate((ANCIEN, NOUVEAU, NOUVEAU, ANCIEN), 1):
            tag = "A" if lev == ANCIEN else "B"
            t0 = time.time()
            out_run = out_dir / f"bloc{b:02d}_{pos}_{tag}.json"
            r = run_bench(lev, args.steps, args.warmup, args.start_step, corpus, out_run)
            d = {"bloc": b, "position": pos, "cote": tag, "leveaux": lev,
                 "secondes_par_pas_median": r["secondes_par_pas_median"],
                 "secondes_par_pas_moyenne": r["secondes_par_pas_moyenne"],
                 "jetons_par_seconde": r["jetons_par_seconde"],
                 "rss_mo": r["rss_mo"],
                 "model_sha256": r["model_sha256"],
                 "optimizers_sha256": r["optimizers_sha256"],
                 "pertes_sha256": r["pertes_sha256"],
                 "duree_run_s": round(time.time() - t0, 2)}
            bloc.append(d)
            print(f"bloc {b}/{args.blocs} pos {pos} {tag} {r['secondes_par_pas_median']:.4f} s/pas", flush=True)
        ref = bloc[0]
        for d in bloc[1:]:
            if (d["model_sha256"], d["optimizers_sha256"], d["pertes_sha256"]) != (
                    ref["model_sha256"], ref["optimizers_sha256"], ref["pertes_sha256"]):
                raise AssertionError(f"identite bit a bit rompue au bloc {b}")
    if args.debut == 1 and fin == args.blocs:
        resume = assembler(out_dir, args.blocs, args.steps, args.warmup)
        print(json.dumps({k: resume[k] for k in ("gain_median_s_pas", "intervalle_ic95_gain_s_pas",
                                                "ratio_median", "ratio_ic95", "blocs_gagnants",
                                                "blocs_total", "identite_bits_ok", "significatif",
                                                "verdict")}, ensure_ascii=False, indent=2))
    else:
        partiel = {"debut": args.debut, "fin": fin, "blocs_total": args.blocs,
                   "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "note": "partie terminee ; lancer --assembler quand tous les blocs sont sur disque"}
        (out_dir / f"resume_partiel_{args.debut}_{fin}.json").write_text(
            json.dumps(partiel, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(partiel, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
