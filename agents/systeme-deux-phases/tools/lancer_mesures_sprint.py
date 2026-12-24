"""Script unique : toutes les mesures du sprint quand la machine est libre.

Enchaine, dans l'ordre :
  1. controle machine (aucun lancer_tranches.py / phase1_train.py, garde
     memoire >= 1,5 Go, 1 thread OMP/MKL) ; refuse de demarrer sinon (code 2) ;
  2. banc ABBA en deux moities de 5 blocs + assembleur (tools/bench_abba.py) ;
  3. chrono d'evaluation A/B (tools/bench_eval_ab.py) ;
  4. fichier de decision JSON (et resume texte) selon le critere :
     IC 95 % du gain > 0 ET au moins 8 blocs gagnants sur 10.

Usage (machine libre seulement) :
  python agents/systeme-deux-phases/tools/lancer_mesures_sprint.py
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve()
TOOLS = HERE.parent
AGENT = TOOLS.parent
MEAS = AGENT / "mesures" / "accelerateur_paquets"
ABBA = TOOLS / "bench_abba.py"
EVAL = TOOLS / "bench_eval_ab.py"

sys.path.insert(0, str(TOOLS))
from bench_abba import processus_lourds  # noqa: E402


def etat_garde() -> dict:
    vm = psutil.virtual_memory()
    plafond = min(int(vm.total) - 3_000_000_000,
                  int(vm.available) - 1_500_000_000,
                  12_000_000_000)
    return {
        "garde_octets": int(plafond),
        "garde_go": round(plafond / 1e9, 3),
        "ram_disponible_go": round(vm.available / 1e9, 3),
        "formule": "min(RAM totale - 3,0 Go, RAM libre - 1,5 Go, 12,0 Go)",
    }


def decider_paquets(resume: dict, blocs_total: int = 10) -> dict:
    """Applique le critere fixe : IC 95 % > 0 ET >= 8 blocs gagnants sur 10."""
    ic = list(resume.get("intervalle_ic95_gain_s_pas") or [0.0, 0.0])
    gagnants = int(resume.get("blocs_gagnants", 0))
    seuil = max(1, int(0.8 * blocs_total))
    prouve = bool(ic and ic[0] > 0.0 and gagnants >= seuil
                  and bool(resume.get("identite_bits_ok", False)))
    if prouve:
        decision = ("ajouter paquets aux leviers prouves (LEVIERS_PROUVES / tout) "
                    "et annoncer le gain mesure")
    else:
        decision = ("rejeter paquets : le retirer de LEVIERS (et de tout), "
                    "le garder hors des leviers prouves")
    return {
        "verdict": "PROUVE" if prouve else "REJETE_NON_PROUVE",
        "significatif": bool(resume.get("significatif", prouve)),
        "critere": f"IC 95 % du gain > 0 ET au moins {seuil} blocs gagnants sur {blocs_total}",
        "intervalle_ic95_gain_s_pas": ic,
        "blocs_gagnants": gagnants,
        "blocs_total": blocs_total,
        "gain_median_s_pas": resume.get("gain_median_s_pas"),
        "ratio_median": resume.get("ratio_median"),
        "identite_bits_ok": bool(resume.get("identite_bits_ok", False)),
        "decision": decision,
    }


def lancer(cmd: list[str], journal: list[str]) -> None:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    journal.append(" ".join(str(c) for c in cmd))
    r = subprocess.run([str(c) for c in cmd], env=env)
    if r.returncode != 0:
        raise RuntimeError(f"commande en echec (code {r.returncode}) : {cmd[1]}")


def ecrire(out: Path, decision: dict, journal: list[str], machine: dict,
           etapes: dict, eval_resume: dict | None, erreur: str | None = None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "machine": machine,
        "etapes": etapes,
        "paquets": decision,
        "eval_paquets": eval_resume,
        "commandes": journal,
        "erreur": erreur,
    }
    (out / "decision.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    lignes = [f"date: {payload['date']}",
              f"verdict paquets: {decision['verdict']}",
              f"critere: {decision['critere']}",
              f"IC95 gain: {decision['intervalle_ic95_gain_s_pas']}",
              f"blocs gagnants: {decision['blocs_gagnants']}/{decision['blocs_total']}",
              f"decision: {decision['decision']}"]
    if eval_resume is not None:
        lignes.append(f"eval-paquets: identiques={eval_resume.get('val_et_phrases_identiques')} "
                      f"ratio_median_A/B={eval_resume.get('ratio_A_sur_B_median')}")
    if erreur:
        lignes.append(f"erreur: {erreur}")
    (out / "decision.txt").write_text("\n".join(lignes) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--passes-eval", type=int, default=3)
    ap.add_argument("--windows-eval", type=int, default=512)
    ap.add_argument("--abba-dir", default=str(MEAS / "abba"))
    ap.add_argument("--eval-out", default=str(MEAS / "eval_ab" / "resume_eval_ab.json"))
    ap.add_argument("--out-dir", default=str(MEAS / "sprint_mesures"))
    args = ap.parse_args()
    if args.blocs < 2 or args.blocs % 2 != 0:
        ap.error("--blocs doit etre pair (ex. 10)")
    out = Path(args.out_dir)
    abba_dir = Path(args.abba_dir)
    eval_out = Path(args.eval_out)

    # 1. Controle machine : refus immediat si un entrainement tourne.
    lourds = processus_lourds()
    garde = etat_garde()
    machine = {"processus_lourds": lourds, "garde": garde, "threads": 1,
               "env": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}}
    if lourds:
        print(json.dumps({"refus": "processus lourd en cours : aucune mesure lancee",
                          "processus": lourds}, ensure_ascii=False, indent=2))
        return 2
    if garde["garde_octets"] < 1_500_000_000:
        print(json.dumps({"refus": "garde memoire insuffisante (< 1,5 Go) : aucune mesure lancee",
                          "garde": garde}, ensure_ascii=False, indent=2))
        return 2

    journal: list[str] = []
    etapes: dict = {}
    eval_resume: dict | None = None
    decision = None
    try:
        # 2. Banc ABBA en deux moities + assembleur.
        moitie = args.blocs // 2
        lancer([sys.executable, ABBA, "--blocs", args.blocs, "--debut", 1, "--fin", moitie,
                "--steps", args.steps, "--warmup", args.warmup, "--out-dir", abba_dir], journal)
        etapes["abba_moitie_1"] = "ok"
        lancer([sys.executable, ABBA, "--blocs", args.blocs, "--debut", moitie + 1,
                "--fin", args.blocs, "--steps", args.steps, "--warmup", args.warmup,
                "--out-dir", abba_dir], journal)
        etapes["abba_moitie_2"] = "ok"
        lancer([sys.executable, ABBA, "--blocs", args.blocs, "--assembler",
                "--out-dir", abba_dir], journal)
        etapes["abba_assemblage"] = "ok"
        resume = json.loads((abba_dir / "resume_abba.json").read_text(encoding="utf-8"))
        decision = decider_paquets(resume, args.blocs)

        # 3. Chrono eval-paquets (A/B alterne).
        lancer([sys.executable, EVAL, "--passes", args.passes_eval,
                "--windows", args.windows_eval, "--out", eval_out], journal)
        etapes["eval_ab"] = "ok"
        eval_resume = json.loads(eval_out.read_text(encoding="utf-8"))

        # 4. Fichier de decision.
        ecrire(out, decision, journal, machine, etapes, eval_resume)
        print(json.dumps({"decision": decision, "etapes": etapes,
                          "decision_json": str(out / "decision.json")},
                         ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        etapes["erreur"] = str(exc)
        if decision is None:
            decision = {
                "verdict": "ERREUR_MESURE", "significatif": False,
                "critere": f"IC 95 % du gain > 0 ET au moins {max(1, int(0.8 * args.blocs))} blocs gagnants sur {args.blocs}",
                "intervalle_ic95_gain_s_pas": None, "blocs_gagnants": None,
                "blocs_total": args.blocs, "gain_median_s_pas": None,
                "ratio_median": None, "identite_bits_ok": False,
                "decision": "aucune decision : mesure incomplete, relancer quand la machine est libre",
            }
        ecrire(out, decision, journal, machine, etapes, eval_resume, erreur=str(exc))
        print(json.dumps({"erreur": str(exc), "decision_json": str(out / "decision.json")},
                         ensure_ascii=False, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
