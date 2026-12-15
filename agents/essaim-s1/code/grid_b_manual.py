#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S1 - recomptage a la main de la grille B sur les 30 echantillons par run.

La regle B automatique (version 1, ecrite avant les runs dans
docs/ESSAIM_S1_DONNEES.md) verifie : majuscule initiale + ponctuation finale,
4 a 20 mots, tous les mots au vocabulaire du train, pas de mot repete 3 fois,
pas de 5 mots copies du train, presence d'un verbe conjugue connu.

Cette regle ne verifie PAS la grammaire. Le recomptage manuel ajoute la seule
condition qui compte : la phrase est-elle du francais correct (accords,
morphologie verbale, sens) ? Les jugements ci-dessous sont lus a la main sur
les 120 echantillons (4 runs x 30).

Usage : python3 scripts/grid_b_manual.py
Sortie : results/s1_grid_b_manual.csv
"""

from __future__ import annotations

import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

# jugement manuel des echantillons que la regle automatique v1 accepte
# (faux positifs), avec la raison grammaticale
FAUX_POSITIFS = {
    "s1_long_s1234": {
        11: "«Il lui semblait l'interroge» : la forme verbale devrait etre « l'interroger »",
        17: "«Arrivé, elle avait fait d'aller» : « fait d'aller » n'est pas francais",
        21: "«J'en te faire autour de sa pièce» : ordre des pronoms et verbe non conjugué",
        24: "«Il avait été trembler» : temps composé impossible",
        26: "«Il ne s'était perdu d'être et qui passait» : relative sans antécédent",
    },
    "s1_long_s5678": {
        13: "«Un homme, il faut que Michel Strogoff.» : proposition sans verbe",
        16: "«Il y a des yeux du moins huit celle-ci» : groupe nominal incohérent",
        19: "«Julien avait bien virgule.» : nom là où un participe est attendu",
        25: "«C'est qu'il s'engageait une chose du patron» : « s'engager » pronominal mal employé",
        30: "«C'était un grande.» : accord du déterminant (une grande)",
    },
    "s1_short_s1234": {},
    "s1_short_s5678": {},
}

COMMENTAIRE_DEFAUT = "fragment ou phrase non grammaticale"
# aucun echantillon juge correct a la main (lecture des 120 lignes)
CORRECTS_MANUELS: dict[str, set[int]] = {}


def main() -> None:
    rows, totals = [], {}
    for path in sorted(glob.glob(os.path.join(RES, "s1_run_*.json"))):
        if ".fourgram" in path:
            continue
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        tag = m["tag"]
        fixes = FAUX_POSITIFS.get(tag, {})
        auto = manuel = 0
        for i, d in enumerate(m["grid_b"]["details"], start=1):
            if d["ok"]:
                auto += 1
            verdict_manuel = i in CORRECTS_MANUELS.get(tag, set())
            if verdict_manuel:
                manuel += 1
            if d["ok"]:
                raison = fixes.get(i, COMMENTAIRE_DEFAUT)
            else:
                raison = "rejete par la regle B v1"
            rows.append({
                "run": tag, "echantillon": i, "texte": d["texte"],
                "regle_B_v1": "correct" if d["ok"] else "incorrect",
                "raisons_v1": "; ".join(d["raisons"]),
                "jugement_manuel": "correct" if verdict_manuel else "incorrect",
                "commentaire": raison,
            })
        totals[tag] = (auto, manuel, len(m["grid_b"]["details"]))

    out = os.path.join(RES, "s1_grid_b_manual.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "echantillon", "texte", "regle_B_v1",
                                          "raisons_v1", "jugement_manuel", "commentaire"])
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} echantillons -> {os.path.relpath(out, ROOT)}")
    print(f"{'run':18s} {'B v1':>6s} {'manuel':>7s} {'n':>4s}")
    for tag, (a, b, n) in totals.items():
        print(f"{tag:18s} {a:6d} {b:7d} {n:4d}")


if __name__ == "__main__":
    main()
