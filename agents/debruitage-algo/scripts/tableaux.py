"""Lit resultats/<condition>.json, écrit resultats/resume.json et imprime les
tableaux markdown utilisés dans RAPPORT.md (aucun chiffre recopié à la main).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ICI))

from bench.signaux import CONDITIONS  # noqa: E402
RES = ICI / "resultats"

METHODES = [
    ("wiener", "Wiener spectral (stationnaire)"),
    ("kalman_scalaire", "Kalman scalaire (marche aléatoire)"),
    ("soustraction_spectrale", "Soustraction spectrale"),
    ("ondelettes_dur", "Ondelettes à trous, seuillage dur"),
    ("ondelettes_doux", "Ondelettes à trous, seuillage doux"),
    ("savgol", "Savitzky-Golay"),
    ("lms", "LMS adaptatif prédictif"),
    ("etape1", "Système — étape 1 seule"),
    ("etape1+2", "Système — étapes 1+2"),
    ("systeme_3_etapes", "Système — étapes 1+2+3"),
]


def charger():
    out = {}
    for c in CONDITIONS:
        p = RES / f"{c}.json"
        if p.exists():
            out[c] = json.loads(p.read_text(encoding="utf-8"))
    return out


def fmt_signe(x, nd=3):
    return f"{x:+.{nd}f}".replace(".", ",")


def main():
    data = charger()
    resume = {}

    print("## Tableau 1 — Gain de SNR (dB) sur le test par condition\n")
    print("| Méthode | " + " | ".join(CONDITIONS) + " |")
    print("|---|" + "---|" * len(CONDITIONS))
    for cle, nom in METHODES:
        ligne = [nom]
        for c in CONDITIONS:
            r = data[c]["resultats"][cle]
            ligne.append(f"{fmt_signe(r['gain_snr_db_moy_sur_graines'])} ± {r['gain_snr_db_ecart_type_entre_graines']:.3f}".replace(".", ","))
        print("| " + " | ".join(ligne) + " |")
    print()

    print("## Tableau 2 — SNR de sortie (dB) et RMSE sur le test par condition\n")
    print("| Méthode | " + " | ".join(CONDITIONS) + " |")
    print("|---|" + "---|" * len(CONDITIONS))
    for cle, nom in METHODES:
        ligne = [nom]
        for c in CONDITIONS:
            r = data[c]["resultats"][cle]
            ligne.append(f"{r['snr_sortie_db_moy_sur_graines']:.3f} / {r['rmse_moy_sur_graines']:.4f}".replace(".", ","))
        print("| " + " | ".join(ligne) + " |")
    print()

    print("## Tableau 3 — Mesure par étape (gain de SNR moyen, dB sur le test)\n")
    print("| Étape | " + " | ".join(CONDITIONS) + " |")
    print("|---|" + "---|" * len(CONDITIONS))
    for cle, nom in [("etape1", "Après étape 1 (impulsions)"),
                     ("etape1+2", "Après étape 2 (prédictif AR/Kalman)"),
                     ("systeme_3_etapes", "Après étape 3 (raffinement)")]:
        ligne = [nom]
        for c in CONDITIONS:
            r = data[c]["resultats"][cle]
            ligne.append(f"{fmt_signe(r['gain_snr_db_moy_sur_graines'])} ± {r['gain_snr_db_ecart_type_entre_graines']:.3f}".replace(".", ","))
        print("| " + " | ".join(ligne) + " |")
    print()

    print("## Tableau 4 — Apport incrémental de chaque étape (dB)\n")
    print("| Condition | Δ étape 1 | Δ étape 2 (sur sortie étape 1) | Δ étape 3 (sur sortie étape 2) |")
    print("|---|---|---|---|")
    for c in CONDITIONS:
        r = data[c]["resultats"]
        g1 = r["etape1"]["gain_snr_db_moy_sur_graines"]
        g2 = r["etape1+2"]["gain_snr_db_moy_sur_graines"]
        g3 = r["systeme_3_etapes"]["gain_snr_db_moy_sur_graines"]
        print(f"| {c} | {fmt_signe(g1)} | {fmt_signe(g2 - g1)} | {fmt_signe(g3 - g2)} |")
    print()

    print("## Tableau 5 — Coût (ms par segment de 1024 échantillons, moyenne de 3 graines)\n")
    print("| Méthode | " + " | ".join(CONDITIONS) + " |")
    print("|---|" + "---|" * len(CONDITIONS))
    for cle in ["wiener", "kalman_scalaire", "soustraction_spectrale", "ondelettes_dur",
                "ondelettes_doux", "savgol", "lms", "etape1", "etape1+2", "systeme_3_etapes"]:
        ligne = [dict(METHODES)[cle]]
        for c in CONDITIONS:
            r = data[c]["resultats"][cle]
            ligne.append(f"{r['temps_ms_par_segment_moy']:.3f}".replace(".", ","))
        print("| " + " | ".join(ligne) + " |")
    print()

    print("## Tableau 6 — Paramètres calés (train) et sélectionnés (validation)\n")
    print("| Condition | Étape 1 (fenêtre, k) | Étape 2 (mode, ordre, r) | Étape 3 (lambda) |")
    print("|---|---|---|---|")
    for c in CONDITIONS:
        p = data[c]["calage"]
        e1, e2, e3 = p["etape1"], p["etape2"], p["etape3"]
        print(f"| {c} | {e1['fenetre']}, {e1['k']} | {e2['mode']}, p={e2['ordre']}, r={e2['r']:.4f} | λ={e3['lam']} |")
    print()

    print("## Tableau 7 — Gain moyen sur les 3 graines de test (moyenne ± écart-type entre graines)\n")
    for c in CONDITIONS:
        r = data[c]["resultats"]
        print(f"**{c}** — SNR d'entrée moyen par graine : " +
              ", ".join(f"{x:.3f}".replace(".", ",") for x in data[c]["snr_entree_db_moyen_par_graine"]))
        for cle, nom in METHODES:
            print(f"- {nom} : {fmt_signe(r[cle]['gain_snr_db_moy_sur_graines'])} ± {r[cle]['gain_snr_db_ecart_type_entre_graines']:.3f}".replace(".", ","))
        print()

    print("## Tableau 8 — Système vs meilleur classique seul (par condition)\n")
    print("| Condition | Meilleur classique seul | Gain (dB) | Système 3 étapes (dB) | Écart (dB) | Système bat le meilleur ? |")
    print("|---|---|---|---|---|---|")
    for c in CONDITIONS:
        r = data[c]["resultats"]
        classiques = [k for k, _ in METHODES if k not in ("etape1", "etape1+2", "systeme_3_etapes")]
        best = max(classiques, key=lambda k: r[k]["gain_snr_db_moy_sur_graines"])
        gb = r[best]["gain_snr_db_moy_sur_graines"]
        gs = r["systeme_3_etapes"]["gain_snr_db_moy_sur_graines"]
        nom = dict(METHODES)[best]
        verdict = "oui" if gs > gb else "non"
        print(f"| {c} | {nom} | {fmt_signe(gb)} | {fmt_signe(gs)} | {fmt_signe(gs - gb)} | {verdict} |")
    print()

    for c in CONDITIONS:
        resume[c] = {
            "gain_snr_db_moy_sur_graines": data[c]["resultats"]["systeme_3_etapes"]["gain_snr_db_moy_sur_graines"],
            "gain_etape1": data[c]["resultats"]["etape1"]["gain_snr_db_moy_sur_graines"],
            "gain_etape1_2": data[c]["resultats"]["etape1+2"]["gain_snr_db_moy_sur_graines"],
            "gain_etape1_2_3": data[c]["resultats"]["systeme_3_etapes"]["gain_snr_db_moy_sur_graines"],
            "meilleur_classique": max(
                (k for k, _ in METHODES if k not in ("etape1", "etape1+2", "systeme_3_etapes")),
                key=lambda k: data[c]["resultats"][k]["gain_snr_db_moy_sur_graines"],
            ),
            "meilleur_classique_gain": max(
                data[c]["resultats"][k]["gain_snr_db_moy_sur_graines"]
                for k, _ in METHODES if k not in ("etape1", "etape1+2", "systeme_3_etapes")
            ),
            "temps_systeme_ms_par_segment": data[c]["resultats"]["systeme_3_etapes"]["temps_ms_par_segment_moy"],
        }
    (RES / "resume.json").write_text(json.dumps(resume, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
