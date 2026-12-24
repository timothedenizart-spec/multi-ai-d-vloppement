"""Expérience complète pour une ou plusieurs conditions de bruit.

Usage (depuis agents/debruitage-algo) :
    python scripts/executer.py --conditions gauss_0db gauss_5db ...
Écrit resultats/<condition>.json. Calage sur train + validation, mesure sur
test uniquement (graines 0, 1, 2 ; 400 segments chacune).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.signaux import CONDITIONS, GRAINES_TEST, N_ECH, TAILLES, generer_jeu  # noqa: E402
from bench.metriques import snr_db, rmse  # noqa: E402
from systeme.classiques import (  # noqa: E402
    kalman_scalaire, lms_predictif, ondelettes_atrous, savgol,
    soustraction_spectrale, wiener_spectral,
)
from systeme.etapes import (  # noqa: E402
    etape1_impulsions, etape2_predictive, etape2_predictive_locale, etape3_raffinement,
)
from systeme.calage import calibrer, serialisable  # noqa: E402

ICI = Path(__file__).resolve().parents[1]
DOSSIER_RES = ICI / "resultats"


def _stats(ref, bruite, est, snr_in):
    s_out = snr_db(ref, est)
    gain = s_out - snr_in
    er = rmse(ref, est)
    return {
        "snr_sortie_db_moy": float(np.mean(s_out)),
        "snr_sortie_db_ecart_type": float(np.std(s_out)),
        "gain_snr_db_moy": float(np.mean(gain)),
        "gain_snr_db_ecart_type": float(np.std(gain)),
        "rmse_moy": float(np.mean(er)),
        "rmse_ecart_type": float(np.std(er)),
    }


def _chrono(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    dt = time.perf_counter() - t0
    return out, dt


def evaluer_condition(condition: str) -> dict:
    journal: list[str] = []
    t0 = time.perf_counter()
    train = generer_jeu("train", condition, graine_jeu=0)
    val = generer_jeu("val", condition, graine_jeu=0)
    params = calibrer(train, val, condition, journal)
    t_calage = time.perf_counter() - t0
    del train, val

    # Recalcul léger des statistiques train pour Wiener / soustraction spectrale
    # (les PSD ne sont pas stockées dans le JSON de paramètres)
    train = generer_jeu("train", condition, graine_jeu=0)
    from systeme.calage import ajuster_statistiques
    st = ajuster_statistiques(train)
    del train
    P = np.array(st["psd_propre"])
    B = np.array(st["psd_bruit"])
    mag_b = np.array(st["mag_bruit_moy"])

    e1 = params["etape1"]
    e2 = params["etape2"]
    e3 = params["etape3"]
    a2 = np.array(e2["a"])

    methodes = {
        "wiener": lambda y: wiener_spectral(y, P, B),
        "kalman_scalaire": lambda y: kalman_scalaire(y, params["kalman_scalaire"]["q"], params["kalman_scalaire"]["r"]),
        "soustraction_spectrale": lambda y: soustraction_spectrale(
            y, mag_b, params["soustraction_spectrale"]["alpha"], params["soustraction_spectrale"]["beta"]
        ),
        "ondelettes_dur": lambda y: ondelettes_atrous(y, params["ondelettes_dur"]["niveaux"], params["ondelettes_dur"]["k"], "dur"),
        "ondelettes_doux": lambda y: ondelettes_atrous(y, params["ondelettes_doux"]["niveaux"], params["ondelettes_doux"]["k"], "doux"),
        "savgol": lambda y: savgol(y, params["savgol"]["fenetre"], params["savgol"]["ordre"]),
        "lms": lambda y: lms_predictif(y, params["lms"]["ordre"], params["lms"]["mu"]),
    }

    par_graine: dict[str, list[dict]] = {k: [] for k in list(methodes) + ["etape1", "etape1+2", "systeme_3_etapes"]}
    chrono_ms: dict[str, list[float]] = {k: [] for k in list(methodes) + ["etape1", "etape2", "etape3", "systeme_total"]}
    snr_entree_par_graine = []

    for graine in GRAINES_TEST:
        test = generer_jeu("test", condition, graine_jeu=graine)
        propre, bruite, snr_in = test["propre"], test["bruite"], test["snr_entree"]
        N = propre.shape[0]
        snr_entree_par_graine.append(float(np.mean(snr_in)))

        def noter(nom, est, dt):
            d = _stats(propre, bruite, est, snr_in)
            d["graine_test"] = graine
            d["n_segments"] = int(N)
            d["temps_ms_par_segment"] = 1000.0 * dt / N
            par_graine[nom].append(d)
            if nom in chrono_ms:
                chrono_ms[nom].append(1000.0 * dt / N)

        for nom, fn in methodes.items():
            est, dt = _chrono(fn, bruite)
            noter(nom, est, dt)

        # système : chrono par étape sur le même lot
        y1, dt1 = _chrono(etape1_impulsions, bruite, e1["fenetre"], e1["k"])
        noter("etape1", y1, dt1)
        if e2["mode"] == "global":
            y2, dt2 = _chrono(etape2_predictive, y1, a2, e2["q"], e2["r"])
        else:
            y2, dt2 = _chrono(etape2_predictive_locale, y1, e2["ordre"], e2["r"])
        noter("etape1+2", y2, dt2)  # temps = étape 2 seule ; voir systeme_total
        y3, dt3 = _chrono(etape3_raffinement, y2, a2, e3["lam"])
        noter("systeme_3_etapes", y3, dt3)
        # temps cumulés
        par_graine["etape1+2"][-1]["temps_ms_par_segment"] = 1000.0 * (dt1 + dt2) / N
        par_graine["systeme_3_etapes"][-1]["temps_ms_par_segment"] = 1000.0 * (dt1 + dt2 + dt3) / N
        chrono_ms["etape1"].append(1000.0 * dt1 / N)
        chrono_ms["etape2"].append(1000.0 * dt2 / N)
        chrono_ms["etape3"].append(1000.0 * dt3 / N)
        chrono_ms["systeme_total"].append(1000.0 * (dt1 + dt2 + dt3) / N)

    # agrégation sur les graines
    resultats = {}
    for nom, liste in par_graine.items():
        gains = [d["gain_snr_db_moy"] for d in liste]
        resultats[nom] = {
            "par_graine": liste,
            "gain_snr_db_moy_sur_graines": float(np.mean(gains)),
            "gain_snr_db_ecart_type_entre_graines": float(np.std(gains)),
            "snr_sortie_db_moy_sur_graines": float(np.mean([d["snr_sortie_db_moy"] for d in liste])),
            "rmse_moy_sur_graines": float(np.mean([d["rmse_moy"] for d in liste])),
            "temps_ms_par_segment_moy": float(np.mean([d["temps_ms_par_segment"] for d in liste])),
        }

    out = {
        "condition": condition,
        "protocole": {
            "n_ech": N_ECH,
            "tailles": TAILLES,
            "graines_test": list(GRAINES_TEST),
            "duree_calage_s": t_calage,
        },
        "snr_entree_db_moyen_par_graine": snr_entree_par_graine,
        "calage": serialisable(params),
        "journal_calage": journal,
        "temps_ms_par_segment": {k: float(np.mean(v)) for k, v in chrono_ms.items()},
        "resultats": resultats,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    args = ap.parse_args()
    DOSSIER_RES.mkdir(parents=True, exist_ok=True)
    for cond in args.conditions:
        t0 = time.perf_counter()
        out = evaluer_condition(cond)
        chemin = DOSSIER_RES / f"{cond}.json"
        chemin.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        r = out["resultats"]
        print(f"[{cond}] {time.perf_counter()-t0:.1f}s | "
              f"systeme={r['systeme_3_etapes']['gain_snr_db_moy_sur_graines']:+.3f} dB "
              f"e1={r['etape1']['gain_snr_db_moy_sur_graines']:+.3f} "
              f"e1+2={r['etape1+2']['gain_snr_db_moy_sur_graines']:+.3f} "
              f"wiener={r['wiener']['gain_snr_db_moy_sur_graines']:+.3f} "
              f"savgol={r['savgol']['gain_snr_db_moy_sur_graines']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
