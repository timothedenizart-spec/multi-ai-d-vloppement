"""Calage (« entraînement ») des paramètres sur train + sélection sur validation.

- ajustement des statistiques sur train : spectres moyens (Wiener, soustraction
  spectrale), variances de bruit, coefficients AR et variances d'innovation.
- sélection des hyperparamètres sur validation : grille par méthode / par étape.
Tout est déterministe, aucun état caché. Les paramètres retournés sont des
dicts Python purs, sérialisables en JSON.
"""
from __future__ import annotations

import numpy as np

from .classiques import (
    kalman_scalaire,
    lms_predictif,
    ondelettes_atrous,
    savgol,
    soustraction_spectrale,
    wiener_spectral,
)
from .etapes import (
    ajuster_ar,
    etape1_impulsions,
    etape2_predictive,
    etape2_predictive_locale,
    etape3_raffinement,
)
from bench.metriques import snr_db

ORDRES_AR = (4, 6, 8, 12, 16, 24, 32)
ORDRES_AR_LOCAL = (8, 12, 16)
GRILLE_ETAPE1_FEN = (5, 7, 9)
GRILLE_ETAPE1_K = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
GRILLE_WAVELET_K = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0)
NIVEAUX_WAVELET = 4
GRILLE_SG_FEN = (7, 11, 15, 21, 31, 41, 51)
GRILLE_SG_ORDRE = (2, 3, 4)
GRILLE_LMS_P = (8, 16, 32, 64)
GRILLE_LMS_MU = (0.005, 0.01, 0.02, 0.05)
GRILLE_SS_ALPHA = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
GRILLE_SS_BETA = (0.01, 0.02, 0.05, 0.1)
GRILLE_ETAPE3_LAM = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def _score(ref, bruite, est):
    """SNR moyen de sortie et gain moyen (dB) sur un lot de validation."""
    s = snr_db(ref, est)
    s_in = snr_db(ref, bruite)
    return float(np.mean(s)), float(np.mean(s - s_in))


def ajuster_statistiques(train: dict) -> dict:
    """Statistiques ajustées sur le train uniquement."""
    propre, bruit = train["propre"], train["bruit"]
    n = propre.shape[-1]
    P = np.mean(np.abs(np.fft.rfft(propre, axis=-1)) ** 2, axis=0) / n
    B = np.mean(np.abs(np.fft.rfft(bruit, axis=-1)) ** 2, axis=0) / n
    mag_bruit = np.mean(np.abs(np.fft.rfft(bruit, axis=-1)), axis=0)

    var_bruit = float(np.mean(np.var(bruit, axis=-1)))
    var_bruit_propre = float(np.mean((bruit - np.mean(bruit, axis=-1, keepdims=True)) ** 2))
    # bruit de processus du modèle local-level : variance des différences / 2
    q_scal = float(np.var(np.diff(propre, axis=-1)) / 2.0)

    ar = {}
    for p in ORDRES_AR:
        a, q = ajuster_ar(propre, p)
        ar[p] = {"a": [float(v) for v in a], "q": q}

    return {
        "psd_propre": P.tolist(),
        "psd_bruit": B.tolist(),
        "mag_bruit_moy": mag_bruit.tolist(),
        "var_bruit": var_bruit,
        "var_bruit_centree": var_bruit_propre,
        "q_kalman_scalaire": q_scal,
        "ar": ar,
    }


def calibrer(
    train: dict, val: dict, condition: str, journal: list[str] | None = None
) -> dict:
    """Calage complet : paramètres figés + tableaux de sélection (validation)."""
    if journal is None:
        journal = []
    st = ajuster_statistiques(train)
    P = np.array(st["psd_propre"])
    B = np.array(st["psd_bruit"])
    mag_b = np.array(st["mag_bruit_moy"])
    prop_val, bruite_val = val["propre"], val["bruite"]

    params: dict = {"condition": condition}

    # ---------------- classiques ----------------
    # Wiener (aucun hyperparamètre)
    s_w, g_w = _score(prop_val, bruite_val, wiener_spectral(bruite_val, P, B))
    params["wiener"] = {}
    journal.append(f"wiener: SNR_val={s_w:.3f} gain={g_w:.3f} (aucun param)")

    # Soustraction spectrale
    meilleur = (-np.inf, None)
    for alpha in GRILLE_SS_ALPHA:
        for beta in GRILLE_SS_BETA:
            s, g = _score(prop_val, bruite_val, soustraction_spectrale(bruite_val, mag_b, alpha, beta))
            if g > meilleur[0]:
                meilleur = (g, {"alpha": alpha, "beta": beta, "gain_val": g})
    params["soustraction_spectrale"] = meilleur[1]
    journal.append(f"soustraction_spectrale: {meilleur[1]}")

    # Ondelettes dur / doux
    for mode in ("dur", "doux"):
        meilleur = (-np.inf, None)
        for k in GRILLE_WAVELET_K:
            s, g = _score(prop_val, bruite_val, ondelettes_atrous(bruite_val, NIVEAUX_WAVELET, k, mode))
            if g > meilleur[0]:
                meilleur = (g, {"k": k, "niveaux": NIVEAUX_WAVELET, "gain_val": g})
        params[f"ondelettes_{mode}"] = meilleur[1]
        journal.append(f"ondelettes_{mode}: {meilleur[1]}")

    # Savitzky-Golay
    meilleur = (-np.inf, None)
    for fen in GRILLE_SG_FEN:
        for ordre in GRILLE_SG_ORDRE:
            if ordre >= fen:
                continue
            s, g = _score(prop_val, bruite_val, savgol(bruite_val, fen, ordre))
            if g > meilleur[0]:
                meilleur = (g, {"fenetre": fen, "ordre": ordre, "gain_val": g})
    params["savgol"] = meilleur[1]
    journal.append(f"savgol: {meilleur[1]}")

    # LMS adaptatif
    meilleur = (-np.inf, None)
    for p in GRILLE_LMS_P:
        for mu in GRILLE_LMS_MU:
            s, g = _score(prop_val, bruite_val, lms_predictif(bruite_val, p, mu))
            if g > meilleur[0]:
                meilleur = (g, {"ordre": p, "mu": mu, "gain_val": g})
    params["lms"] = meilleur[1]
    journal.append(f"lms: {meilleur[1]}")

    # Kalman scalaire
    q_sc = st["q_kalman_scalaire"]
    r_sc = st["var_bruit_centree"]
    s_k, g_k = _score(prop_val, bruite_val, kalman_scalaire(bruite_val, q_sc, r_sc))
    params["kalman_scalaire"] = {"q": q_sc, "r": r_sc}
    journal.append(f"kalman_scalaire: SNR_val={s_k:.3f} gain={g_k:.3f} q={q_sc:.5g} r={r_sc:.5g}")

    # ---------------- système en étapes ----------------
    # Étape 1 : médian glissant + seuil de Hampel (sélection sur SNR étape 1)
    meilleur = (-np.inf, None)
    for fen in GRILLE_ETAPE1_FEN:
        for k in GRILLE_ETAPE1_K:
            y1 = etape1_impulsions(bruite_val, fen, k)
            s = float(np.mean(snr_db(prop_val, y1)))
            if s > meilleur[0]:
                meilleur = (s, {"fenetre": fen, "k": k, "snr_val_etape1": s})
    params["etape1"] = meilleur[1]
    journal.append(f"etape1: {meilleur[1]}")
    y1_val = etape1_impulsions(bruite_val, meilleur[1]["fenetre"], meilleur[1]["k"])
    y1_train = etape1_impulsions(train["bruite"], meilleur[1]["fenetre"], meilleur[1]["k"])
    r_etape2 = float(np.mean((y1_train - train["propre"]) ** 2))

    # Étape 2 : mode (AR global du train / LPC local par segment) et ordre
    # choisis sur le SNR après étape 2 (validation)
    meilleur = (-np.inf, None)
    for p in ORDRES_AR:
        a = np.array(st["ar"][p]["a"])
        q = st["ar"][p]["q"]
        y2 = etape2_predictive(y1_val, a, q, r_etape2)
        s = float(np.mean(snr_db(prop_val, y2)))
        if s > meilleur[0]:
            meilleur = (s, {"mode": "global", "ordre": p, "snr_val_etape2": s})
    for p in ORDRES_AR_LOCAL:
        y2 = etape2_predictive_locale(y1_val, p, r_etape2)
        s = float(np.mean(snr_db(prop_val, y2)))
        if s > meilleur[0]:
            meilleur = (s, {"mode": "local", "ordre": p, "snr_val_etape2": s})
    p2 = meilleur[1]["ordre"]
    params["etape2"] = {
        "mode": meilleur[1]["mode"],
        "ordre": p2,
        "a": st["ar"][p2]["a"],
        "q": st["ar"][p2]["q"],
        "r": r_etape2,
        "snr_val_etape2": meilleur[1]["snr_val_etape2"],
    }
    journal.append(
        f"etape2: mode={meilleur[1]['mode']} ordre={p2} r={r_etape2:.5g} "
        f"SNR_val={meilleur[1]['snr_val_etape2']:.3f}"
    )

    # Étape 3 : seuillage doux de l'erreur de prédiction (sélection sur validation)
    a2 = np.array(params["etape2"]["a"])
    if params["etape2"]["mode"] == "global":
        y2_val = etape2_predictive(y1_val, a2, params["etape2"]["q"], params["etape2"]["r"])
    else:
        y2_val = etape2_predictive_locale(y1_val, params["etape2"]["ordre"], params["etape2"]["r"])
    meilleur = (-np.inf, None)
    for lam in GRILLE_ETAPE3_LAM:
        y3 = etape3_raffinement(y2_val, a2, lam)
        s = float(np.mean(snr_db(prop_val, y3)))
        if s > meilleur[0]:
            meilleur = (s, {"lam": lam, "snr_val_etape3": s})
    params["etape3"] = meilleur[1]
    journal.append(f"etape3: {meilleur[1]}")

    return params


def serialisable(obj):
    """Convertit récursivement numpy -> types Python natifs."""
    if isinstance(obj, dict):
        return {str(k): serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serialisable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return serialisable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj
