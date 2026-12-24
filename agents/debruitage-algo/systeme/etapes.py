"""Système algorithmique prédictif de débruitage en 3 étapes.

Étape 1 (grossière) : retrait des impulsions par écart à un médian glissant
                     (détecteur de Hampel, seuil sur écart absolu robuste).
Étape 2 (prédictive) : modèle AR(p) calé sur le signal propre du train,
                     filtre de Kalman à gain stationnaire (équation de DARE)
                     qui prédit l'échantillon suivant et corrige avec l'observation.
Étape 3 (raffinement) : seuillage doux de l'erreur de prédiction AR du signal
                     issu de l'étape 2 (sigma estimé par MAD de l'erreur).

Toutes les fonctions sont vectorisées sur des lots (N, n).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are, solve_toeplitz
from scipy.ndimage import median_filter


def _en_2d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    return y[None, :] if y.ndim == 1 else y


# ---------------------------------------------------------------- étape 1
def etape1_impulsions(y: np.ndarray, fenetre: int, k: float) -> np.ndarray:
    """Retire les échantillons aberrants par rapport au médian glissant.

    Seuil : |y - median(y, fenetre)| > k * 1.4826 * MAD(|y - median|).
    Les échantillons détectés sont remplacés par le médian glissant.
    """
    y = _en_2d(y)
    m = median_filter(y, size=(1, int(fenetre)), mode="nearest")
    ecart = np.abs(y - m)
    mad = np.median(ecart, axis=-1, keepdims=True)
    sigma = 1.4826 * mad + 1e-12
    masque = ecart > k * sigma
    return np.where(masque, m, y)


# ---------------------------------------------------------------- étape 2
def ajuster_ar(propre: np.ndarray, ordre: int) -> tuple[np.ndarray, float]:
    """Calage AR(p) par Yule-Walker sur la moyenne des autocorrélations du train.

    Retourne (a, q) : a = [a1..ap] tel que x_t ~ a1 x_{t-1} + ... + ap x_{t-p},
    q = variance de l'innovation (bruit de processus du modèle AR).
    """
    propre = _en_2d(propre)
    N, n = propre.shape
    p = int(ordre)
    # autocorrélation moyenne non biaisée r[k] = E[x_t x_{t-k}]
    r = np.empty(p + 1, dtype=np.float64)
    for k in range(p + 1):
        if k == 0:
            r[0] = np.mean(propre ** 2)
        else:
            r[k] = np.mean(propre[:, k:] * propre[:, :-k])
    a = solve_toeplitz(r[:p], r[1:p + 1])
    q = float(max(r[0] - np.dot(a, r[1:p + 1]), 1e-8))
    return a, q


def r_predictif(y: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Prédiction causale AR : out[:, t] = a . y[:, t-1..t-p] pour t >= p."""
    y = _en_2d(y)
    p = a.size
    out = y.copy()
    if y.shape[-1] > p:
        fen = np.lib.stride_tricks.sliding_window_view(y, p, axis=-1)[:, :, ::-1]
        pred = fen @ a  # pred[:, j] prédit y[:, j+p]
        out[:, p:] = pred[:, : y.shape[-1] - p]
    return out


def gain_kalman_ar(a: np.ndarray, q: float, r: float) -> np.ndarray:
    """Gain de Kalman stationnaire (p,) pour l'état AR(p)."""
    p = a.size
    A = np.zeros((p, p), dtype=np.float64)
    A[0, :] = a
    if p > 1:
        A[1:, :-1] = np.eye(p - 1)
    Q = np.zeros((p, p), dtype=np.float64)
    Q[0, 0] = max(q, 1e-12)
    C = np.zeros((p, 1), dtype=np.float64)
    C[0, 0] = 1.0
    R = np.array([[max(r, 1e-12)]], dtype=np.float64)
    P = solve_discrete_are(A.T, C, Q, R)
    K = (P @ C).ravel() / float((C.T @ P @ C + R)[0, 0])
    return K


def etape2_predictive(y: np.ndarray, a: np.ndarray, q: float, r: float) -> np.ndarray:
    """Filtre de Kalman stationnaire à modèle AR(p) (état [x_t..x_{t-p+1}]).

    À chaque t : prédiction A @ état, innovation y_t - prédiction, correction
    par le gain K. Le signal estimé est l'état filtré x_t.
    """
    y = _en_2d(y)
    N, n = y.shape
    p = a.size
    A = np.zeros((p, p), dtype=np.float64)
    A[0, :] = a
    if p > 1:
        A[1:, :-1] = np.eye(p - 1)
    K = gain_kalman_ar(a, q, r)
    out = np.empty_like(y)
    etat = np.zeros((N, p), dtype=np.float64)
    for t in range(n):
        pred = etat @ A.T
        nu = y[:, t] - pred[:, 0]
        etat = pred + nu[:, None] * K[None, :]
        out[:, t] = etat[:, 0]
    return out


def etape2_predictive_locale(y: np.ndarray, ordre: int, r: float) -> np.ndarray:
    """Étape 2 avec LPC estimé segment par segment sur le signal débruité y.

    Pour chaque segment : Yule-Walker AR(p) sur y, innovation q, puis filtre
    de Kalman stationnaire (gain DARE) avec la variance de bruit r (calée sur
    le train). Plus coûteux que le modèle global, mais adapté au segment.
    """
    y = _en_2d(y)
    N, n = y.shape
    out = np.empty_like(y)
    for i in range(N):
        a, q = ajuster_ar(y[i:i + 1], ordre)
        out[i:i + 1] = etape2_predictive(y[i:i + 1], a, q, r)
    return out


# ---------------------------------------------------------------- étape 3
def etape3_raffinement(x2: np.ndarray, a: np.ndarray, lam: float) -> np.ndarray:
    """Seuillage doux de l'erreur de prédiction AR du signal x2.

    pred[t] = a . x2[t-1..t-p], resid = x2 - pred, sigma = MAD(resid)*1.4826.
    resid_retreci = sign(resid) * max(|resid| - lam*sigma, 0).
    Sortie : x3[t] = pred[t] + resid_retreci[t] (x2 inchangé sur t < p).
    """
    x2 = _en_2d(x2)
    N, n = x2.shape
    p = a.size
    out = x2.copy()
    if n > p:
        fen = np.lib.stride_tricks.sliding_window_view(x2, p, axis=-1)[:, :, ::-1]
        pred = (fen @ a)[:, : n - p]  # pred[:, j] prédit x2[:, j+p], j=0..n-p-1
        resid = x2[:, p:] - pred
        med = np.median(resid, axis=-1, keepdims=True)
        sigma = 1.4826 * np.median(np.abs(resid - med), axis=-1, keepdims=True) + 1e-12
        shrink = np.sign(resid) * np.maximum(np.abs(resid) - lam * sigma, 0.0)
        out[:, p:] = pred + shrink
    return out
