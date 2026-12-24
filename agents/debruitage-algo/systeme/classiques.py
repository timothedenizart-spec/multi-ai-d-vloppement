"""Méthodes classiques de débruitage, vectorisées sur des lots de segments.

Toutes prennent y de forme (N, n) et renvoient (N, n). Les paramètres
calés sur le train sont passés explicitement ; aucun état global.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import savgol_filter

_B3 = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0


def wiener_spectral(y: np.ndarray, psd_propre: np.ndarray, psd_bruit: np.ndarray) -> np.ndarray:
    """Filtre de Wiener stationnaire dans le domaine FFT (sur le segment entier)."""
    y = np.atleast_2d(y)
    n = y.shape[-1]
    Y = np.fft.rfft(y, axis=-1)
    H = psd_propre / (psd_propre + psd_bruit + 1e-12)
    return np.fft.irfft(Y * H, n=n, axis=-1)


def soustraction_spectrale(
    y: np.ndarray, mag_bruit_moy: np.ndarray, alpha: float, beta: float
) -> np.ndarray:
    """Soustraction spectrale de magnitude (FFT segment entier), plancher beta."""
    y = np.atleast_2d(y)
    n = y.shape[-1]
    Y = np.fft.rfft(y, axis=-1)
    mag = np.abs(Y)
    ph = Y / (mag + 1e-12)
    mag2 = np.maximum(mag - alpha * mag_bruit_moy[None, :], beta * mag)
    return np.fft.irfft(mag2 * ph, n=n, axis=-1)


def _atrous(y: np.ndarray, niveaux: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Transformée en ondelettes à trous (filtre B3 spline dilaté), ax -1."""
    c = y
    details = []
    for j in range(1, niveaux + 1):
        d = 2 ** (j - 1)
        kernel = np.zeros(4 * d + 1, dtype=np.float64)
        kernel[::d] = _B3
        c_suiv = convolve1d(c, kernel, axis=-1, mode="reflect")
        details.append(c - c_suiv)
        c = c_suiv
    return c, details


def ondelettes_atrous(y: np.ndarray, niveaux: int, k: float, mode: str = "doux") -> np.ndarray:
    """Seuillage d'ondelettes à trous (stationnaire), sigma estimé par MAD du détail fin."""
    y = np.atleast_2d(y)
    n = y.shape[-1]
    c, details = _atrous(y, niveaux)
    w1 = details[0]
    med = np.median(w1, axis=-1, keepdims=True)
    sigma = 1.4826 * np.median(np.abs(w1 - med), axis=-1, keepdims=True) + 1e-12
    seuil = k * sigma * np.sqrt(2.0 * np.log(n))
    out = c.copy()
    for w in details:
        if mode == "dur":
            out = out + np.where(np.abs(w) > seuil, w, 0.0)
        elif mode == "doux":
            out = out + np.sign(w) * np.maximum(np.abs(w) - seuil, 0.0)
        else:
            raise ValueError(mode)
    return out


def savgol(y: np.ndarray, fenetre: int, ordre: int) -> np.ndarray:
    """Lissage de Savitzky-Golay sur l'axe -1."""
    y = np.atleast_2d(y)
    return savgol_filter(y, window_length=int(fenetre), polyorder=int(ordre), axis=-1, mode="interp")


def kalman_scalaire(y: np.ndarray, q: float, r: float) -> np.ndarray:
    """Filtre de Kalman scalaire (marche aléatoire + bruit d'observation)."""
    y = np.atleast_2d(y)
    N, n = y.shape
    out = np.empty_like(y)
    x = y[:, 0].copy()
    P = float(q + r)
    for t in range(n):
        P = P + q
        K = P / (P + r)
        x = x + K * (y[:, t] - x)
        P = (1.0 - K) * P
        out[:, t] = x
    return out


def lms_predictif(y: np.ndarray, ordre: int, mu: float) -> np.ndarray:
    """LMS normalisé prédictif (rehausseur de raies) : y_hat[t] = w . y[t-1..t-P]."""
    y = np.atleast_2d(y)
    N, n = y.shape
    p = int(ordre)
    out = np.empty_like(y)
    out[:, :p] = y[:, :p]
    w = np.zeros((N, p), dtype=np.float64)
    # initialisation : filtre passe-tout (prédiction = dernier échantillon)
    w[:, 0] = 1.0
    eps = 1e-8
    for t in range(p, n):
        hist = y[:, t - p:t][:, ::-1]
        yhat = np.sum(w * hist, axis=-1)
        e = y[:, t] - yhat
        out[:, t] = yhat
        norme = np.sum(hist ** 2, axis=-1) + eps
        w += (mu * e / norme)[:, None] * hist
    return out
