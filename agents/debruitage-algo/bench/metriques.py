"""Métriques de débruitage, vectorisées sur le dernier axe."""
from __future__ import annotations

import numpy as np


def snr_db(reference: np.ndarray, estimation: np.ndarray, eps: float = 1e-30) -> np.ndarray:
    """SNR en dB par segment (axe -1), = 10 log10(P_ref / P_erreur)."""
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimation, dtype=np.float64)
    p_ref = np.sum(ref ** 2, axis=-1)
    p_err = np.sum((ref - est) ** 2, axis=-1)
    return 10.0 * np.log10((p_ref + eps) / (p_err + eps))


def rmse(reference: np.ndarray, estimation: np.ndarray) -> np.ndarray:
    """RMSE par segment (axe -1)."""
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimation, dtype=np.float64)
    return np.sqrt(np.mean((ref - est) ** 2, axis=-1))


def gain_snr_db(reference: np.ndarray, bruite: np.ndarray, estimation: np.ndarray) -> np.ndarray:
    """Gain de SNR en dB par segment = SNR_sortie - SNR_entrée."""
    return snr_db(reference, estimation) - snr_db(reference, bruite)
