"""Banc déterministe de signaux 1-D synthétiques pour le débruitage.

Signal propre : somme de 2 à 4 sinusoïdes (fréquences, phases, amplitudes
tirées aléatoirement) + dérive lente + transitoires éventuels (sauts ou
impulsions). Bruit : gaussien à SNR 0 / 5 / 10 dB, impulsif, ou mixte
(gaussien 5 dB + impulsif). Segments de 1024 échantillons, jeu train /
validation / test disjoints.

Tout tirage dépend uniquement de (graine_jeu, split, condition, index) via
SeedSequence : le même appel produit toujours le même segment.
"""
from __future__ import annotations

import numpy as np

N_ECH = 1024
TAILLES = {"train": 2000, "val": 400, "test": 400}
CONDITIONS = ("gauss_0db", "gauss_5db", "gauss_10db", "impulsif", "mixte")
GRAINES_TEST = (0, 1, 2)

_CODES_SPLIT = {"train": 11, "val": 22, "test": 33}
_CODES_COND = {c: i for i, c in enumerate(CONDITIONS)}
_SNR_GAUSS = {"gauss_0db": 0.0, "gauss_5db": 5.0, "gauss_10db": 10.0}
_SNR_MIXTE_GAUSS = 5.0


def _rng(graine_jeu: int, split: str, condition: str, index: int) -> np.random.Generator:
    ss = np.random.SeedSequence(
        [int(graine_jeu), _CODES_SPLIT[split], _CODES_COND[condition], int(index)]
    )
    return np.random.default_rng(ss)


def generer_propre(rng: np.random.Generator, n: int = N_ECH) -> np.ndarray:
    """Signal propre de longueur n, normalisé à une puissance moyenne de 1."""
    tn = np.arange(n, dtype=np.float64) / n

    # 2 à 4 sinusoïdes à fréquences distinctes (cycles/échantillon)
    k = int(rng.integers(2, 5))
    freqs: list[float] = []
    while len(freqs) < k:
        f = float(rng.uniform(0.01, 0.25))
        if all(abs(f - g) >= 0.015 for g in freqs):
            freqs.append(f)
    freqs_arr = np.array(freqs)
    amps = rng.uniform(0.35, 1.0, size=k)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=k)
    s = np.zeros(n, dtype=np.float64)
    for f, a, ph in zip(freqs_arr, amps, phases):
        s += a * np.sin(2.0 * np.pi * f * np.arange(n) + ph)
    s /= np.sqrt(np.mean(s ** 2) + 1e-12)

    # Dérive lente : sinusoïde basse fréquence + pente légère
    f_d = float(rng.uniform(0.001, 0.008))
    a_d = float(rng.uniform(0.15, 0.45))
    ph_d = float(rng.uniform(0.0, 2.0 * np.pi))
    pente = float(rng.uniform(-0.15, 0.15))
    derive = a_d * np.sin(2.0 * np.pi * f_d * tn + ph_d) + pente * (tn - 0.5)
    s = s + derive

    # Transitoires éventuels : sauts (marche) ou impulsions (1 échantillon)
    if rng.random() < 0.40:
        n_ev = int(rng.integers(1, 3))
        for _ in range(n_ev):
            pos = int(rng.integers(max(1, n // 10), n - n // 10))
            signe = 1.0 if rng.random() < 0.5 else -1.0
            if rng.random() < 0.5:
                amp = signe * float(rng.uniform(0.3, 1.0))
                s[pos:] += amp
            else:
                amp = signe * float(rng.uniform(0.8, 2.5))
                s[pos] += amp

    s /= np.sqrt(np.mean(s ** 2) + 1e-12)
    return s


def generer_bruit(rng: np.random.Generator, propre: np.ndarray, condition: str) -> np.ndarray:
    """Bruit additif de la condition demandée, de même longueur que propre."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition inconnue : {condition}")
    n = propre.size
    psig = float(np.mean(propre ** 2))
    if condition in _SNR_GAUSS:
        snr_cible = _SNR_GAUSS[condition]
        pnoise = psig / (10.0 ** (snr_cible / 10.0))
        return rng.standard_normal(n) * np.sqrt(pnoise)
    if condition == "impulsif":
        bruit = np.zeros(n, dtype=np.float64)
        m = int(rng.integers(5, 13))
        pos = rng.choice(n, size=m, replace=False)
        amp = rng.uniform(3.0, 10.0, size=m) * np.sqrt(psig) * rng.choice([-1.0, 1.0], size=m)
        bruit[pos] = amp
        return bruit
    # mixte : gaussien 5 dB + impulsions
    pnoise = psig / (10.0 ** (_SNR_MIXTE_GAUSS / 10.0))
    bruit = rng.standard_normal(n) * np.sqrt(pnoise)
    m = int(rng.integers(5, 13))
    pos = rng.choice(n, size=m, replace=False)
    bruit[pos] += rng.uniform(2.0, 6.0, size=m) * np.sqrt(psig) * rng.choice([-1.0, 1.0], size=m)
    return bruit


def generer_segment(
    graine_jeu: int, split: str, condition: str, index: int, n: int = N_ECH
) -> dict:
    """Un segment déterministe : propre, bruit, bruité, SNR d'entrée en dB."""
    rng = _rng(graine_jeu, split, condition, index)
    propre = generer_propre(rng, n)
    bruit = generer_bruit(rng, propre, condition)
    bruite = propre + bruit
    snr_in = 10.0 * np.log10(np.sum(propre ** 2) / (np.sum(bruit ** 2) + 1e-30))
    return {
        "propre": propre,
        "bruit": bruit,
        "bruite": bruite,
        "snr_entree_db": float(snr_in),
    }


def generer_jeu(
    split: str,
    condition: str,
    graine_jeu: int = 0,
    taille: int | None = None,
    n: int = N_ECH,
) -> dict:
    """Jeu complet (N, n) : dict propre, bruit, bruite, snr_entree (N,)."""
    if split not in TAILLES:
        raise ValueError(f"split inconnu : {split}")
    N = TAILLES[split] if taille is None else int(taille)
    propre = np.empty((N, n), dtype=np.float64)
    bruit = np.empty((N, n), dtype=np.float64)
    snr = np.empty(N, dtype=np.float64)
    for i in range(N):
        rng = _rng(graine_jeu, split, condition, i)
        p = generer_propre(rng, n)
        b = generer_bruit(rng, p, condition)
        propre[i] = p
        bruit[i] = b
        snr[i] = 10.0 * np.log10(np.sum(p ** 2) / (np.sum(b ** 2) + 1e-30))
    return {"propre": propre, "bruit": bruit, "bruite": propre + bruit, "snr_entree": snr}
