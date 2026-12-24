"""Banc de signaux 1-D synthetiques deterministe pour le chantier debruitage-neural.

Spec (comparable au volet algorithmique) :
- N = 1024 echantillons, fs = 1.0
- signal propre = 2 a 4 sinusoides (frequences/phases/amplitudes aleatoires)
  + derive lente + transitoires eventuels (sauts ou impulsions), normalise a RMS = 1
- bruit gaussien a SNR 0, 5, 10 dB ; bruit impulsif ; bruit mixte (gaussien + impulsif)
  (impulsif et mixte fixes a SNR nominal 5 dB)
- splits disjoints par construction (RNG independant par segment, derive de
  [split, condition, graine_test, index]) : train 2000 / val 400 / test 400 par condition
"""
import numpy as np

N = 1024
CONDITIONS = ["gauss_0", "gauss_5", "gauss_10", "impulsif", "mixte"]
# SNR nominal (dB) de chaque condition ; impulsif et mixte sont fixes a 5 dB
NOMINAL_SNR = {"gauss_0": 0.0, "gauss_5": 5.0, "gauss_10": 10.0, "impulsif": 5.0, "mixte": 5.0}
SPLITS = {"train": 2000, "val": 400, "test": 400}
SPLIT_ID = {"train": 1, "val": 2, "test": 3}
BASE_SEED = 20261224


def segment_rng(split, cond, test_seed, idx):
    if split == "test":
        return np.random.default_rng([BASE_SEED, SPLIT_ID[split], CONDITIONS.index(cond), test_seed, idx])
    return np.random.default_rng([BASE_SEED, SPLIT_ID[split], CONDITIONS.index(cond), 0, idx])


def make_clean(rng):
    """Signal propre : 2-4 sinusoides + derive lente + transitoires eventuels, RMS = 1."""
    n = np.arange(N, dtype=np.float64)
    k = int(rng.integers(2, 5))
    freqs = []
    tries = 0
    while len(freqs) < k and tries < 1000:
        f = rng.uniform(0.01, 0.22)  # cycles/echantillon
        if all(abs(f - g) > 0.015 for g in freqs):
            freqs.append(f)
        tries += 1
    sig = np.zeros(N, dtype=np.float64)
    for f in freqs:
        amp = rng.uniform(0.5, 1.5)
        ph = rng.uniform(0.0, 2.0 * np.pi)
        sig += amp * np.sin(2.0 * np.pi * f * n + ph)
    sig /= np.std(sig) + 1e-12

    # derive lente : rampe lineaire + sinusoide tres basse frequence + offset
    ramp = np.linspace(-1.0, 1.0, N)
    drift = rng.uniform(-0.3, 0.3) * ramp
    f_d = rng.uniform(0.001, 0.005)
    drift += rng.uniform(0.1, 0.4) * np.cos(2.0 * np.pi * f_d * n + rng.uniform(0.0, 2.0 * np.pi))
    drift += rng.uniform(-0.2, 0.2)
    sig = sig + drift

    # transitoires : probabilite 0.5, 1 a 3 evenements (saut ou impulsion)
    if rng.random() < 0.5:
        n_ev = int(rng.integers(1, 4))
        for _ in range(n_ev):
            pos = int(rng.integers(40, N - 40))
            amp = rng.uniform(0.6, 2.0) * rng.choice([-1.0, 1.0])
            if rng.random() < 0.5:
                # saut : echelon d'une duree de 64 a 300 echantillons
                dur = int(rng.integers(64, 301))
                end = min(N, pos + dur)
                sig[pos:end] += amp
            else:
                # impulsion : cloche gaussienne de largeur 2 a 4 echantillons
                width = rng.uniform(2.0, 4.0)
                lo, hi = max(0, pos - 20), min(N, pos + 21)
                idx = np.arange(lo, hi) - pos
                sig[lo:hi] += amp * np.exp(-0.5 * (idx / width) ** 2)

    sig -= np.mean(sig)
    sig /= np.sqrt(np.mean(sig ** 2)) + 1e-12
    return sig


def _impulsive_raw(rng):
    """Traine d'impulsions parcimonieuses : 1,5 a 4,5 % des echantillons, amplitudes exponentielles."""
    n_imp = int(rng.integers(15, 46))
    pos = rng.choice(N, size=n_imp, replace=False)
    raw = np.zeros(N, dtype=np.float64)
    raw[pos] = rng.choice([-1.0, 1.0], size=n_imp) * rng.exponential(scale=1.0, size=n_imp)
    raw -= np.mean(raw)
    raw /= np.sqrt(np.mean(raw ** 2)) + 1e-12
    return raw


def add_noise(clean, rng, cond):
    """Ajoute le bruit de la condition. Retourne (noisy, noise). Le bruit est cale sur le SNR nominal."""
    rms = np.sqrt(np.mean(clean ** 2))
    snr_db = NOMINAL_SNR[cond]
    sigma = 10.0 ** (-snr_db / 20.0) * rms
    if cond.startswith("gauss"):
        noise = rng.normal(0.0, sigma, N)
    elif cond == "impulsif":
        noise = sigma * (rng.choice([-1.0, 1.0], size=1)[0] * _impulsive_raw(rng))
    elif cond == "mixte":
        g = rng.normal(0.0, 1.0, N)
        g /= np.sqrt(np.mean(g ** 2)) + 1e-12
        noise = sigma * (np.sqrt(0.6) * g + np.sqrt(0.4) * _impulsive_raw(rng))
    else:
        raise ValueError(cond)
    return clean + noise, noise


def make_segment(split, cond, test_seed, idx):
    rng = segment_rng(split, cond, test_seed, idx)
    clean = make_clean(rng)
    noisy, noise = add_noise(clean, rng, cond)
    return clean.astype(np.float32), noisy.astype(np.float32)


def make_dataset(split, cond, test_seed=0):
    """Retourne (clean, noisy) de forme (n, N), float32."""
    n = SPLITS[split]
    clean = np.empty((n, N), dtype=np.float32)
    noisy = np.empty((n, N), dtype=np.float32)
    for i in range(n):
        c, y = make_segment(split, cond, test_seed, i)
        clean[i] = c
        noisy[i] = y
    return clean, noisy
