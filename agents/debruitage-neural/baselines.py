"""Debruiteurs classiques simples sur le meme banc : mediane, ondelettes db4 a seuillage doux, Wiener spectral."""
import numpy as np
from scipy.ndimage import median_filter

# Filtre echelle Daubechies-4 orthonormal (4 coefficients)
DB4_H = np.array([0.4829629131445341, 0.8365163037378079, 0.22414386804201339, -0.12940952255126037])
DB4_G = np.array([DB4_H[3], -DB4_H[2], DB4_H[1], -DB4_H[0]])  # filtre passe-haut


def sigma_mad_diff4(y):
    """Estimation robuste de l'ecart-type du bruit : MAD de la difference d'ordre 4
    d[n] = y[n+4] - 4y[n+3] + 6y[n+2] - 4y[n+1] + y[n], normalisee par 0.6745*sqrt(70).
    (filtre passe-haut qui supprime presque tout le signal utile : sinusoides <= 0.22 cycle/echantillon)."""
    y = np.asarray(y, dtype=np.float64)
    d = y[..., 4:] - 4.0 * y[..., 3:-1] + 6.0 * y[..., 2:-2] - 4.0 * y[..., 1:-3] + y[..., :-4]
    return np.median(np.abs(d), axis=-1) / 0.6745 / np.sqrt(70.0)


def median_denoise(y, size=5):
    """Filtre median, taille 5, bords reflechis. Entree (..., N) -> sortie (..., N)."""
    work = np.atleast_2d(np.asarray(y, dtype=np.float64))
    out = median_filter(work, size=(1, size), mode="reflect")
    return out.reshape(np.shape(y)).astype(np.float32)


def _db4_analysis(x, h=DB4_H):
    """Un niveau d'analyse db4 periodique : x (B, n) -> (approx (B, n/2), detail (B, n/2))."""
    B, n = x.shape
    m = n // 2
    idx = (2 * np.arange(m)) % n
    a = np.zeros((B, m), dtype=np.float64)
    d = np.zeros((B, m), dtype=np.float64)
    g = DB4_G
    for k in range(4):
        seg = x[:, (idx + k) % n]
        a += seg * h[k]
        d += seg * g[k]
    return a, d


def _db4_synthesis(a, d, h=DB4_H):
    """Un niveau de synthese (adjointe de l'analyse) : (B, m) x2 -> (B, 2m)."""
    B, m = a.shape
    n = 2 * m
    y = np.zeros((B, n), dtype=np.float64)
    idx = (2 * np.arange(m)) % n
    g = DB4_G
    for k in range(4):
        pos = (idx + k) % n
        # add.at gere les recouvrements circulaires
        np.add.at(y.T, pos, (a * h[k] + d * g[k]).T)
    return y


def wavelet_soft_denoise(y, levels=4):
    """Ondelettes Daubechies-4 orthonormales (periodiques), 4 niveaux, seuillage doux universel
    lambda = sigma_hat * sqrt(2 ln N) sur tous les details, sigma_hat = MAD de la difference d'ordre 4.
    Entree (..., N) -> sortie (..., N)."""
    y = np.asarray(y, dtype=np.float64)
    y2 = np.atleast_2d(y)
    B, N = y2.shape
    sigma = sigma_mad_diff4(y2)  # (B,)
    lam = sigma * np.sqrt(2.0 * np.log(N))  # (B,)

    approx = y2.copy()
    details = []
    n = N
    for _ in range(levels):
        if n % 2 != 0 or n < 8:
            break
        approx, d = _db4_analysis(approx)
        details.append(d)
        n //= 2
    for d in details:
        l = lam[:, None]
        d[:] = np.sign(d) * np.maximum(np.abs(d) - l, 0.0)  # seuillage doux
    for d in reversed(details):
        approx = _db4_synthesis(approx, d)
    return approx.reshape(np.shape(y)).astype(np.float32)


def wiener_spectral_denoise(y):
    """Filtre de Wiener dans le domaine frequentiel (non oracle) :
    sigma^2 estime par MAD de la difference d'ordre 4, densite spectrale de puissance du signal
    estimee par lissage gaussien du periodogramme du signal bruite moins sigma^2, bornee.
    Entree (..., N) -> sortie (..., N)."""
    y = np.asarray(y, dtype=np.float64)
    y2 = np.atleast_2d(y)
    B, N = y2.shape
    sigma = sigma_mad_diff4(y2)
    noise_var = sigma ** 2  # (B,)
    Y = np.fft.rfft(y2, axis=-1)  # (B, F)
    P = np.abs(Y) ** 2 / N
    # lissage circulaire gaussien du periodogramme (fenetre ~ 17 bins)
    k = np.arange(-8, 9)
    w = np.exp(-0.5 * (k / 3.0) ** 2)
    w /= w.sum()
    Pp = np.pad(P, ((0, 0), (8, 8)), mode="reflect")
    Ps = np.apply_along_axis(lambda row: np.convolve(row, w, mode="valid"), 1, Pp)
    noise_psd = noise_var[:, None] * 1.0  # bruit blanc : puissance attendue sigma^2 par bin de |Y|^2/N
    S = np.maximum(Ps - noise_psd, 0.02 * noise_psd)
    H = S / (S + noise_psd)
    out = np.fft.irfft(H * Y, n=N, axis=-1)
    return out.reshape(np.shape(y)).astype(np.float32)


CLASSICAL = {
    "mediane": lambda y: median_denoise(y, size=5),
    "ondelettes_db4_doux": lambda y: wavelet_soft_denoise(y, levels=4),
    "wiener_spectral": wiener_spectral_denoise,
}
