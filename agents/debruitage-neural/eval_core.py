"""Metriques, jeux de test en cache, evaluation d'un modele ou d'une fonction de debruitage."""
import numpy as np
import torch

import signals
from config import TEST_SEEDS

_DATASETS = {}


def test_data(cond, seed):
    key = (cond, seed)
    if key not in _DATASETS:
        _DATASETS[key] = signals.make_dataset("test", cond, test_seed=seed)
    return _DATASETS[key]


def snr_db(clean, est):
    """SNR en dB : 10 log10( sum x^2 / sum (x_hat - x)^2 ), par segment."""
    clean = np.asarray(clean, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)
    num = np.sum(clean ** 2, axis=-1)
    den = np.sum((est - clean) ** 2, axis=-1) + 1e-30
    return 10.0 * np.log10(num / den)


def rmse(clean, est):
    return np.sqrt(np.mean((np.asarray(clean, dtype=np.float64) - np.asarray(est, dtype=np.float64)) ** 2, axis=-1))


@torch.no_grad()
def run_neural(model, noisy, batch=128):
    """Applique x_hat = y - model(y) sur un lot numpy (B, N). Retourne numpy (B, N)."""
    model.eval()
    out = []
    for i in range(0, noisy.shape[0], batch):
        x = torch.from_numpy(noisy[i:i + batch]).unsqueeze(1)  # (B,1,N)
        out.append(model.denoise(x).squeeze(1).numpy())
    return np.concatenate(out, axis=0)


def apply_method(method, noisy):
    """method : 'neural' (modele torch) ou callable numpy."""
    if isinstance(method, torch.nn.Module):
        return run_neural(method, noisy)
    if isinstance(method, str) and method == "identity":
        return noisy
    return np.asarray(method(noisy), dtype=np.float32)


def evaluate_condition(method, cond, seeds=TEST_SEEDS):
    """Evalue sur les graines de test. Metriques par graine (moyenne sur 400 segments), puis
    moyenne et ecart-type (ddof=0) sur les graines."""
    per_seed = {"snr_in": [], "snr_out": [], "gain": [], "rmse": []}
    for seed in seeds:
        clean, noisy = test_data(cond, seed)
        est = apply_method(method, noisy)
        si = snr_db(clean, noisy)
        so = snr_db(clean, est)
        per_seed["snr_in"].append(float(np.mean(si)))
        per_seed["snr_out"].append(float(np.mean(so)))
        per_seed["gain"].append(float(np.mean(so - si)))
        per_seed["rmse"].append(float(np.mean(rmse(clean, est))))

    def stat(vals):
        a = np.asarray(vals, dtype=np.float64)
        return {"moyenne": float(np.mean(a)), "ecart_type": float(np.std(a, ddof=0)), "par_graine": [float(v) for v in a]}

    return {k: stat(v) for k, v in per_seed.items()}


def evaluate_all(method, conds=signals.CONDITIONS, seeds=TEST_SEEDS):
    return {c: evaluate_condition(method, c, seeds=seeds) for c in conds}
