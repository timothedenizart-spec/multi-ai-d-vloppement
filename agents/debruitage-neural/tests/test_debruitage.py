"""Tests unitaires du chantier debruitage-neural (lancer depuis agents/debruitage-neural : python -m pytest tests -q)."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import baselines  # noqa: E402
import signals  # noqa: E402
from config import RUNS_DIR  # noqa: E402
from eval_core import snr_db  # noqa: E402
from experiment import cascade_denoise  # noqa: E402
from model import DnCNN1D, conv_macs_per_segment, count_parameters  # noqa: E402


def test_banc_deterministe():
    c1, y1 = signals.make_segment("test", "gauss_5", 0, 7)
    c2, y2 = signals.make_segment("test", "gauss_5", 0, 7)
    assert np.array_equal(c1, c2) and np.array_equal(y1, y2)
    assert c1.shape == (signals.N,) and c1.dtype == np.float32
    # graine de test differente -> segment different
    c3, _ = signals.make_segment("test", "gauss_5", 1, 7)
    assert not np.array_equal(c1, c3)


def test_splits_disjoints_et_conditions():
    # les segments train / val / test d'un meme index sont differents
    tr = signals.make_segment("train", "gauss_0", 0, 0)[0]
    va = signals.make_segment("val", "gauss_0", 0, 0)[0]
    te = signals.make_segment("test", "gauss_0", 0, 0)[0]
    assert not np.array_equal(tr, va)
    assert not np.array_equal(tr, te)
    assert not np.array_equal(va, te)
    # conditions differentes -> bruits differents, signal propre identique pour le meme tirage ?
    # (non : le bruit consomme le meme rng de suite, seul le signal propre partage la graine)
    c_g, y_g = signals.make_segment("val", "gauss_5", 0, 3)
    c_i, y_i = signals.make_segment("val", "impulsif", 0, 3)
    assert c_g.shape == c_i.shape == (signals.N,)
    assert np.std(y_i - c_i) > 0


def test_snr_entree_nominal():
    for cond, snr_nom in signals.NOMINAL_SNR.items():
        gains_in = []
        for i in range(60):
            c, y = signals.make_segment("val", cond, 0, i)
            gains_in.append(float(snr_db(c, y)))
        assert abs(np.mean(gains_in) - snr_nom) < 0.6, (cond, np.mean(gains_in), snr_nom)


def test_forme_tenseurs_et_compte_parametres():
    torch.manual_seed(0)
    m = DnCNN1D(channels=28, hidden=4, kernel=7)
    x = torch.randn(4, 1, signals.N)
    pred = m(x)
    out = m.denoise(x)
    assert pred.shape == (4, 1, signals.N)
    assert out.shape == x.shape
    assert torch.allclose(out, x - pred)
    assert count_parameters(m) == 22485
    assert conv_macs_per_segment(m, signals.N) > 0
    assert torch.isfinite(out).all()


def test_inference_deterministe():
    torch.manual_seed(0)
    m = DnCNN1D()
    m.eval()
    x = torch.randn(2, 1, signals.N)
    with torch.no_grad():
        y1 = m.denoise(x)
        y2 = m.denoise(x)
    assert torch.equal(y1, y2)


def test_classiques_forme_et_fini():
    c, y = signals.make_dataset("val", "gauss_5")
    for name, fn in baselines.CLASSICAL.items():
        x = fn(y[:8])
        assert x.shape == (8, signals.N), name
        assert np.isfinite(x).all(), name


def test_db4_orthogonal_identite_sans_seuil():
    # sans seuillage, la transformee db4 4 niveaux (periodique) doit reconstruire exactement
    # et conserver l'energie (orthogonalite)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, signals.N))
    approx = x.copy()
    details = []
    for _ in range(4):
        approx, d = baselines._db4_analysis(approx)
        details.append(d)
    for d in reversed(details):
        approx = baselines._db4_synthesis(approx, d)
    assert np.allclose(approx, x, atol=1e-9)
    approx = x.copy()
    e = 0.0
    for _ in range(4):
        approx, d = baselines._db4_analysis(approx)
        e += float(np.sum(d ** 2))
    e += float(np.sum(approx ** 2))
    assert abs(e - float(np.sum(x ** 2))) < 1e-6


def test_sigma_mad_diff4_sur_bruit_blanc_pur():
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.5, size=(500, signals.N))
    est = baselines.sigma_mad_diff4(noise)
    assert abs(float(np.mean(est)) - 0.5) < 0.03


def test_gain_du_debruiteur_entraine():
    ckpt = os.path.join(RUNS_DIR, "etape3.pt")
    if not os.path.exists(ckpt):
        pytest.skip("poids etape3.pt absents (lancer experiment.py stage3)")
    import train
    m = train.load_checkpoint("etape3")
    c, y = signals.make_dataset("test", "gauss_5", test_seed=0)
    c = c[:40]
    y = y[:40]
    import eval_core
    xhat = eval_core.run_neural(m, y)
    gain = float(np.mean(snr_db(c, xhat) - snr_db(c, y)))
    assert gain > 0.5, f"gain trop faible : {gain:.3f} dB"


def test_cascade_et_sortie_anticipee():
    ckpt = os.path.join(RUNS_DIR, "etape3.pt")
    if not os.path.exists(ckpt):
        pytest.skip("poids etape3.pt absents")
    import train
    models = [train.load_checkpoint(n) for n in ("etape1", "etape2", "etape3")]
    c, y = signals.make_dataset("test", "gauss_10", test_seed=0)
    c, y = c[:16], y[:16]
    est_full, used_full = cascade_denoise(models, y, early_exit=False)
    est_early, used_early = cascade_denoise(models, y, early_exit=True)
    assert est_full.shape == y.shape and est_early.shape == y.shape
    assert np.all(used_full == 3)
    assert np.all((used_early >= 1) & (used_early <= 3))
    assert np.all(used_early <= used_full)
