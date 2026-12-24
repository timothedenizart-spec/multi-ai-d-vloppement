"""Tests unitaires du banc et des étapes (pytest)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.signaux import (  # noqa: E402
    CONDITIONS, GRAINES_TEST, N_ECH, TAILLES, generer_jeu, generer_segment,
)
from bench.metriques import gain_snr_db, rmse, snr_db  # noqa: E402
from systeme.classiques import (  # noqa: E402
    kalman_scalaire, lms_predictif, ondelettes_atrous, savgol,
    soustraction_spectrale, wiener_spectral,
)
from systeme.etapes import (  # noqa: E402
    ajuster_ar, etape1_impulsions, etape2_predictive, etape3_raffinement,
)


def test_determinisme_segment():
    a = generer_segment(0, "test", "gauss_5db", 7)
    b = generer_segment(0, "test", "gauss_5db", 7)
    c = generer_segment(0, "test", "gauss_5db", 8)
    for k in ("propre", "bruit", "bruite"):
        assert np.array_equal(a[k], b[k])
    assert not np.array_equal(a["propre"], c["propre"])


def test_determinisme_jeu_et_graines_distinctes():
    j0 = generer_jeu("test", "gauss_5db", graine_jeu=0, taille=4)
    j0b = generer_jeu("test", "gauss_5db", graine_jeu=0, taille=4)
    j1 = generer_jeu("test", "gauss_5db", graine_jeu=1, taille=4)
    assert np.array_equal(j0["bruite"], j0b["bruite"])
    assert not np.array_equal(j0["bruite"], j1["bruite"])


@pytest.mark.parametrize("cond", CONDITIONS)
def test_formes_et_puissance(cond):
    j = generer_jeu("val", cond, graine_jeu=0, taille=3)
    for k in ("propre", "bruit", "bruite"):
        assert j[k].shape == (3, N_ECH)
        assert np.all(np.isfinite(j[k]))
    assert np.allclose(j["bruite"], j["propre"] + j["bruit"])
    # signal propre normalisé à puissance 1
    assert np.allclose(np.mean(j["propre"] ** 2, axis=-1), 1.0, atol=1e-9)


@pytest.mark.parametrize("cond,snr_cible", [("gauss_0db", 0.0), ("gauss_5db", 5.0), ("gauss_10db", 10.0)])
def test_snr_gaussien_coherent(cond, snr_cible):
    j = generer_jeu("val", cond, graine_jeu=0, taille=50)
    assert abs(float(np.mean(j["snr_entree"])) - snr_cible) < 0.5


def test_conditions_impulsif_et_mixte_plus_bruitees_que_gauss10():
    for cond in ("impulsif", "mixte"):
        j = generer_jeu("val", cond, graine_jeu=0, taille=20)
        j10 = generer_jeu("val", "gauss_10db", graine_jeu=0, taille=20)
        assert float(np.mean(j["snr_entree"])) < float(np.mean(j10["snr_entree"]))


def test_metriques():
    ref = np.ones((4, 16))
    assert np.allclose(snr_db(ref, ref + 0.1), snr_db(ref, ref + 0.1))
    assert np.allclose(rmse(ref, ref), 0.0)
    bruite = ref + 0.1
    est = bruite * 0.5
    assert np.allclose(gain_snr_db(ref, bruite, est), snr_db(ref, est) - snr_db(ref, bruite))
    assert np.allclose(snr_db(ref, ref), snr_db(ref, ref)) and np.mean(snr_db(ref, ref)) > 100


def test_tailles_et_disjonction_train_test():
    a = generer_segment(0, "train", "gauss_5db", 0)
    b = generer_segment(0, "test", "gauss_5db", 0)
    assert not np.array_equal(a["propre"], b["propre"])
    assert TAILLES["train"] == 2000 and TAILLES["val"] == 400 and TAILLES["test"] == 400
    assert len(GRAINES_TEST) >= 3


def test_etape1_retire_impulsion():
    rng = np.random.default_rng(0)
    y = np.sin(np.linspace(0, 20, 64))[None, :].copy()
    y[0, 30] += 8.0
    y1 = etape1_impulsions(y, fenetre=5, k=3.0)
    assert abs(y1[0, 30] - np.sin(np.linspace(0, 20, 64))[30]) < 0.5


def test_ar_et_kalman_amelioration_bruit_gaussien():
    j = generer_jeu("test", "gauss_5db", graine_jeu=1, taille=5)
    a, q = ajuster_ar(j["propre"], 8)
    assert a.shape == (8,)
    assert np.all(np.isfinite(a)) and q > 0
    r = float(np.mean(j["bruit"] ** 2))
    est = etape2_predictive(j["bruite"], a, q, r)
    assert est.shape == j["bruite"].shape
    g = float(np.mean(gain_snr_db(j["propre"], j["bruite"], est)))
    assert g > 0.0, f"gain étape 2 attendu > 0, obtenu {g}"


def test_etape3_lam_zero_est_identite():
    x = np.random.default_rng(0).standard_normal((3, 64))
    a = np.zeros(4)
    a[0] = 0.5
    x3 = etape3_raffinement(x, a, lam=0.0)
    # avec lam=0, x3[t] = pred[t] + resid[t] = x2[t] pour t >= p
    assert np.allclose(x3[:, 4:], x[:, 4:])


def test_calage_smoke_petit_jeu():
    from systeme.calage import calibrer
    tr = generer_jeu("train", "gauss_5db", graine_jeu=0, taille=6)
    va = generer_jeu("val", "gauss_5db", graine_jeu=0, taille=6)
    p = calibrer(tr, va, "gauss_5db")
    assert "etape1" in p and "etape2" in p and "etape3" in p
    assert p["etape2"]["mode"] in ("global", "local")
    assert p["etape2"]["ordre"] >= 1
    assert len(p["etape2"]["a"]) == p["etape2"]["ordre"]
    assert p["etape3"]["lam"] >= 0.0


def test_classiques_formes_et_bornes():
    j = generer_jeu("test", "gauss_10db", graine_jeu=0, taille=4)
    y = j["bruite"]
    n = y.shape[-1]
    P = np.mean(np.abs(np.fft.rfft(j["propre"], axis=-1)) ** 2, axis=0) / n
    B = np.mean(np.abs(np.fft.rfft(j["bruit"], axis=-1)) ** 2, axis=0) / n
    mag_b = np.mean(np.abs(np.fft.rfft(j["bruit"], axis=-1)), axis=0)
    for est in (
        wiener_spectral(y, P, B),
        soustraction_spectrale(y, mag_b, 1.0, 0.02),
        ondelettes_atrous(y, 4, 1.0, "dur"),
        ondelettes_atrous(y, 4, 1.0, "doux"),
        savgol(y, 11, 3),
        kalman_scalaire(y, 0.01, 0.05),
        lms_predictif(y, 16, 0.01),
    ):
        assert est.shape == y.shape
        assert np.all(np.isfinite(est))
