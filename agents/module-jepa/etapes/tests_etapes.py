"""Tests unitaires du moteur applique a la brique JEPA.

Run: .venv/bin/python -m pytest tests_etapes.py -q  (depuis etapes/)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import controles  # noqa: E402


def test_controles_moteur(tmp_path):
    res = controles.run_all(str(tmp_path), save=False)

    ordre = res["ordre_reduction"]
    assert ordre["termes"] == 1025
    assert ordre["paquets"] == 257
    assert ordre["fichier_unique"]
    assert ordre["ordonne_identique_au_direct"]
    assert ordre["naif_groupe_different"]

    disque = res["garde_disque"]
    ok = disque["accepte_2000"]
    assert ok["accepte"]
    assert ok["unites"] == 2000
    assert ok["paquets"] == 1 and ok["paquet_max_unites"] == 2000
    assert ok["fichiers_de_parties"] == 1
    assert ok["octets_sortie"] == 544000
    assert ok["sha_identique"]
    refus = disque["refuse_2001"]
    assert refus["accepte"] is False
    assert refus["erreur"] == "DiskLimitExceeded"
    assert refus["required_bytes"] == 544272
    assert refus["available_bytes"] == 544000
    assert refus["max_units"] == 2000
    assert refus["units_requested"] == 2001
    assert refus["pending_units"] == 2001
    assert refus["file_intacte"] == 2001
    assert refus["parties_ecrites"] == 0
    assert refus["fichiers_parti_ecrits"] == 0
    assert refus["refuse_avant_calcul"]

    garde = res["garde_memoire_seuil_reduit"]
    assert garde["garde_ok"]
    assert garde["statut"] == "guard_killed"
    assert garde["failed_stage"] == "alloc"
    assert garde["sortie_absente"]
    assert garde["pic_enfant_bytes"] >= garde["seuil_garde_bytes"]
    assert garde["pic_enfant_bytes"] < 600_000_000

    reprise = res["reprise_generique"]
    assert reprise["reprise_ok"]
    assert reprise["etapes_sautees"] == ["emit_a", "emit_b"]
    assert reprise["valeur_finale"] == 6
    assert reprise["derniere_etape_ok"]

    inv = res["invariance_paquets_forces"]
    enc = inv["encodage_cible"]
    assert enc["paquets_forces"] == 4
    assert enc["paquet_max_unites"] == 2
    assert enc["paquets_naturels"] == 1
    assert enc["paquet_naturel_max_unites"] == 8
    assert enc["identique_bits_direct"]
    assert enc["max_abs_diff"] == 0.0
    pred = inv["prediction_latente"]
    assert pred["paquets_forces"] == 3
    assert pred["paquet_max_unites"] == 3
    assert pred["z_hats_identique_bits"]
    assert pred["z_pool_identique_bits"]
    assert pred["max_abs_diff"] == 0.0
