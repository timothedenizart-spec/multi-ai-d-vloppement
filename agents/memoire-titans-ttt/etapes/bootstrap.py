"""Chemins communs : code de la brique (pulse) + moteurs (étapes et paquets)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ETAPES = HERE
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MOTEUR_PAQUETS = os.path.join(HERE, "moteur_paquets")
if MOTEUR_PAQUETS not in sys.path:
    sys.path.insert(0, MOTEUR_PAQUETS)

BRIQUE_ROOT = None
for _cand in (
    os.environ.get("PULSE_BRIQUE_ROOT"),
    os.path.join(HERE, "..", "code"),
    os.path.join(HERE, ".."),
):
    if _cand and os.path.isdir(os.path.join(_cand, "pulse")):
        BRIQUE_ROOT = os.path.abspath(_cand)
        break
if BRIQUE_ROOT is None:
    raise RuntimeError("code de la brique (pulse/) introuvable")
if BRIQUE_ROOT not in sys.path:
    sys.path.insert(0, BRIQUE_ROOT)

DATA_ROOT = os.path.abspath(
    os.environ.get("PULSE_DATA_ROOT", os.path.join(BRIQUE_ROOT, "data")))
RUNS_ROOT = os.path.abspath(
    os.environ.get("PULSE_ETAPES_RUNS", "/tmp/mt_etapes_runs"))
