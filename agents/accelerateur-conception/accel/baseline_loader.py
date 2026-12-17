"""Charge le moteur de référence ``agents/paquets-calcul/engine.py`` tel quel.

Seule adaptation : sous Windows, le module ``resources`` d'origine lit ``/proc``
(inexistant). On injecte ``resources_nt`` (même API) dans ``sys.modules`` pour
que le moteur de référence puisse tourner et être mesuré sur ce PC. Le code de
gestion du moteur de référence n'est pas modifié.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from . import resources_nt

BASE_DIR = Path(__file__).resolve().parents[2] / "paquets-calcul"
BASE_ENGINE_PATH = BASE_DIR / "engine.py"


def load_baseline_engine():
    if "resources" not in sys.modules or sys.modules["resources"] is not resources_nt:
        sys.modules["resources"] = resources_nt  # type: ignore[assignment]
    sys.modules.setdefault("resources", resources_nt)  # type: ignore[arg-type]
    if "baseline_engine" in sys.modules:
        return sys.modules["baseline_engine"]
    spec = importlib.util.spec_from_file_location("baseline_engine", str(BASE_ENGINE_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"moteur de référence introuvable: {BASE_ENGINE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["baseline_engine"] = mod
    spec.loader.exec_module(mod)
    return mod
