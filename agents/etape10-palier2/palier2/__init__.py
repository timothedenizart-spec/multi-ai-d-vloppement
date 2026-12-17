"""Palier 2 par 2 — moteur d'entrainement progressif par paires."""
import os
import sys

AGENT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR = os.path.join(AGENT_ROOT, "vendor")
ASSETS = os.path.join(AGENT_ROOT, "assets")
for _p in (AGENT_ROOT, VENDOR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
