"""Accélérateur de gestion des paquets de calcul (couche ajoutée).

Rien n'est modifié dans le modèle ni dans les formules : cette couche remplace
uniquement la gestion (file, écritures, gouverneur, reprise) autour des mêmes
fonctions de calcul.
"""
from .fast_engine import (
    AcceleratedPacketEngine,
    AccelConfig,
    DiskLimitExceeded,
    PacketEvent,
    RunResult,
)

__all__ = [
    "AcceleratedPacketEngine",
    "AccelConfig",
    "DiskLimitExceeded",
    "PacketEvent",
    "RunResult",
]
