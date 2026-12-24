"""Optimisations bit-exactes du systeme en deux phases (phase1_train).

Chaque levier est activable seul.  Aucun ne modifie les formules, les poids,
les optimiseurs, l'ordre des lots ni le calendrier de taux d'apprentissage :
seule la facon d'executer les memes operations change.  Tout levier est
verifie par comparaison de SHA256 (poids, optimiseurs, pertes, gradients)
contre le chemin d'origine avant d'etre utilise.

Leviers :
  - delta-ctm : DeltaNet en boucle sans noeuds autograd Python (DeltaLoop),
    CTM sans copie morte de la matrice de synchronisation (accelerateur.py) ;
  - gru-fusion : GRUPredictor (2 couches GRU, boucle sur les mots) execute
    par un noeud autograd dedie qui reproduit au bit pres le forward et le
    backward de PyTorch (prep + GRU + projection de sortie) ;
  - stats : statistiques de gradients en une passe sans copie float() inutile ;
  - paquets : boucles recurrentes de DeltaNet et du GRUPredictor executees par
    paquet de pas (vues pre-decoupees par unbind, sorties preallouees,
    accumulateurs locaux) ; inclut delta-ctm et gru-fusion dont il remplace
    les deux noeuds de boucle, sans changer aucune operation.  Prouve bit-exact
    (N=1, 5, 20, reprise CLI, checkpoint reel pas 97656) et PROUVE en vitesse
    par banc ABBA 10 blocs du 24/12/2026 : +6,0 % (ratio median 1,0599,
    IC 95 % [1,0416 ; 1,0820], 9 blocs gagnants sur 10) ;
  - eval-paquets : lots d'evaluation (fenetres de validation, phrases de test)
    prepares par paquets dans la limite de la garde et mis en cache ; memes
    lots, meme ordre, meme moyenne, pertes identiques au bit pres.  Banc ABBA
    sur la validation complete du 24/12/2026 : 3 blocs sur 3 gagnants, gain
    median 7,27 s par evaluation (164,95 s -> 158,83 s), ratio median 1,0458,
    IC 95 % [1,0247 ; 1,0706] ;
  - mots (candidat) : index des mots par lot (word_index_batch) en un seul
    parcours des jetons, sans listes intermediaires ; memes indices, bit-exact.

Usage dans phase1_train.py : --optimisations "tout" ou liste separee par des
virgules ("delta-ctm,gru-fusion,stats,paquets,eval-paquets") ou "aucune".
`tout` designe les leviers PROUVES (delta-ctm, gru-fusion, stats, paquets,
eval-paquets ; decisions de Timothee Denizart du 24/12/2026 apres bancs ABBA :
paquets +6,0 %, 9/10 blocs ; eval-paquets +4,6 %, 3/3 blocs sur validation
complete, identite bits).  `mots` reste explicite : candidat sans chiffre de
vitesse annonce.
`activer` retourne un contexte a refermer (ou utiliser avec `with`).
"""
from __future__ import annotations

import torch


LEVIERS = ("delta-ctm", "gru-fusion", "stats", "paquets", "eval-paquets", "mots")
LEVIERS_PROUVES = ("delta-ctm", "gru-fusion", "stats", "paquets", "eval-paquets")


def parser_leveaux(valeur: str | None) -> tuple[str, ...]:
    if valeur is None:
        return ()
    v = str(valeur).strip().lower()
    if v in ("", "aucune", "none", "off"):
        return ()
    if v in ("tout", "all", "on"):
        return LEVIERS_PROUVES
    out = []
    for item in v.split(","):
        item = item.strip().lower()
        if not item:
            continue
        if item not in LEVIERS:
            raise ValueError(f"levier inconnu : {item!r} (connus : {LEVIERS})")
        if item not in out:
            out.append(item)
    return tuple(out)


class Optimisations:
    """Active/desactive les leviers sur un modele et un dict de groupes."""

    def __init__(self, leveaux=()):
        self.leveaux = tuple(leveaux)
        self._restaurer: list = []

    def activer(self, model, groups: dict | None = None):
        leveaux = list(self.leveaux)
        if "paquets" in leveaux:
            # paquets remplace les noeuds de boucle de delta-ctm et gru-fusion.
            for dep in ("delta-ctm", "gru-fusion"):
                if dep not in leveaux:
                    leveaux.insert(0, dep)
        if "delta-ctm" in leveaux:
            import accelerateur as acc
            n = acc.activer_modele(model)
            self._restaurer.append(lambda: acc.desactiver_modele(model))
            self.delta_modules = n
        if "gru-fusion" in leveaux:
            from gru_fusion import activer_gru_predictor
            self._restaurer.append(activer_gru_predictor(model))
        if "stats" in leveaux:
            from stats_fusion import activer_stats
            self._restaurer.append(activer_stats())
        if "mots" in leveaux:
            from mots_fusion import activer_mots
            self._restaurer.append(activer_mots())
        if "paquets" in leveaux:
            from paquets import activer_paquets
            self._restaurer.append(activer_paquets(model))
        if "eval-paquets" in leveaux:
            from paquets_eval import activer_paquets_eval
            self._restaurer.append(activer_paquets_eval())
        self.leveaux_effectifs = list(leveaux)
        return self

    def fermer(self):
        while self._restaurer:
            fn = self._restaurer.pop()
            fn()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.fermer()
        return False
