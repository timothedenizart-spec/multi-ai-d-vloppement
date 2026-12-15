# R2 — Architecture : apprendre vite avec beaucoup moins

Campagne CPU : quel mélangeur apprend le plus vite en bits par caractère (bpc) sur du français, à taille fixe et budget de calcul fixe.
Mesures sur 15 M de caractères (45 livres Gutenberg), BPE 1024, validation Candide 100 k, SGD + Nesterov + EMA.

## Résultats démontrés

| Point | conv (d=76, 131 480 p) | GRU (d=85, 130 985 p) | Verdict |
|---|---|---|---|
| 1 min (5 graines) | 2,734 ± 0,072 | 2,911 ± 0,124 | non départageable |
| 2 min (5 graines) | 2,521 ± 0,050 | 2,630 ± 0,053 | conv devant |
| 4 min (5 graines) | 2,403 ± 0,026 | 2,486 ± 0,039 | conv devant |
| 10 min (5 graines) | 2,329 ± 0,026 | 2,410 ± 0,035 | conv devant |

Intervalles = ± écart-type sur les graines. À lr 1,0 (2 graines), conv n'est jamais derrière ; aucune différence démontrée.

- **Données** : 3 M → 2,329 ± 0,026 (5 graines) ; 10 M → 2,225 ± 0,041 (2) ; 15 M → 2,240 ± 0,048 (2).
  Gain de 0,10 bpc de 3 à 10 M, mais 0/30 phrases correctes à 3 M comme à 15 M sur la grille figée. Le modèle ne « parle » pas mieux.
- **Taille à temps de mur égal (10 min)** : 131k → 2,225 ± 0,041 contre 400k → 2,510 ± 0,415. Perte de 0,28 bpc, confirmée graine par graine.

## Configuration finale (5 lignes)

1. Modèle : conv, d = 76, 131 480 paramètres.
2. Données : 10 M de caractères français, BPE 1024.
3. Optimisation : SGD + Nesterov, lr 0,5, EMA 0,999.
4. Budget : 10 min CPU (~1 343 pas, ~86 000 car/s).
5. bpc attendu : 2,22 ± 0,04 (démontré) ; tendance : le gain au-delà de 10 M est nul.

## Contenu du dossier

- `docs/architecture.md`, `docs/architecture-tour2.md`, `docs/architecture-tour3.md` : notes des 3 tours.
- `code/` : corpus, entraînement, analyse, échantillonnage, files de runs.
- `csv/` : métriques d'entraînement et d'évaluation, `summary_T3.json`.
- `build/` : métadonnées du corpus (BPE, splits, SHA256) — corpus brut exclu.
- `samples/`, `grid30.md` : grille de 30 phrases figée et sorties.
- `logs/`, `figs/` : traces et figures.
