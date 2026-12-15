# P.U.L.S.E. — conception du prototype et du harnais

Prototype en Python + PyTorch CPU seul, sans dépendance au dépôt P.U.L.S.E. réel.
Tous les chiffres cités dans `RESULTS.md` viennent des CSV de `results/` et de `docs/TABLES.md`.
Le protocole et les critères sont dans `PROTOCOL.md`, écrits avant les runs.

## Arborescence

```
pulse/tasks.py      8 tâches synthétiques, 16 dims d'entrée, 22 logits partagés
pulse/model.py      PulseNet : neurones qui poussent, étiquettes, positions 2D, communication
pulse/router.py     routeur (MLP 52→48→8) sur descripteurs sans étiquettes
pulse/harness.py    boucle d'apprentissage séquentiel, masques, gel, mesures
run_experiments.py  6 bras × 3 graines, écrit results/*.csv
analysis.py         agrège les CSV dans docs/TABLES.md et results/aggregate.csv
dump_tags.py        exporte la table symbole → identifiants (results/tags_full_s0.csv)
tests/test_units.py 11 tests unitaires
```

## Le réseau

Une seule couche cachée ReLU de `H` neurones, puis une couche de sortie de 22 logits.
Chaque tâche possède une tranche disjointe de 2 à 4 logits : sa « tête ».
La tête d'une tâche est gelée dès que la tâche est apprise, dans **tous** les bras.
La seule différence entre les bras porte donc sur la couche cachée.

Chaque neurone porte : des poids d'entrée, un biais, une colonne de sortie, une position 2D,
et éventuellement une étiquette `T<k>-<id>`.

## Boucle d'apprentissage d'une tâche

1. On construit le masque actif : étiquettes de la tâche (aucune au début), plus un
   **espace de travail** de 24 neurones non étiquetés, plus le **halo** (voir plus bas).
2. Les neurones hors masque ont une activation forcée à 0 et leurs poids sont restaurés
   bit à bit après chaque pas d'optimiseur (en plus de la mise à 0 du gradient).
3. 150 pas Adam (lot de 64). On mesure l'exactitude d'entraînement.
   Seuil fixé d'avance : 0,90. S'il n'est pas atteint, on ajoute 8 neurones neufs et on
   refait 150 pas. Six tentatives au maximum, plafond dur 160 neurones.
4. Tâche apprise : **tous** les neurones actifs non encore étiquetés reçoivent
   l'étiquette `T<k>-<id>` ; les **8 de plus forte activation moyenne** forment le cœur
   (`T3-031`, `T3-028`, …). Règle écrite dans `PROTOCOL.md` §3.2.
5. La tête de sortie de la tâche est gelée.
6. Attraction des positions 2D proportionnelle à la co-activation, déplacement plafonné.

Pour une ancienne tâche, on reconstruit le masque à partir de son symbole :
étiquettes + halo (sans espace de travail). C'est exactement la règle d'activation demandée.

## Communication probabiliste

`p(d) = exp(-d² / sigma²)`, sigma = 0,7. À chaque passe avant, on tire un lien (i,j) selon
`p(d_ij)` ; les neurones actifs mélangent alors leur activation :
`h_i += gamma * c_ij * h_j`, gamma = 0,5, `c_ij` fixe dans [-0,2 ; 0,2].
En évaluation on utilise l'espérance de `p` (aucun tirage) pour des chiffres stables.
Ablation `no_comm` : gamma = 0, tout le reste identique.

## Halo

`k = round(halo_frac * H)` neurones les plus proches (distance 2D minimale à un neurone
étiqueté de la tâche ; avant étiquetage, à l'espace de travail). Ils sont **actifs donc
entraînables** : c'est le mécanisme mesuré par le balayage 0 / 25 / 50 %.

## Routeur

Descripteur de 52 valeurs calculé sur des entrées **sans étiquettes** : moyenne, écart-type,
moyenne des |x| par dimension, plus norme moyenne, min, max, fraction |x| > 0,3.
MLP 52→48→8, entraîné hors ligne sur 24 sous-lots de 64 exemples du jeu d'entraînement par
tâche, évalué sur 12 sous-lots du jeu de test. Il ne voit jamais `y`, ni à l'entraînement
ni au test.

## Reproductibilité et commandes

```
python -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install numpy pytest
.venv/bin/python -m pytest tests -q          # 11 tests
.venv/bin/python run_experiments.py --seeds 0 1 2 --out results
.venv/bin/python analysis.py                 # docs/TABLES.md + results/aggregate.csv
.venv/bin/python dump_tags.py                # results/tags_full_s0.csv
```

Graines : 0, 1, 2. `torch.set_num_threads(1)` et `torch.manual_seed(seed)` ; les données sont
tirées par des générateurs à graine fixe. Un seul run à la fois, séquentiel.
Durée mesurée : 54 s pour les 18 runs (3 graines × 6 bras), run le plus long 6,6 s.

## Bras

| bras | croissance | étiquettes + masque | halo | communication |
|---|---|---|---|---|
| `full` | oui | oui | 25 % | oui |
| `no_halo` | oui | oui | 0 % | oui |
| `halo50` | oui | oui | 50 % | oui |
| `no_growth` | non (H = 160) | oui | 25 % | oui |
| `no_comm` | oui | oui | 25 % | non |
| `mono` | non (H = taille finale de `full`) | non | — | non |
