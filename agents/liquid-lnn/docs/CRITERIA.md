# Critères écrits AVANT les runs (pré-enregistrement)

Fichier écrit avant tout entraînement. Aucun seuil n'est modifié après le premier run.
Si un seuil doit changer, il est ajouté en bas dans la section « Amendements » avec la
raison et l'horodatage — jamais réécrit en place.

Projet : P.U.L.S.E. (« pulse-essaim »), brique autonome : module LNN de décision et de
compréhension couplé au réseau principal.

## Bras comparés

| id | description |
|----|-------------|
| `base` | petit LM (BPE, GRU) seul, référence |
| `placebo` | `base` + adaptateur MLP de paramètres appariés au module liquide, sans dynamique (témoin d'architecture) |
| `read4` | `base` + liquide 4 unités, **lecture** : lit l'état caché `h_t`, produit une pondération qui module la sortie |
| `loop4` | `base` + liquide 4 unités, **boucle** : la sortie du liquide est réinjectée dans l'entrée du pas suivant |
| `read16` | `base` + liquide 16 unités, lecture (courbe de taille) |
| `loose` | `base` + concaténation simple (couplage lâche, témoin demandé) |

Budget de pas d'entraînement : identique pour tous les bras (mêmes pas, même lot, mêmes
graines). Budget de paramètres : mêmes dimensions du réseau principal ; le module liquide
ajoute peu de paramètres, et le bras `placebo` contrôle ce gain de paramètres.

## (a) Compréhension — bits par caractère (BPC)

Mesure : BPC sur validation et sur test, en bits par caractère, `loss_nats / ln(2) / n_chars`.

- Retenu seulement si `BPC(test, bras) <= BPC(test, base) - 0.05`
  **et** `BPC(val, bras) <= BPC(val, base) - 0.05`.
- Le gain doit aussi dépasser celui du bras `placebo` d'au moins 0.02 bit, sinon le gain
  est attribué à l'ajout de paramètres, pas à la dynamique liquide.

## (b) Décision — détection de mot incohérent injecté

Tâche : phrase cohérente (un seul thème) vs phrase où un mot de contenu est remplacé par un
mot d'un autre thème (« mot incohérent injecté »). Sortie binaire par phrase.

Métriques : exactitude (accuracy), précision, taux de faux positifs (FPR = phrases cohérentes
classées « incohérentes »).

- Retenu seulement si `accuracy(bras) >= accuracy(base) + 5.0` points (absolus)
  **et** `FPR(bras) <= FPR(base) + 2.0` points.
- Le seuil de 5 points est annoncé ici, avant les runs.

## (c) Robustesse

Trois perturbations, appliquées à l'évaluation de la tâche de décision, modèle non réentraîné :

1. `noise` : 15 % des tokens remplacés par des tokens tirés au hasard dans le vocabulaire.
2. `truncation` : 30 % des tokens de la fin de chaque phrase supprimés.
3. `context` : longueur de contexte divisée par deux (évaluation sur phrases courtes) et
   longueur de contexte doublée (phrases longues concaténées).

Dégradation relative : `(acc_propre - acc_perturbée) / acc_propre`, en points de %.

- Retenu si, pour au moins **2 des 3** familles, la dégradation relative du bras est
  inférieure d'au moins **30 %** (relatif) à celle du `base`.

## Coût et stabilité (rapporté, non seuil de verdict)

- paramètres par bras, secondes par pas (médiane), pic de mémoire vive (RSS, Mo),
  norme de gradient maximale observée, présence de NaN/divergence.
- Un bras qui diverge (NaN ou perte non finie) est marqué instable et ne peut pas être
  « retenu », même si ses scores sont bons.

## Verdict global

- **réussi** : (a) et (b) et (c) retenus, sans instabilité.
- **partiel** : au moins un des trois critères retenu, sans instabilité.
- **échoue** : aucun critère retenu, ou instabilité bloquante.

## Graines

`seed = 1234` pour l'initialisation des modèles et l'ordre des lots ; `1234`, `2345`, `3456`
pour la génération du corpus et des jeux de décision (graines notées dans `docs/RESULTS.md`).

## Amendements

Aucun seuil n'a changé. Un changement de PROTOCLE a eu lieu avant les runs finaux :

1. Famille (b) : la décision se fait par **vraisemblance du mot sonde** (perte moyenne
   en nats sur les tokens du mot), avec un seuil calibré sur validation pour obtenir
   FPR = 10 % pour chaque bras. Deux variantes avec tête entraînée n'apprenaient pas
   (0,500 d'exactitude, perte bloquée à ln 2) et ont été abandonnées. Conséquence : la
   clause « FPR ≤ base + 2 points » est satisfaite par construction, seul le gain
   d'exactitude de +5 points décide. Les seuils du verdict, eux, sont inchangés.
2. Budget d'entraînement : 400 pas (au lieu de 700 prévus) pour tenir dans la limite
   de temps. Identique pour tous les bras.
3. Tâche de décision : phrase de contexte (thème T) + phrase-sonde ; le dernier mot
   appartient, ou non, au thème du contexte. Lexiques de contenu disjoints entre
   thèmes. La variante « mot remplacé au milieu de la phrase » n'était pas apprenable
   par ces modèles et a été écartée.

Détail et chronologie : docs/RESULTS.md, « Journal des changements de protocole ».
