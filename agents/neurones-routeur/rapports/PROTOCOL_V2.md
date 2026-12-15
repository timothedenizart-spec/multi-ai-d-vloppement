# Protocole v2 — sélection en 2e phase. Écrit AVANT les runs.

Config figée (issue de la v1) : croissance par blocs (8 neurones, seuil 0,90), étiquettes
dures `T3-014`, halo 0 %, routeur séparé. Aucun balayage de halo n'est refait.

## 1. Banc

Phase 1 = les 8 tâches de la v1, même ordre T1→T8.
Phase 2 = 4 nouvelles tâches T9→T12, dont deux paires volontairement proches :

| id | nom | entrée | classes | rôle |
|----|-----|--------|---------|------|
| T9 | count7 | 7 bits, cible = min(nb de 1, 3) | 4 | comptage proche de T5 |
| T10 | count8 | 8 bits, cible = min(nb de 1, 3) | 4 | comptage proche de T9 |
| T11 | shapes3n | 3 sommets à 1,0 dans les dims 2,3,4, bruit 0,5 | 3 | classif. proche de T3 |
| T12 | shapes3nn | mêmes dims, sommets à 0,9, bruit 0,5 | 3 | classif. très proche de T11 |

Paires ambiguës mesurées pour le routeur : (T9,T10), (T11,T12), et T3 contre T11.
512 exemples d'entraînement et 256 de test par tâche, graines de génération fixes.

## 2. Déroulé

- Phase 1 : identique à la v1 (masque = étiquettes + espace de travail 24, halo 0).
  À la fin, les 8 tâches sont apprises et étiquetées.
- Phase 2, pour chaque tâche T9..T12 :
  1. on crée un bloc de 8 neurones neufs (la croissance que la règle « échec → +8 »
     déclencherait de toute façon, puisque sans neurone neuf rien n'est entraînable) ;
  2. **échauffement commun à tous les bras** : 30 pas sur les seuls neurones neufs ;
  3. calcul du score d'utilité (ci-dessous) ;
  4. sélection des neurones existants selon le bras ;
  5. tentatives de 150 pas sur l'ensemble entraînable du bras ; si l'exactitude
     d'entraînement reste < 0,90, on ajoute 8 neurones neufs (toujours entraînables)
     et on refait 150 pas ; 6 tentatives maximum, plafond dur 224 neurones
     (la phase 1 monte à ~120, la phase 2 doit pouvoir grandir) ;
  6. étiquetage des neurones neufs, gel de la tête de sortie de la tâche.

## 3. Règle d'utilité d'un neurone (une seule règle, partout)

Pour la tâche courante, après l'échauffement de 30 pas, sur un lot de calibrage fixe de
128 exemples du jeu d'entraînement de la tâche :

```
score_i = moyenne( |∂L / ∂z_i| ) × moyenne( h_i )
```

- `z_i` = pré-activation du neurone i, `h_i = relu(z_i)` ; `L` = perte d'entraînement de la tâche.
- Le premier facteur dit si le neurone peut encore faire baisser l'erreur de cette tâche.
- Le second dit s'il est allumé pour cette tâche.
- Un neurone éteint ou sans gradient ne peut pas aider : le produit vaut 0.
- Le lot de calibrage est tiré une fois par tâche avec une graine fixe.

## 4. Bras (3 graines : 0, 1, 2 ; mêmes tâches, même ordre)

| bras | ensemble entraîné en phase 2 |
|---|---|
| A | tous les neurones (référence) |
| B | les neurones neufs seulement |
| C | neufs + 10 % des existants les mieux notés |
| D | neufs + 25 % des existants les mieux notés |
| E | neufs + 25 % des existants tirés au hasard (graine fixe) |
| F | neufs + 25 % des existants les plus proches en position des neufs |

## 5. Mesures

- exactitude par tâche de phase 2 (jeu de test), avec l'ensemble d'activation de la tâche ;
- rétention des 8 tâches de phase 1 après la phase 2 (avec leurs étiquettes) ;
- exactitude du routeur, globale et sur les paires ambiguës ;
- part réelle du réseau modifiée par pas : neurones entraînés / H, et paramètres mis à jour ;
- neurones ajoutés en phase 2, durée du run, secondes par pas, RSS max ;
- courbe exactitude de test en phase 2 contre nombre de pas (point tous les 25 pas).

## 6. Critère de sélection, décidé d'avance

Un bras sélectionné (C, D ou F) est **RETENU** si les quatre conditions tiennent :

1. **Temps par pas** : `ms/pas` du bras ≤ 0,70 × `ms/pas` de A (au moins 30 % de moins).
   Mesuré sur les pas d'entraînement seuls, hors évaluation.
2. **Rétention** : rétention moyenne des 8 tâches de phase 1 ≥ rétention de A − 0,02.
3. **Bat le hasard** : exactitude moyenne en phase 2 ≥ celle de E + 0,05 (écart net).
4. **Écart entre graines plus petit que le gain** : (max − min sur les 3 graines) du bras
   < (exactitude du bras − exactitude de E).

Sinon le bras est **REJETÉ** et on garde A.
Le temps total pour atteindre l'exactitude de A est mesuré et reporté (critère secondaire,
informatif : il ne remplace pas la condition 1).

## 7. Tests

Les 11 tests de la v1 doivent passer. On ajoute : masque de sélection bien appliqué,
poids non sélectionnés gelés bit à bit, tirage aléatoire reproductible, score d'utilité
calculé sur les seuls neurones attendus, top-k qui prend bien les meilleurs scores.

## 8. Limites assumées d'avance

- 3 graines : les écarts < 0,02 sont dans le bruit ; le critère 4 protège contre ça.
- Le score est mesuré avec une tête de sortie encore peu entraînée (30 pas d'échauffement) :
  c'est une mesure de « marge de progression », pas de « valeur absolue ».
- Les tâches restent synthétiques et petites ; les chiffres ne se transfèrent pas au vrai
  P.U.L.S.E.
- Aucune comparaison avec les chiffres du projet réel.
