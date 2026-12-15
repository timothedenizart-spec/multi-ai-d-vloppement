# P.U.L.S.E. — deuxième passage : réparer l'effondrement, puis juger

Critère fixé dans la consigne **avant** les runs et codé dans `scripts/summarize_repair.py`
(fichier écrit à 18 h 31, runs officiels terminés à 18 h 57) : la piste est **retenue** si
un bras bat `base_wide` d'au moins 0,05 bit de bpc test, garde un rang effectif ≥ 0,25 en
fin d'entraînement, bat la copie naïve à l'horizon 4, et si l'écart entre graines est plus
petit que le gain. Sinon elle est **rejetée**.

Tous les chiffres viennent de `results/summary_pass2.md`, `results/rank_curve.csv`,
`results/horizon.csv`, `results/language.csv`, `results/cost.csv`, `results/runs/*.json`.
15 tests unitaires passent (`.venv/bin/python -m pytest tests -q`).

## 1. Ce que j'ai changé pour l'effondrement

Quatre changements, tous retenus et actifs par défaut :

- **(a) charnière de variance visant un écart-type de 1 par dimension** (`relu(1 − std)`),
  appliquée aux latents prédits **et** au latent de contexte, plus décorrélation entre
  dimensions, plus **blanchiment périodique** (moyenne et racine carrée inverse de la
  covariance des latents cibles, recalculées tous les 250 pas, appliquées aux deux côtés
  avant la perte cosinus).
- **(b) prédicteur plus profond que l'encodeur** : 3 couches, largeur 4·d (48 → 192 → 192 → 48),
  une requête apprise par horizon ; arrêt de gradient sur la cible maintenu et testé.
- **(c) coefficients ×10** : variance 10,0 et décorrélation 0,4 (contre 1,0 et 0,04), et
  latents normalisés (blanchis) avant la perte.
- **(d) équilibrage des gradients** (ajouté après mesure) : pour `aux_sh`, la norme du
  gradient de la perte latente est plafonnée à la moitié de celle du gradient de langue.
  Sans lui, la perte auxiliaire noie la langue.

Ce que chaque changement a apporté, mesuré sur trois diagnostics (graine 0, 4000 pas) :

| configuration | rang final / 48 | test bpc | cos h4 − copie |
|---|---|---|---|
| (a)+(b)+(c) sans (d) | 0,44 | 3,2477 | −0,071 |
| (a)+(b)+(c) sans régularisation du latent de contexte | 0,09 | 2,9333 | −0,470 |
| (a)+(b)+(c)+(d) | 0,307 | 2,2492 | +0,072 |

Deux enseignements nets. Le blanchiment seul ne tient pas le rang : c'est la charnière de
variance sur le **latent de contexte** qui le tient (0,09 → 0,31–0,44). Et cette
régularisation coûte du bpc tant que le gradient auxiliaire n'est pas équilibré (2,93 ou 3,25
contre 2,25).

## 2. Courbe du rang effectif (rang / 48), runs officiels

`aux_sh`, λ = 0,1, graine 0 :
```
    0 | ###############################          0.768
  500 | #########                                0.228
 1000 | ##########                               0.244
 1500 | ###########                              0.273
 2000 | ###########                              0.278
 2500 | ############                             0.291
 3000 | ############                             0.293
 3500 | ############                             0.302
 4000 | ############                             0.307
```
`aux_sh`, λ = 0,1, graine 1 :
```
    0 | ###############################          0.781
  500 | ##########                               0.256
 1000 | ###########                              0.267
 1500 | ############                             0.290
 2000 | ############                             0.305
 2500 | #############                            0.324
 3000 | ##############                           0.338
 3500 | ##############                           0.340
 4000 | ##############                           0.344
```
`inject`, λ = 0,1, graine 0 :
```
    0 | ###############################          0.777
  500 | #####                                    0.129
 1000 | ######                                   0.155
 1500 | #######                                  0.180
 2000 | ########                                 0.206
 2500 | #########                                0.230
 3000 | ##########                               0.248
 3500 | ##########                               0.255
 4000 | ##########                               0.260
```
`inject`, λ = 0,1, graine 1 :
```
    0 | ###############################          0.782
  500 | #######                                  0.187
 1000 | ###########                              0.280
 1500 | #############                            0.324
 2000 | #############                            0.337
 2500 | ##############                           0.340
 3000 | ##############                           0.347
 3500 | ##############                           0.353
 4000 | ##############                           0.355
```

Il y a un **creux** au pas 500 (0,13 à 0,26) : le rang s'écrase d'abord, puis remonte
régulièrement jusqu'à 0,31–0,36. Le rang final passe le seuil de 0,25, mais le creux
existe et je ne le cache pas. Entre le pas 1000 et le pas 4000, le rang ne s'écrase plus.

## 3. Les trois bras (4000 pas, graines 0 et 1, mêmes réglages)

| bras | params total | val bpc | test bpc | étendue graines | λ |
|---|---|---|---|---|---|
| `base_wide` (témoin) | 275 072 | 2,0979 | 2,1615 ± 0,0167 | 0,0333 | — |
| `aux_sh` | 297 248 | 2,2049 | 2,2625 ± 0,0133 | 0,0265 | 0,1 |
| `inject` | 342 168 | 2,3599 | 2,4050 ± 0,0510 | 0,1020 | 0,1 |

Le LM garde 182 336 paramètres dans les trois cas ; `aux_sh` ajoute 114 912 paramètres de
module JEPA, `inject` 155 520 + 4 312.

## 4. Visée à plusieurs horizons (segments de 8 tokens)

| bras | horizon | cos(prédiction, cible) | cos(copie naïve, cible) | écart |
|---|---|---|---|---|
| `aux_sh` | 1 | 0,3555 | 0,2509 | **+0,1046** |
| `aux_sh` | 4 | 0,3228 | 0,2568 | **+0,0660** |
| `aux_sh` | 8 | 0,3353 | 0,2614 | **+0,0740** |
| `inject` | 1 | 0,1525 | 0,2102 | −0,0578 |
| `inject` | 4 | 0,1861 | 0,2318 | −0,0457 |
| `inject` | 8 | 0,2123 | 0,2215 | −0,0092 |

`aux_sh` prédit mieux que la copie naïve aux trois horizons, y compris à 4 et 8 segments.
`inject` ne la bat à aucun horizon.

## 5. Coût

| bras | params total | s/pas | min/run | RSS max |
|---|---|---|---|---|
| `base_wide` | 275 072 | 0,060 | 4,0 | 478 Mo |
| `aux_sh` | 297 248 | 0,083 | 5,6 | 617 Mo |
| `inject` | 342 168 | 0,057 | 3,8 | 623 Mo |

## 6. Verdict selon le critère écrit

| bras | gain vs `base_wide` | ≥ 0,05 | rang final | ≥ 0,25 | visée h4 − copie | > 0 | étendue graines | < gain | verdict |
|---|---|---|---|---|---|---|---|---|---|
| `aux_sh` | −0,1010 | NON | 0,325 | OK | +0,0660 | OK | 0,0265 | NON | **REJETÉE** |
| `inject` | −0,2435 | NON | 0,307 | OK | −0,0457 | NON | 0,1020 | NON | **REJETÉE** |

**La piste JEPA est REJETÉE.** L'effondrement est réparé (rang 0,31–0,34 en fin
d'entraînement), la visée multi-horizon fonctionne pour `aux_sh` (+0,066 à l'horizon 4),
mais le bpc est **0,1010 bit plus mauvais** que le témoin de paramètres. Le premier critère
tombe, et donc la piste tombe.

## 7. Ce que je n'ai pas mesuré

- Trois tailles de modèle non testées, un seul corpus, deux graines, CPU seulement.
- Pas d'ablation isolée du blanchiment à coefficient de charnière constant, ni du prédicteur
  3 couches contre 1 couche : les quatre changements sont arrivés ensemble, sauf la
  régularisation du latent de contexte et l'équilibrage des gradients, testés séparément.
- Pas de sonde au-delà du POS par règles, pas de tâche aval réelle.
- Pas de comparaison avec les chiffres du projet P.U.L.S.E.
- Le creux de rang au pas 500 n'est pas expliqué (candidats : EMA chaude, blanchiment
  initial sur des latents aléatoires) et n'a pas été instrumenté.

## 8. Recommandation finale

**Abandonner la piste JEPA comme signal d'entraînement du LM** à cette échelle.
Le chiffre qui le justifie : avec l'effondrement réparé et la visée validée à l'horizon 4,
`aux_sh` coûte **+0,1010 bit par caractère** contre un témoin de même famille, et
`inject` **+0,2435**. Aucun réglage testé n'a fait mieux que le témoin.

Ce qui reste utilisable : le module JEPA réparé comme **analyseur** de représentations
(rang tenu à 0,31–0,34, visée meilleure que la copie naïve à 1, 4 et 8 segments), hors du
gradient du LM — c'est-à-dire sans effet sur le modèle de langue, donc sans intérêt pour
P.U.L.S.E. si le but est d'améliorer la langue.
