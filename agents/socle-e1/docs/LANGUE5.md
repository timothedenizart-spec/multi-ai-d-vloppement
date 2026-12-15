# Langue, pièce 5 — l'écart E9/E10 : mesure ou recette ?

Date : 14 décembre 2026. Machine : 4 cœurs visibles, 2 cœurs utiles en pratique.
Budget : 90 minutes d'horloge. Tous les chiffres viennent des fichiers
`results/e11_*` et des commandes de ce document. Aucun fichier E9 n'a été
modifié ; les 40 phrases gelées de E10 sont intactes (SHA
`1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30`).

## Résumé

L'écart de **1,56 bit** entre E9 et E10 n'est pas un effet de la recette. C'est
d'abord un **écart de mesure** : E9 évalue les poids courants, E10 évalue les
poids **EMA**. Sur le checkpoint final E10, les poids courants donnent
**2,1668 bpc** ; les poids EMA donnent **3,6480 bpc**. L'EMA explique donc
**1,48 bit** de l'écart. Le reste est faible.

L'ablation 2×2, avec les poids courants et les mêmes 15 minutes, donne :

| cellule | bpc validation (2 graines) | bpc test | écart validation |
|---|---:|---:|---:|
| BPE 4 000 + AdamW | **2,1341** (2,1264–2,1418) | 2,2603 | référence |
| BPE 4 000 + SGD | 2,1665 (2,1622–2,1708) | 2,3308 | **+0,0324** |
| BPE 1 024 + AdamW | 2,3655 (2,3623–2,3687) | 2,5002 | **+0,2314** |
| BPE 1 024 + SGD | 2,3826 (2,3798–2,3855) | 2,5388 | **+0,2485** |

Après contrôle, l'optimiseur coûte **0,03 bit**, le tokeniseur environ
**0,23 bit**. Le problème n'est pas un run de 6 h, et il n'y a pas lieu de
balayer le lr : le déclencheur prévu (écart de 1,56 bit qui survit au contrôle)
n'existe pas.

## 1. Le contrôle de la mesure

Formule utilisée partout :

```
bpc = NLL_total(nats) / (caractères_source_couverts × ln 2)
bits_par_jeton = NLL_total(nats) / (jetons_couverts × ln 2)
bpc = bits_par_jeton / (caractères_source / jetons)
```

Le nombre de caractères est la somme des longueurs réelles des jetons cibles
(`lens[1:]`), pas le nombre de jetons. Les deux tokeniseurs donnent des
longueurs différentes, et la conversion les utilise.

### Détail pour une cellule : BPE 1 024 + SGD, graine 0

Fichier `results/e11_runs/e11_bpe1024_sgd_s0/summary.json` :

- NLL validation : **2 418 806,203827 nats**
- jetons validation : **522 880**
- caractères source couverts : **1 462 816**
- bits par jeton : `2 418 806,203827 / (522 880 × ln 2)` = **6,673806**
- caractères par jeton : `1 462 816 / 522 880` = **2,797613**
- bpc : `6,673806 / 2,797613` = **2,385536**
- contrôle direct : `2 418 806,203827 / (1 462 816 × ln 2)` = **2,385536**

Test, même cellule :

- NLL test : **2 829,366989 nats**
- caractères source : **1 620**
- bpc test : `2 829,366989 / (1 620 × ln 2)` = **2,519700**

La conversion est correcte. Le test couvre 1 620 caractères avec BPE 1 024 et
1 608 avec BPE 4 000 : le premier jeton de contexte, qui n'est pas prédit, ne
fait pas la même longueur. L'écart est **12 / 1 620 = 0,74 %** ; sur la
validation il est de **152 / 1 462 816 = 0,01 %**. Il ne peut pas créer 1,56 bit.

Le contrôle indépendant `e11_measure.py --all` recharge les quatre checkpoints
et refait les forward passes, sans `evaluate_tokens` ni le trainer :

| cellule | bpc validation stocké | bpc validation refait | bpc test stocké | bpc test refait |
|---|---:|---:|---:|---:|
| BPE 4 000 + AdamW | 2,126415 | **2,126415** | 2,251990 | **2,251990** |
| BPE 4 000 + SGD | 2,162190 | **2,162190** | 2,342824 | **2,342824** |
| BPE 1 024 + AdamW | 2,362317 | **2,362317** | 2,478379 | **2,478379** |
| BPE 1 024 + SGD | 2,385536 | **2,385536** | 2,519700 | **2,519700** |

Les quatre cellules passent le contrôle (`val_bpc_match` et `test_bpc_match`
à `true` dans `results/e11_measure_*.json`).

### Le vrai écart : EMA contre poids courants

Le code E10 fait `ema_metrics(...)` puis teste les poids EMA. Le code E9 teste
`model` directement. Ce ne sont pas les mêmes poids.

| run | poids | bpc validation | bpc rapporté par la pièce 4 |
|---|---|---:|---:|
| E10 s0, 120 min | courants | **2,166822** | 3,647976 (EMA) |
| E10 s0, 120 min | EMA 0,999 | 3,647976 | 3,647976 |
| E9 s0, 60 min | courants | 2,040667 | 2,040667 |

Le diagnostic a été refait sur le checkpoint E10 s0 : mêmes données, même
modèle, deux jeux de poids. L'EMA est donc la cause principale de l'écart
publié. Ce n'est pas un bug nats/bits : la formule E10 est correcte, mais elle
est appliquée aux mauvais poids pour une comparaison avec E9.

La pièce 4 est laissée telle quelle comme archive. La correction est appliquée
dans E11 : **aucune cellule n'utilise l'EMA**, toutes utilisent les poids
courants.

## 2. Ablation 2×2 à 15 minutes

Même corpus `data/corpus2` (13 251 160 caractères d'entraînement, 1 474 533 de
validation), même modèle de **125 104 paramètres**, même batch de 8 séquences
de 128 jetons, même test gelé de 40 phrases, deux graines.

| paramètre | AdamW | SGD |
|---|---|---|
| lr | **0,003** | **1,0** |
| momentum | 0,9 / 0,999 (betas) | **0,9** |
| nesterov | non | **oui** |
| weight decay | **0,01** | **0,0** |
| batch | **8** | **8** |
| seq_len | **128** | **128** |
| warmup | **non** | **non** |
| cosinus | **non** | **non** |
| EMA | **non** | **non** |
| évaluation | poids courants | poids courants |

Le tokeniseur impose la taille du vocabulaire : 4 000 jetons avec
`adapter_hidden=1866`, ou 1 024 jetons avec `adapter_hidden=4842`. Les deux
configurations ont exactement **125 104** paramètres. Ce n'est donc pas une
ablation de capacité.

Les huit runs sont dans `results/e11_runs.csv` ; les moyennes, minimums et
maximums sont dans `results/e11_matrix.csv`. Chaque run dure 900 s, avec
4 processus en parallèle au premier passage et 4 au second, 1 thread par
processus.

**Limite de calcul** : à quatre processus sur deux cœurs utiles, une cellule
BPE 4 000 fait **3 740 pas** et une cellule BPE 1 024 **4 482 pas** en 15 min.
E9 seul faisait 7 500 pas dans le même temps. Le 2×2 est donc à conditions
égales entre ses huit cellules, mais il n'est pas à compute égal avec le run E9
solo. Le bpc E9 de 2,0903 n'est pas reproduit exactement (2,1264) ; l'écart de
0,25 bit reste valable entre cellules, pas comme comparaison absolue à E9.

## 3. Ce que l'ablation dit

- **Optimiseur** : à tokeniseur égal, AdamW bat SGD de **0,0324 bit**
  (BPE 4 000) et **0,0171 bit** (BPE 1 024). C'est petit, mais cohérent sur les
  deux graines.
- **Tokeniseur** : à optimiseur égal, BPE 4 000 bat BPE 1 024 de **0,2314 bit**
  (AdamW) et **0,2161 bit** (SGD). C'est le facteur dominant après le contrôle.
- **Le lr de SGD** : le balayage demandé n'est pas déclenché. La condition était
  « si l'écart de 1,56 bit tient après contrôle ». Il ne tient pas : l'écart
  maximum est 0,25 bit, et l'optimiseur n'en explique que 0,03.
- **Le bpc test** est plus élevé que la validation pour les quatre cellules
  (2,26 à 2,54), ce qui est attendu sur 40 phrases isolées. Le classement des
  cellules est le même.

## 4. Capacité : une seule tentative

La meilleure cellule est **BPE 4 000 + AdamW**. Une seule augmentation de
capacité a été essayée : `d_model=16` au lieu de 10, même tokeniseur, même
optimiseur, 15 minutes, deux graines. Les résultats sont dans
`results/e11_runs/e11_arch_d16_s0|s1/`.

| graine | paramètres | pas | bpc validation | bpc test | B |
|---|---:|---:|---:|---:|---:|
| 0 | 198 082 | 5 746 | **2,027668** | **2,192625** | **2 / 30** |
| 1 | 198 082 | 5 745 | **2,027395** | **2,226153** | **0 / 30** |

Moyenne validation : **2,027532 bpc**, soit **−0,1066 bit** contre la cellule
BPE 4 000 + AdamW à 125 104 paramètres. Le test baisse aussi (2,193 / 2,226
contre 2,260 en moyenne). La capacité aide donc le bpc, mais faiblement.

Le score B est lu à la main sur 30 échantillons par graine, avec la règle
`results/e10_samples/regle_b.txt` (4 mots corrects, seuil 20/30) :
**2 / 30** pour la graine 0 et **0 / 30** pour la graine 1. Il bouge donc de
0/30 à 2/30, mais il reste très loin du seuil 20/30. Les deux exemples comptés
sont des segments courts et non ambigus (« il fit quelque chose », « il y avait
les deux autres »). Les tags de citation avec « dit il » sans trait d'union
n'ont pas été comptés. Le reste est encore fait de mots inventés ou de
fragments.

## 5. Verdict par point

1. **Contrôle de la mesure** : **réussi**. La formule est en bits par caractère
   source ; le détail d'une cellule est recalculé à la main. Le biais EMA est
   identifié et chiffré : **1,48 bit**. Le contrôle EMA porte sur la graine 0
   (une seule graine) ; les huit cellules 2×2 ont deux graines.
2. **Ablation 2×2, 2 graines** : **réussie**. Les huit runs sont complets ; les
   paramètres d'optimiseur sont écrits ; les quatre cellules ont le même modèle.
3. **Écart après contrôle** : **expliqué**. L'écart passe de 1,56 bit à
   **0,2485 bit** entre E9 et E10 (BPE 4 000/AdamW contre BPE 1 024/SGD), et
   l'optimiseur ne pèse que 0,03 bit.
4. **Balayage du lr** : **non déclenché**. La condition « l'écart tient » est
   fausse.
5. **Capacité et score B** : **partiel**. `d_model=16` gagne **0,1066 bit**
   de validation, mais B ne passe que de 0/30 à **2/30 et 0/30** ; le seuil
   20/30 est encore très loin.
6. **Tests** : **185 tests passent** (179 existants + 6 E11). Les tests E11
   couvrent la formule bpc, les quatre configurations et l'absence de
   warmup/cosinus/EMA.

**Verdict global : partiel.** Le diagnostic et l'ablation sont réussis ; le
chiffre de 1,56 bit était un artefact de mesure. La capacité améliore le bpc et
fait bouger B de 0 à 2/60, mais le niveau B reste un échec.

## 6. Prochaine pièce recommandée

1. Corriger la pièce 4 ou la rejouer avec les poids courants : publier les deux
   courbes (courants et EMA) au lieu d'une seule. La comparaison E9/E10 doit
   toujours utiliser les mêmes poids.
2. Faire une ablation de **capacité** propre : `d_model=16` ou 24, tokeniseur
   BPE 4 000 + AdamW, 15/60 min, deux graines, score B lu à la main. La tentative
   `d_model=16` de cette pièce est un point de départ, pas une conclusion.
3. Ne pas lancer de run long tant que B reste à 0/30.

## 7. Fichiers et reproduction

- `experiments/e11_ablation.py` : entraîneur 2×2 et capacité.
- `experiments/e11_collect.py` : `results/e11_runs.csv`, `e11_matrix.csv`.
- `experiments/e11_measure.py` : recalcul indépendant d'une cellule.
- `experiments/e11_ema_audit.py` : comparaison E10 courants/EMA.
- `tests/test_e11.py` : formule bpc, 125 104 paramètres, absence de
  warmup/cosinus/EMA.
- `results/e11_runs/`, `results/e11_runs.csv`, `e11_matrix.csv`,
  `e11_measure_*.json`, `e11_measure_all.log`, `e11_b_scores.csv`,
  `e11_e10_ema_audit.csv`.

```bash
# une cellule
PYTHONPATH=. python experiments/e11_ablation.py \
  --tokenizer bpe4000 --optimizer adamw --seed 0 --minutes 15

# les huit cellules : boucle sur tokenizer/optimizer/seed

# jointure
PYTHONPATH=. python experiments/e11_collect.py

# contrôle manuel d'une cellule
PYTHONPATH=. python experiments/e11_measure.py --run e11_bpe1024_sgd_s0
```
