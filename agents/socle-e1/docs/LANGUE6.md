# Langue, pièce 6 — calcul égal, courbes courantes et capacité

Date : 14 décembre 2026. Budget : 100 minutes d'horloge. Un seul run à la fois
pour les deux cellules 2×2. Aucun fichier E9 modifié ; le jeu de test gelé garde
son SHA `1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30`.

## Résumé

Le 2×2 refait **seul** confirme le diagnostic, mais pas la valeur absolue de la
pièce 5 :

| cellule, 15 min, 2 graines | pas (min–max) | bpc validation | bpc test |
|---|---:|---:|---:|
| BPE 4 000 + AdamW | 7 557–7 667 | **2,094358** (2,089704–2,099013) | 2,242567 |
| BPE 1 024 + SGD | 10 014–10 660 | **2,335881** (2,331933–2,339829) | 2,511268 |
| écart | | **+0,241523** | +0,268701 |

Le run BPE 4 000 + AdamW retrouve **2,0944**, très proche de E9 à 15 min
(2,0903). Le parallélisme de la pièce 5 coûtait donc **0,04 à 0,05 bit**, pas
l'écart entier. **Le retard de BPE 1 024 + SGD est réel : 0,2415 bit**, et il ne
vient pas du parallélisme.

La courbe E10 avec les poids courants n'a pas pu être refaite aux quatre
paliers : elle demande 120 minutes par graine. Les points disponibles sont
**2,3319 à 15 min** et **2,1668 à 120 min** pour les poids courants ; les poids
EMA étaient à 3,6085 et 3,6332 aux mêmes âges. Les poids courants baissent donc
encore entre 15 et 120 min, mais **30 et 60 min ne sont pas mesurés** : on ne
peut pas dire s'ils plafonnent après 60.

La capacité `d_model=16` reste à **2,0275 bpc** et **B = 2/30 + 0/30**. La
tentative `d_model=24` (une graine) donne **1,9495 bpc** et **0/30** : B ne
décolle pas quand le bpc baisse.

## 1. 2×2 à calcul égal

Les deux cellules ont été rejouées **une par une**, avec 2 threads, 15 minutes
murales, poids courants, même modèle de 125 104 paramètres, même corpus, même
test de 40 phrases. Les fichiers sont `results/e12_runs.csv` et
`results/e12_matrix.csv`.

| run | seed | pas | bpc validation | bpc test |
|---|---:|---:|---:|---:|
| BPE 4 000 + AdamW | 0 | 7 557 | 2,089704 | 2,252193 |
| BPE 4 000 + AdamW | 1 | 7 667 | 2,099013 | 2,232940 |
| BPE 1 024 + SGD | 0 | 10 014 | 2,331933 | 2,489980 |
| BPE 1 024 + SGD | 1 | 10 660 | 2,339829 | 2,532556 |

Paramètres : AdamW lr **0,003**, weight decay **0,01** ; SGD lr **1,0**,
momentum **0,9**, nesterov, weight decay **0** ; batch **8**, séquence **128**,
sans warmup, sans cosinus, sans EMA.

Comparaison avec la pièce 5, qui tournait à quatre processus :

| cellule | pièce 5, 4 runs | pièce 6, seul | gain du solo |
|---|---:|---:|---:|
| BPE 4 000 + AdamW | 2,134126 | **2,094358** | **−0,039768** |
| BPE 1 024 + SGD | 2,382644 | **2,335881** | **−0,046763** |

Les deux cellules gagnent presque le même quart de bit. L'écart entre elles
passe de 0,2485 à **0,2415** : il **tient**. La conclusion de la pièce 5 reste
donc valable pour l'ordre des facteurs, mais la valeur absolue de BPE 4 000 +
AdamW doit être remplacée par **2,0944**, pas 2,1341.

## 2. Courbes avec les poids courants

La pièce 4 avait publié les poids **EMA**. La pièce 5 a montré que le checkpoint
E10 final, en poids courants, vaut **2,166822 bpc** contre 3,647976 en EMA.

| poids | 15 min | 30 min | 60 min | 120 min |
|---|---:|---:|---:|---:|
| EMA, graine 0 (pièce 4) | 3,625851 | 3,618775 | 3,619231 | 3,647976 |
| EMA, graine 1 (pièce 4) | 3,608546 | 3,604152 | 3,605166 | 3,633220 |
| courants, graine 0 | **2,331933** (E12) | **non mesuré** | **non mesuré** | **2,166822** |
| courants, graine 1 | **2,339829** (E12) | **non mesuré** | **non mesuré** | non mesuré |

Les poids courants sont **meilleurs que l'EMA de 1,3 à 1,5 bit** à tous les
âges connus. Ils baissent encore de **0,165 bit** entre 15 et 120 min
(graine 0) : le problème n'est pas seulement la durée, mais la courbe est
encore descendante sur cette fenêtre. **30 et 60 min manquent** ; la question
« plafonnent-ils après 60 ? » n'est donc **pas tranchée**.

Pourquoi ce trou : les quatre runs 2×2 seuls prennent 60 minutes. Une courbe
E10 15/30/60/120 sur deux graines prend 240 minutes ; sur une graine, 120
minutes. Le budget de 100 minutes ne permet pas les deux. J'ai choisi la
correction du 2×2, qui était la priorité 1.

## 3. Contrôle de conversion

La formule reste `bpc = NLL_total(nats) / (caractères source × ln 2)`, avec les
longueurs réelles des jetons cibles. Le test couvre **1 608** caractères avec
BPE 4 000 et **1 620** avec BPE 1 024, soit 0,74 % d'écart ; la validation
couvre 1 462 968 et 1 462 816 caractères, soit 0,01 %. Ce n'est pas la cause de
l'écart.

Les quatre checkpoints E12 ont été rechargés par `e11_measure.py` et les bpc
validation et test ont été refaits par forward passes indépendantes : les huit
contrôles (`val_bpc_match` et `test_bpc_match`) sont à `true`. Détail :

| run | bpc validation | bpc test |
|---|---:|---:|
| e12 BPE 4 000 + AdamW s0 | 2,089704 | 2,252193 |
| e12 BPE 4 000 + AdamW s1 | 2,099013 | 2,232940 |
| e12 BPE 1 024 + SGD s0 | 2,331933 | 2,489980 |
| e12 BPE 1 024 + SGD s1 | 2,339829 | 2,532556 |

Les écarts stocké/refait sont inférieurs à `1e-5` ; les JSON sont dans
`results/e11_measure_e12_*.json`.

## 4. Capacité

Rappel de la pièce 5, `d_model=16` (198 082 paramètres, deux graines, 15 min) :

- bpc validation : **2,027668** et **2,027395** (moyenne 2,027532)
- bpc test : 2,192625 et 2,226153
- B : **2/30** (graine 0) et **0/30** (graine 1)

Tentative `d_model=24`, une graine, 15 min, un seul run :

| graine | paramètres | pas | bpc validation | bpc test | B |
|---|---:|---:|---:|---:|---:|
| 0 | 297 066 | 7 347 | **1,949530** | **2,160200** | **1 / 30** |

La taille 24 gagne **0,1449 bit** contre la cellule AdamW de base (2,0944),
soit plus que la taille 16 (0,0668). Mais B ne décolle pas : 1/30 pour la
graine 0 (échantillon 04 : « c'est bien a ma tante »), contre 2/30 pour la
taille 16. Le gain de bpc ne se transforme pas en phrases correctes.

**Limite de protocole** : le point 16 vient de la pièce 5 (deux runs en
parallèle, 5 746 pas par graine) ; le point 24 est un run solo (7 347 pas). La
différence 16/24 mélange donc taille et conditions de calcul. Le gain de 0,078
bit entre 16 et 24 n'est pas attribuable à la taille seule.

## 5. Points de B par 0,1 bit

Le point de départ BPE 4 000 + AdamW à 15 min vaut 2,0944 bpc. Le seul point
de B de référence à 15 min est **0/30** pour E10 (BPE 1 024 + SGD) ; B n'a pas
été relu pour la cellule AdamW de base. Le calcul ci-dessous est donc
**indicatif**, pas une pente propre :

- `d_model=16` gagne **0,0668 bit** (2,0944 → 2,0275) et passe de 0 à **2/30** ;
  cela fait environ **3 points de B pour 0,1 bit** gagné (2 × 0,1 / 0,0668) ;
- `d_model=24` gagne **0,1449 bit** (2,0944 → 1,9495) et passe à **1/30** ;
  le taux tombe donc à environ **0,7 point de B pour 0,1 bit** à cette taille.

La relation n'est pas monotone : 0 → 2 → 1 points de B pour 0,067 puis 0,145
bit gagnés. La taille 16 garde le B le plus élevé (2/30 sur une graine) ; la
taille 24 donne 1/30 et 0/30 sur deux graines. La base AdamW n'a pas de
lecture B à 15 min. **B ne décolle pas dans cette plage.** Le seuil 20/30
n'est pas approché.

## 6. Verdict par point

1. **2×2 à calcul égal** : **réussi**. Quatre runs seuls, 2 graines, 7 557–10 660
   pas ; l'écart de **0,2415 bit** tient. Le parallélisme expliquait 0,04–0,05
   bit, pas 0,23.
2. **Courbes courantes/EMA aux quatre paliers** : **partiel**. 15 et 120 min
   pour les poids courants, 30 et 60 min manquants ; impossible de trancher le
   plateau après 60.
3. **Capacité** : **partiel**. `d_model=16` (2 graines) et `d_model=24`
   (une graine) à 15 min ; pas de 60 min, pas de 2e graine pour 24, pas de
   courbe B par taille. B fait 2/30 puis 1/30 : il ne décolle pas.
4. **Tests** : 185 existants + 2 E12 = **187 tests** ; voir le résultat final.
5. **Contraintes** : SHA intact, E9 intact, un run à la fois pour E12,
   `docs/recherche/` non modifié.

**Verdict global : partiel.** La correction 2×2 est faite et l'écart est réel.
La courbe courante n'est pas complète, et aucune taille ne fait décoller B.

## 7. Prochaine pièce recommandée

1. Rejouer E10 **une graine, 120 min**, en sauvegardant les poids courants et
   EMA à 15/30/60/120. C'est 120 minutes, pas 240 ; c'est le minimum pour
   répondre au plateau.
2. Faire `d_model=24` sur **deux graines**, 15 min, un run à la fois, et lire B
   sur 30 échantillons par graine. Puis 60 min sur la meilleure taille.
3. Ne pas lancer de run long de 6 h : B est à 2/30 au mieux, et le bpc reste
   au-dessus de E9.

## 8. Fichiers

- `experiments/e11_ablation.py` : entraîneur commun.
- `experiments/e12_collect.py` : `results/e12_runs.csv`, `e12_matrix.csv`.
- `tests/test_e12.py` : formule et présence des deux graines.
- `results/e11_measure_e12_*.json`, `results/e12_measure_*.log` : contrôle
  indépendant des quatre checkpoints E12.
- `results/e11_runs/e12_bpe4000_adamw_s0|s1/`,
  `e12_bpe1024_sgd_s0|s1/`, `e12_arch_d24_s0/`.
- `results/e12_logs/` : journaux des runs seuls.
