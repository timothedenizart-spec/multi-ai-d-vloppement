# Pièce 15 — couches : self-refinement et LSTM amélioré

Question : ajouter des couches suffit-il à faire monter le top-1 de contenu et les suites exactes ? Réponse courte : **non. Les trois bras B, C et D sont rejetés.** Le meilleur gain de top-1 position 1 est **+1,0 point** (B et D), et **aucun bras n’a une seule suite de 4 tokens exacte en teacher forcing**.

## 1. Architecture testée

### Self-Refinement (bras B)

Deux passes sur l’état caché final du backbone :

```
h' = h + sigmoid(gate([h ; c ; h_prev])) * MLP([h ; c ; h_prev])
```

- `c` est une **moyenne pondérée causale** des états du backbone : la position t ne voit que les positions ≤ t, puis une projection dédiée la ramène dans l’espace du modèle. Une moyenne globale aurait laissé voir le futur.
- `h_prev` est l’état de la passe précédente ; à la première passe, c’est l’état d’entrée.
- `MLP` a ses propres poids, une couche cachée de taille d, GELU, et ne partage rien avec le backbone.
- LayerNorm avant la première passe, entre les passes, et en sortie.
- K = 2.

Le layer ajoute **18 961 paramètres** au d48 : 624 499 contre 605 538.

### LSTM amélioré (bras C)

Le CTM récurrent du socle est **remplacé**, pas empilé :

- LSTM unidirectionnel, biais de la porte d’oubli initialisé à **1,0** ;
- LayerNorm sur les entrées et sur les états de sortie ;
- connexion résiduelle de sortie ;
- **cycle de deux cellules enchaînées avec poids partagés** : la sortie de la première repasse dans le même LSTM.

Le choix partagé est entraîné comme bras C. Un cinquième run, **C non partagé**, a été entraîné avec le même budget pour trancher : deux cellules indépendantes. Le remplacement du CTM donne **617 153 paramètres** au partagé, soit +11 615 seulement ; le non-partagé en a **635 969**, soit +18 816.

### Les deux (bras D)

LSTM amélioré puis self-refinement, **636 114 paramètres**, soit +30 576.

## 2. Entraînement

Même recette que la référence : BPE 1024, corpus actuel, batch 8, seq 128, AdamW lr 3e-3, weight decay 0,01, clip 1,0, **2 800 pas**, une graine, un seul run lourd à la fois.

| bras | paramètres | temps | s/pas | RSS max | bpc validation | bpc test |
|---|---:|---:|---:|---:|---:|---:|
| A contrôle pièce 13 | 605 538 | 497,5 s | 0,1777 | non mesuré | 1,972247 | 2,193953 |
| B self-refinement | 624 499 | 383,7 s | 0,1371 | 649,1 Mo | 1,963683 | 2,179208 |
| C LSTM partagé | 617 153 | 374,2 s | 0,1336 | 573,2 Mo | 1,932749 | **2,139791** |
| C LSTM non partagé | 635 969 | 348,4 s | 0,1244 | 568,5 Mo | 1,929357 | 2,154146 |
| D les deux | 636 114 | 370,0 s | 0,1322 | 608,4 Mo | **1,928675** | 2,169444 |

Les temps des nouveaux runs sont plus bas que celui du contrôle de la pièce 13 ; ils ont été mesurés sur la même machine mais pas le même jour, donc je ne présente pas les couches comme plus rapides. La mémoire est le RSS maximal du processus d’entraînement ; le contrôle réutilisé n’a pas de RSS d’entraînement.

## 3. Top-1 par position

Même jeu de 200 segments filtrés, même script.

| bras | p1 | p2 | p3 | p4 |
|---|---:|---:|---:|---:|
| A contrôle | 2,50 % | 15,50 % | 22,00 % | 10,00 % |
| B self | **3,50 %** | 13,50 % | 21,00 % | 12,50 % |
| C LSTM partagé | 3,00 % | 13,50 % | 22,50 % | **15,50 %** |
| C LSTM non partagé | 3,00 % | 13,00 % | 22,00 % | 13,50 % |
| D les deux | **3,50 %** | 15,50 % | 22,50 % | **15,50 %** |

### Top-5

| bras | p1 | p2 | p3 | p4 |
|---|---:|---:|---:|---:|
| A | 14,00 % | 33,00 % | 42,50 % | 30,00 % |
| B | **17,00 %** | 33,50 % | 43,00 % | 30,00 % |
| C partagé | 11,00 % | 33,00 % | 43,00 % | 31,50 % |
| C non partagé | 13,50 % | 31,50 % | 42,50 % | 29,50 % |
| D | 12,50 % | 34,50 % | 43,00 % | 30,00 % |

### Top-50, entropie, rang

| bras | top-50 p1–p4 | entropie p1–p4 (bits) | rang moyen p1–p4 |
|---|---|---|---|
| A | 63,5 / 68,5 / 71,5 / 69,5 % | 6,12 / 5,50 / 5,07 / 5,22 | 90,0 / 80,5 / 73,3 / 79,1 |
| B | 62,5 / 67,0 / 72,0 / 69,5 % | 6,14 / 5,44 / 4,98 / 5,18 | 90,4 / 76,2 / 65,6 / 74,1 |
| C partagé | 60,0 / 69,5 / 74,0 / 70,0 % | 6,04 / 5,45 / 4,86 / 5,14 | 88,5 / 74,8 / 61,6 / 75,3 |
| C non partagé | 59,0 / 68,0 / 73,0 / 70,0 % | 6,08 / 5,43 / 4,94 / 5,12 | 87,6 / 75,7 / 61,5 / 74,8 |
| D | 60,0 / 69,0 / 71,0 / 70,0 % | 6,02 / 5,40 / 4,92 / 5,15 | 91,4 / 76,2 / 65,0 / 74,8 |

Le LSTM est un peu plus net aux positions 3–4 (entropie et rang), mais cela ne se traduit pas en top-1 position 1. Le self-refinement améliore le top-5 position 1 (17 % contre 14 %) sans gagner en top-1.

## 4. Teacher forcing et suites exactes

| bras | teacher 4/4 sur 200 | teacher 4/4 sur 30 | libre 4/4 sur 200 | libre 0/30 |
|---|---:|---:|---:|---:|
| A | 0/200 | 0/30 | 0/200 | 0/30 |
| B | 0/200 | 0/30 | 0/200 | 0/30 |
| C partagé | 0/200 | 0/30 | 0/200 | 0/30 |
| C non partagé | 0/200 | 0/30 | 0/200 | 0/30 |
| D | 0/200 | 0/30 | 0/200 | 0/30 |

**Aucune suite exacte**, même avec les vrais tokens précédents. Le critère « au moins 1 échantillon sur 30 » n’est rempli par aucun bras.

## 5. Référence 4-grammes

Ordre 4 sur le corpus actuel : top-1 **4,5 / 17,0 / 27,0 / 25,0 %**, top-5 **16,0 / 31,5 / 45,5 / 35,5 %**, top-50 **31,5 / 43,5 / 57,0 / 52,0 %**. Les cinq modèles restent sous cette référence en top-1 aux quatre positions. Les couches n’ont pas rendu le prochain token de contenu plus prévisible que le 4-gramme.

## 6. Critère écrit et verdict par bras

Critère : retenu si **+5 points de top-1 p1**, ou **≥1 suite exacte teacher sur 30**, ou **bpc validation -0,05 sans dégrader top-1 p1**. Sinon rejeté.

| bras | delta top-1 p1 | teacher 1/30 | delta bpc validation | retenu ? |
|---|---:|---:|---:|---|
| B self | +1,0 pt | non (0/30) | -0,008564 | **REJETÉ** |
| C LSTM partagé | +0,5 pt | non (0/30) | -0,039498 | **REJETÉ** |
| C LSTM non partagé | +0,5 pt | non (0/30) | -0,042890 | **REJETÉ** |
| D les deux | +1,0 pt | non (0/30) | -0,043572 | **REJETÉ** |

**C est le cas limite :** sa bpc de validation baisse de **0,0395**, à **0,0105** du seuil. Sa bpc de **test** baisse de **0,0542**, au-delà de 0,05. Je ne le retiens pas sur le test : toutes les comparaisons de la pièce sont faites sur la validation, et sélectionner sur le test serait incorrect. C est donc rejeté, avec la mention « proche du seuil sur la validation, au-delà sur le test ».

### Partagé ou non partagé ?

Le non partagé a une meilleure bpc de validation de **0,0034** (1,929357 contre 1,932749), mais une **moins bonne bpc de test** de **0,0144** (2,154146 contre 2,139791), un top-1 p2/p4 plus bas, et **18 816 paramètres de plus**. Le petit gain de validation ne tient pas sur le test. **Je garde le cycle partagé**, moins cher et meilleur sur le held-out. Les deux restent rejetés par le critère.

Aucun bras ne dégrade nettement le top-1 p1 ; C est seulement à +0,5 point. Le self-refinement seul et les deux couches donnent le même +1,0 point : **aucun gain d’empilement**.

## 7. Non mesuré

- Une seule graine par bras, y compris le non-partagé. Aucune deuxième graine : aucun bras n’est retenu.
- Le LSTM non partagé est entraîné, mais avec une seule graine. Aucun cycle à 1 ou 3 cellules.
- Aucun B manuel sur 30 échantillons : les suites exactes sont à zéro, donc la grille B n’aurait pas de base utile. Non mesuré.
- Aucun top-1 global ; uniquement par position.
- Aucun d96, aucun seq_len 256.
- Aucune mémoire GPU : tout est CPU ; le RSS est la mémoire du processus.
- Aucun test de stabilité sur plusieurs graines.

## 8. Prochaine pièce proposée

**Deux graines du LSTM C et du bras D, puis une ablation du cycle (1 cellule, 2 cellules partagées, 2 cellules non partagées) au même budget.** C est le seul bras proche du critère bpc ; il faut savoir si ses -0,0395 de validation sont stables ou du bruit. Si le top-1 p1 reste sous +5 et le teacher à 0/30, arrêter les couches et revenir à l’objectif ou au contexte.

## 9. Fichiers

- `pulse/e21_layers.py` : self-refinement causal, LSTM amélioré, wrapper des quatre bras.
- `experiments/e21_train.py` : quatre runs de 2 800 pas, dont le non-partagé.
- `experiments/e21_autopsy.py` : autopsie E19, teacher 30/200, décision.
- `tests/test_e21.py` : causalité, biais d’oubli, cycle partagé, formes.
- `results/e21_arms.csv` : paramètres, temps, RSS, bpc, top-1 p1, teacher.
- `results/e21_positions.csv` : top-1/5/50, entropie, rang.
- `results/e21_joint.csv` : teacher 200 et 30, libre, corrélations.
- `results/e21_ngram.csv` : référence 4-grammes.
- `results/e21_decision.csv` : critère et rejet par bras.
- `results/e21_runs/` : trois checkpoints, journaux et résumés.
- `results/e21_autopsy.log` : sortie complète.
