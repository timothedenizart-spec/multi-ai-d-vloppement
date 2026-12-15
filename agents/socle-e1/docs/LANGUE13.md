# Pièce 13 — autopsie par position

Question : pourquoi 20–29 % de top-1 global donnent-ils presque jamais 4 jetons corrects d’affilée ? Réponse : **le décodage n’est pas la cause ; la précision est déjà basse au premier token du segment, et les 4-grammes font aussi bien ou mieux. Le 0/30 est normal pour ce régime. Capacité et données restent confondues.**

## 1. Ce qui a été mesuré

Quatre checkpoints, aucun entraînement :

- pièce 11, baseline d48 BPE 1024, 2 800 pas, graines 0 et 1 ;
- pièce 12, budget d48 BPE 1024, 60 min, graines 0 et 1.

Segments : **200 phrases de validation filtrées** sur de la prose réelle, pas des listes de personnages : 10 à 40 mots, au moins une virgule, au moins deux mots fonctionnels et un verbe conjugué parmi les 8 premiers mots. Le préfixe est les 4 premiers mots ; la cible est la suite exacte de **4 tokens BPE** après ce préfixe. Les 30 premiers segments donnent aussi le comptage 0/30 comparable aux pièces précédentes.

Mesures par position 1 à 4, avec le vrai préfixe : top-1, top-5, top-50, entropie en bits, rang moyen du vrai token. Génération libre : 4 argmax successifs depuis le même préfixe.

## 2. Précision par position

Graine 0, les deux checkpoints principaux :

| run | position | top-1 | top-5 | top-50 | entropie (bits) | rang moyen |
|---|---:|---:|---:|---:|---:|---:|
| pièce 11, 2 800 pas | 1 | 2,5 % | 14,0 % | 63,5 % | 6,12 | 90,0 |
| | 2 | 15,5 % | 33,0 % | 68,5 % | 5,50 | 80,5 |
| | 3 | 22,0 % | 42,5 % | 71,5 % | 5,07 | 73,3 |
| | 4 | 10,0 % | 30,0 % | 69,5 % | 5,22 | 79,1 |
| pièce 12, 60 min | 1 | 4,0 % | 19,5 % | 62,5 % | 5,85 | 90,7 |
| | 2 | 18,0 % | 35,0 % | 70,5 % | 5,03 | 72,7 |
| | 3 | 27,0 % | 45,0 % | 77,0 % | 4,44 | 62,9 |
| | 4 | 17,0 % | 33,0 % | 75,5 % | 4,73 | 62,4 |

La graine 1 confirme : top-1 2,5–5 % à la position 1, 14–15 % à la position 2, 22–24,5 % à la position 3 et 16,5–18 % à la position 4. La position 4 de la pièce 11 s0 est plus basse que la position 3, ce qui montre que la progression n’est pas monotone.

**Le top-1 ne s’effondre pas au 2e jeton : il est déjà bas au 1er.** Le top-1 global de 25–29 %, mesuré ailleurs sur toute la validation, n’est pas comparable : il inclut les tokens faciles. Sur les positions de contenu mesurées ici, le premier token est à 2,5–5 %.

Le top-5 des positions 2, 3 et 4 vaut 27–45 %. Sa moyenne par checkpoint est 33,8–38,3 %. Il est très loin du seuil de 90 % qui indiquerait un problème de décodage.

## 3. Calibration et références

| référence | top-1 | top-5 | top-50 | entropie | rang moyen |
|---|---:|---:|---:|---:|---:|
| hasard, 1 024 tokens | 0,098 % | 0,49 % | 4,88 % | 10,00 | 512 |
| n-grammes d’ordre 1 | 0 % | 2,5–3,5 % | 31–47,5 % | 8,56 | 197–212 |
| n-grammes d’ordre 4 | 4,5–27,0 % | 16–45,5 % | 31,5–57 % | 8,41–8,76 | 249–441 |
| modèle, position 1 | 2,5–5,0 % | 14–19,5 % | 59–63,5 % | 5,8–6,1 | 89–100 |
| modèle, position 4 | 10–18 % | 27–33 % | 67,5–75,5 % | 4,7–5,2 | 62–88 |

Le modèle est beaucoup plus net que le hasard : entropie 4,4–6,1 bits contre 10, rang moyen 62–100 contre 512. Il est aussi plus net que les 4-grammes, et son top-50 est meilleur (59–77,5 % contre 31,5–57 %). Mais **son top-1 n’est pas meilleur que celui des 4-grammes** : il est au mieux égal, souvent inférieur. À la position 1, le 4-gramme fait 4,5 %, le modèle 2,5–5 % ; à la position 3, le 4-gramme fait 27 %, le modèle 22–27 % ; à la position 4, le 4-gramme fait 25 %, le modèle 10–18 %. La connaissance locale du corpus est donc au moins aussi utile que le modèle sur ces positions.

## 4. Teacher forcing contre génération libre

Sur 200 segments :

| run | 4 jetons exacts, teacher forcing | 4 jetons exacts, libre | libre sur les 30 premiers |
|---|---:|---:|---:|
| pièce 11 s0 | 0/200 | 0/200 | 0/30 |
| pièce 12 s0 | 0/200 | 0/200 | 0/30 |
| pièce 11 s1 | 0/200 | 0/200 | 0/30 |
| pièce 12 s1 | 0/200 | 0/200 | 0/30 |

Le teacher forcing ne sauve pas la suite. Si le décodage était seul en cause, donner les vrais tokens précédents ferait apparaître des suites exactes. Ce n’est pas le cas.

Probabilité attendue sous indépendance, à partir des top-1 par position, sur 30 segments : **0,0767** (pièce 11 s0), **0,1143** (pièce 11 s1), **0,2974** (pièce 12 s0), **0,2977** (pièce 12 s1). Les corrélations entre positions sont faibles : phi entre −0,092 et +0,145. Un 0/30 est donc attendu.

L’intervalle bootstrap des segments entiers est **[0,0]**, parce qu’aucun des 200 segments n’est exact : il dégénère à zéro. Pour éviter cet artefact, la borne supérieure exacte de Wilson à 95 % pour 0/200 est **0,0188**, soit **0,565 succès attendu sur 30**. L’intervalle [0; 0,565] contient bien **0,1 succès attendu**. Avec cette borne exacte, **0/30 est normal**. Le critère bootstrap écrit avant le run, lui, ne contient pas 0,1 : c’est une limite de la méthode bootstrap quand l’événement est absent, pas une preuve de décodage.

## 5. Application des critères

1. **Top-5 positions 2–4 > 90 % ?** Non : 27–45 %, moyenne 33,8–38,3 %. **Décodage/recherche écarté.**
2. **Top-1 position 2 < 10 % avec position 1 vers 25 % ?** Non : la position 2 est à 14–18 %, et la position 1 à 2,5–5 %, pas 25 %. Le motif exact n’est pas rempli. La précision est basse **dès la position 1**, ce qui pointe vers **capacité ou données**, sans séparer les deux.
3. **0/30 normal si l’intervalle à 95 % contient 0,1 succès attendu ?** Oui avec la borne exacte : [0; 0,565]. Non avec le bootstrap littéral [0; 0]. La conclusion est **normale**, avec la réserve de méthode ci-dessus.

**Verdict : partiel.** Les mesures écartent clairement le décodage (critère 1 non rempli, teacher forcing 0/200) et montrent que 0/30 est normal pour ces précisions (critère 3 avec borne exacte). Mais le critère 2, écrit pour un effondrement au 2e jeton, n’est pas rempli : la faiblesse commence au 1er token. Capacité et données ne sont pas séparées.

## 6. Ce que ça change

Le top-1 global de 25–29 % est une moyenne sur des tokens faciles. Sur des positions de contenu après un préfixe court, le modèle est à 2,5–18 % aux positions 1 et 4, et les 4-grammes du corpus font aussi bien ou mieux. Le problème n’est pas la recherche des 4 tokens : c’est la distribution du prochain token de contenu, et probablement la quantité ou la qualité des données de contexte. Un décodage plus fort ne peut pas corriger une distribution dont le vrai token est déjà absent du top-5 plus de la moitié du temps.

## 7. Non mesuré

- Aucune séparation contrôlée capacité contre données : il faudrait un modèle plus gros sur les mêmes données, ou les mêmes paramètres sur un corpus long.
- Aucun corpus long de phrases entières.
- Aucun B manuel dans cette pièce ; les mesures sont top-k, entropie, rang et suites exactes.
- Les 200 segments viennent de la validation ; le filtre de prose réduit le bruit mais privilégie les phrases avec virgule et verbe, souvent du théâtre. Les intervalles restent larges.
- Le teacher forcing porte sur 4 tokens après 4 mots, pas sur des phrases entières.

## 8. Prochaine pièce proposée

**Entraîner le même d48 sur un corpus long de phrases entières, au même budget, et refaire cette autopsie par position.** Si la précision au premier token de contenu monte, la donnée est le levier ; sinon, c’est la capacité.

## 9. Fichiers

- `experiments/e19_autopsy.py` : mesure par position, filtre de prose, n-grammes, teacher forcing, génération libre, Wilson.
- `results/e19_protocol.txt` : critères écrits avant l’évaluation, avec l’amendement de filtre et de borne exacte.
- `results/e19_positions.csv` : 16 lignes, 4 checkpoints x 4 positions.
- `results/e19_joint.csv` : suites exactes, produit indépendant, bootstrap, Wilson, corrélations, décision.
- `results/e19_ngram.csv` : ordres 1 à 4, 4 positions.
- `results/e19_references.csv` : hasard et n-grammes 1/4.
- `results/e19/` : sorties de l’autopsie.
