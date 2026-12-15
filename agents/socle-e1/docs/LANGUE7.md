# Pièce 7 — le run long et le plateau

Question : **le modèle plafonne-t-il après 60 minutes, et sinon jusqu'où le score B monte-t-il ?**

Réponse courte : **les poids courants ne plafonnent pas à 60 minutes ; ils baissent encore jusqu'à 120 minutes.** Le score B, lui, **ne monte pas** : 0/30 à tous les jalons. La baisse de bpc ne se transforme pas en phrases correctes.

Cette pièce a été mesurée sur **un seul run à la fois**. Le run long est E10 (BPE 1 024 + SGD, graine 0, 120 minutes). Les poids courants et EMA ont été sauvegardés séparément aux jalons 15, 30, 60 et 120 minutes, puis chaque sauvegarde a été réévaluée.

## 1. Protocole du run long

- Modèle : E10, BPE 1 024, SGD, `d_model=16`, graine 0.
- Durée : **7 200 s** (120 min), un seul processus, 2 threads.
- 78 299 pas ; 80 178 176 tokens vus ; 230 747 998 caractères vus.
- Sauvegardes séparées : `current_{15,30,60,120}.pt` et `ema_{15,30,60,120}.pt`.
- À chaque jalon : validation complète (522 880 tokens, 1 462 816 caractères), test gelé de 40 phrases, et **30 échantillons B**.
- Grille B : 30 invites `il `, température 0,7, 120 caractères, **graine d'échantillonnage 100** pour tous les jalons et les deux jeux de poids.
- Règle B écrite avant lecture : un point si un segment de **4 mots français ou plus** est grammaticalement correct, complet, sans mot inventé ni répétition immédiate. Les fragments, les mots collés et les tags de citation fautifs ne comptent pas.
- Seuil B : 20/30.
- SHA du test gelé : `1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30`.

## 2. Résultats des deux jeux de poids

| minutes | poids | pas | bpc validation | bpc test | B |
|---:|---|---:|---:|---:|---:|
| 15 | courants | 10 852 | **2,320988** | 2,496054 | **0/30** |
| 30 | courants | 19 017 | **2,292614** | 2,476977 | **0/30** |
| 60 | courants | 38 106 | **2,251324** | 2,447152 | **0/30** |
| 120 | courants | 78 299 | **2,170150** | 2,394883 | **0/30** |
| 15 | EMA | 10 852 | 3,620658 | 3,462429 | 0/30 |
| 30 | EMA | 19 017 | 3,618233 | 3,457106 | 0/30 |
| 60 | EMA | 38 106 | 3,619453 | 3,456129 | 0/30 |
| 120 | EMA | 78 299 | 3,647082 | 3,479554 | 0/30 |

### Plateau des poids courants

Non. Le bpc validation baisse à chaque intervalle :

- 15 → 30 min : **-0,028374** bit ;
- 30 → 60 min : **-0,041290** bit ;
- 60 → 120 min : **-0,081174** bit.

La baisse **accélère** entre 60 et 120 min ; elle ne plafonne pas. Le test suit : 2,4961 → 2,3949, soit **-0,1012** bit entre 15 et 120 min. La moyenne des deux poids EMA reste plate autour de 3,62, puis remonte à 3,6471 à 120 min : l'EMA ne suit pas la baisse des poids courants.

Le run reproduit bien E10 : 2,1702 à 120 min contre 2,1668 dans la pièce 4 (écart 0,0034 bit), et l'EMA 3,6471 contre 3,6480 (écart 0,0009). Les jalons 15/30/60 sont nouveaux.

## 3. Score B

**0/30 partout.** Les poids courants restent des fragments : « il incere auparoiement en a sa rendre », « il orte, encore, que je m'attreos ». Les poids EMA restent des suites de mots collés : « il elles souv son toi arrirame dem habauandse ». Aucun échantillon ne contient un segment complet de quatre mots sans faute.

Le score B ne monte donc **pas** avec le temps, malgré **0,1508 bit** gagné entre 15 et 120 minutes. Le gain de bpc ne suffit pas à produire une phrase correcte.

## 4. Capacité : `d_model=24` sur deux graines

Protocole : BPE 4 000 + AdamW, 15 min, poids courants, un run à la fois, `adapter-hidden=1866`.

| graine | paramètres | pas | bpc validation | bpc test | B |
|---:|---:|---:|---:|---:|---:|
| 0 | 297 066 | 7 347 | **1,949530** | 2,160200 | **1/30** |
| 1 | 297 066 | 6 826 | **1,955379** | 2,176492 | **0/30** |

Moyenne des deux graines 24 : **1,952455** en validation, **2,168346** en test, **0,5/30** en B (1/30 et 0/30).

Le point 16 (pièce 5) vaut 2,027532, avec B = 2/30 et 0/30. Il vient d'un run **parallèle** ; les deux points 24 viennent de runs **solo**. Le défaut de protocole entre 16 et 24 n'est donc **pas entièrement supprimé** : le point 16 n'a pas été rejoué dans cette pièce. Le point 24 est maintenant répliqué sur deux graines ; la graine 0 compte **1/30** (échantillon 04 : « c'est bien a ma tante ») et la graine 1 reste à **0/30**.

## 5. Le chiffre clé : points de B par 0,1 bit

**0,0 point de B par 0,1 bit dans le run long ; la capacité ne donne pas de pente positive.**

Dans le run long, 0,1508 bit gagné entre 15 et 120 minutes, et B reste à 0/30 : c'est une pente nulle, avec la même grille et la même règle.

La capacité est plus bruitée : 2/30 pour la taille 16 à 2,027532, 1/30 pour la graine 0 de la taille 24 à 1,949530, 0/30 pour la graine 1 à 1,955379. La moyenne 24 est 0,5/30. Entre 16 et 24, la pente observée est donc **négative** (environ -0,7 point par 0,1 bit), mais le point 16 vient d'un run parallèle et le point 24 de runs solo. Ce n'est pas une pente propre.

Ce qui est solide : **le bpc baisse, B ne monte pas.** Le chiffre principal est **0,0 point de B par 0,1 bit dans le run long** ; la capacité donne une pente négative ou nulle, jamais positive. Le 2/30 de la taille 16 est une observation isolée, pas une tendance. On ne peut pas dire que B ne dépend jamais du bpc, mais **B ne dépend pas positivement du bpc dans cette plage**.

## 6. Limites

- Le run long n'a **qu'une graine** ; c'est le prix des 120 minutes.
- Le point 16 n'a pas été rejoué en solo : la comparaison 16/24 garde un défaut de protocole.
- Le run 60 min sur la meilleure taille n'a **pas** été fait : le budget de 165 minutes ne le permettait pas après le run long et les deux graines 24.
- Le score B est une lecture humaine ; la règle est écrite, mais un deuxième lecteur n'a pas relu les 240 échantillons E13 ni les 60 échantillons 24. La graine 0 de 24 a été corrigée de 0/30 à 1/30 après relecture de l'échantillon 04.
- Le run long utilise 2 threads ; E10 utilisait 1 thread. Le pas et le temps mural diffèrent, pas la fonction de perte.
- La graine 0 de la taille 24 vient de la pièce 6 ; elle est solo comme la graine 1, mais elle a tourné avec 4 threads et 7 347 pas, contre 6 826 pour la graine 1. Le protocole est le même, le pas ne l'est pas.

## 7. Verdict

**Partiel.**

Le cœur de la pièce est **réussi** : les trous 30 et 60 minutes sont remplis, les deux jeux de poids sont séparés, et la réponse est nette — **pas de plateau à 60 minutes, baisse jusqu'à 120**. Le score B ne monte pas.

La capacité est **partielle** : deux graines 24 sont mesurées, mais le point 16 n'a pas été rejoué avec le même protocole, et le run 60 minutes manque.

## 8. Recommandation

1. Rejouer `d_model=16` sur deux graines en **solo**, 15 min, pour comparer 16 et 24 à protocole identique.
2. Rejouer le meilleur point de capacité 60 min, une graine, pour voir si B décolle avec le temps.
3. Si B reste à 0, arrêter d'augmenter la capacité et travailler la **qualité locale** : un modèle qui baisse encore à 120 min mais ne produit aucun segment correct a un problème de décodage ou de données, pas seulement de taille.

## 9. Fichiers

- `experiments/e13_long.py` : run long, jalons, deux jeux de poids.
- `results/e13_milestones.csv` : les huit évaluations.
- `results/e13_capacity.csv` : les quatre runs de capacité, dont les deux graines 24.
- `results/e13_b_scores.csv` : lecture B du run long.
- `results/e13_runs/s0/{current,ema}_{15,30,60,120}.pt` : sauvegardes séparées.
- `results/e13_samples/` : 8 × 30 échantillons et la règle écrite.
- `results/e13_test_s0_*.csv` : détail des 40 phrases de test.
