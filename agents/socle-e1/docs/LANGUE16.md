# LANGUE16 — le socle peut-il mémoriser 20 phrases, et C tient-il sur les graines ?

La pièce 15 a rejeté B, C et D. Avant de conclure que la voie « couches » est morte, cette pièce teste la capacité brute du socle d48, puis confirme C sur plusieurs graines. Le budget total est de 100 minutes. Les runs d’entraînement de cette pièce totalisent **64,0 minutes** (somme des `elapsed_s` : 686,0 + 82,2 + 294,0 + 337,3 + 739,2 + 758,5 + 403,5 + 542,0 s) ; les évaluations et scripts ne sont pas chronométrés séparément. Aucun chiffre de ce document n’est estimé : chaque ligne vient d’un run ou d’un script exécuté.

## 1. Test de surapprentissage : 20 phrases

### Les phrases et la graine

Les 20 phrases sont tirées de `data/corpus2/e20_long_train.txt` avec **`random.Random(16)`**, une seule fois. Le filtre, appliqué avant le tirage, garde les lignes de **10 à 60 mots** et de **20 à 100 tokens BPE**, et seulement celles dont les quatre premiers mots forment un préfixe de tokens exact. Le tirage est sans remise. La liste complète, avec l’amorce et la suite cible, est dans [`results/e22_memo/phrases.csv`](../results/e22_memo/phrases.csv). Le jeu fait **900 tokens BPE** et 20 phrases. Le teacher forcing fait **880 prédictions** : les 20 premiers tokens sont donnés comme contexte, pas prédits.

Exemples tirés par la graine : « son eminence est le plus illustre politique… », « il annoncait celui qui allait le suivre… », « a la grande surprise de mme verdurin… ».

### Entraînement

Le socle est le PULSE d48 de la pièce 15, **605 538 paramètres**, sans self-refinement et sans LSTM. Il est entraîné **uniquement sur ces 20 phrases**, en plein batch (les 20 phrases à chaque pas), AdamW 3e-3, clip 1,0, une graine. Arrêt à **100 % des prédictions exactes** ou à **3 000 pas**. Il n’y a ni validation ni test : c’est un test de capacité, pas de généralisation.

Le run atteint **3 000 pas en 686,0 s**, avec **752,4 Mo** de RSS maximal. Il ne converge pas à 100 % : l’exactitude des prédictions plafonne à **99,5455 %**.

### Résultat exact

| mesure | résultat |
|---|---:|
| prédictions correctes | **876 / 880** |
| exactitude des prédictions | **99,5455 %** |
| exactitude de toutes les 900 positions, débuts donnés inclus | **876 / 900 = 97,3333 %** |
| exactitude à partir du troisième token | **860 / 860 = 100 %** |
| suites de 4 exactes sur les 20 amorces, teacher forcing | **20 / 20** |
| suites de 4 exactes en génération libre | **20 / 20** |
| fenêtres glissantes de 4 jetons exactes | **816 / 820** |
| erreurs sur la deuxième prédiction | **4 / 4** |

Les quatre erreurs sont toutes sur la **deuxième prédiction** (le deuxième token de la phrase), après un contexte d’un seul token. Trois premiers tokens sont partagés par plusieurs phrases, avec des deuxièmes tokens différents :

- token **57** : phrases 2 et 17 ;
- token **3** : phrases 7 et 11 ;
- token **478** : phrases 8, 9 et 15.

Le même contexte (le premier token seul) ne peut pas produire deux deuxièmes tokens différents. Le plafond de 876/880 est donc **structurel**, pas un manque de capacité. Le détail est dans [`results/e22_memo/errors.csv`](../results/e22_memo/errors.csv) : les quatre erreurs sont sur la deuxième prédiction, et **les 860 prédictions à partir du troisième token sont exactes**.

### Deuxième contrôle : un token de début unique

J’ai testé une variante avec un token de début (id 1023) devant chaque phrase. Elle est **pire** : à 400 pas, **97,67 %**. L’explication la plus simple est que les 20 phrases ont alors le **même** contexte initial, donc le modèle ne peut pas savoir laquelle commence. Le test a été arrêté à 400 pas et n’a pas de résumé final. Un token de début unique ne suffit pas ; il faudrait une clé de phrase, ce qui n’est plus le socle non conditionné.

### Réponse explicite

**Le socle peut mémoriser les 20 phrases : oui, 20/20 en suites de 4 après amorce, 20/20 en génération libre, 816/820 fenêtres glissantes, 876/880 prédictions (99,5455 %), et 100 % des 860 prédictions à partir du troisième token.** **Non, il ne peut pas atteindre 100 % des prédictions** avec l’entrée actuelle : 876/880, parce que quatre deuxièmes tokens sont ambigus après un premier token partagé. Ce n’est pas un verrou de capacité du socle ; c’est l’absence de frontière de phrase. Les couches ajoutées ne peuvent pas lever cette ambiguïté.

## 2. Confirmation de C sur les graines

C est le LSTM partagé à deux cellules, **617 153 paramètres**. A est le contrôle d48 de la pièce 13, **605 538 paramètres**. A avait déjà les graines 0 et 1 ; les graines 2 et 3 ont été ajoutées, soit deux graines nouvelles. C avait la graine 0 ; les graines 1 et 2 ont été ajoutées, soit deux graines nouvelles. Tous les runs font 2 800 pas.

| run | graine | bpc validation | bpc test |
|---|---:|---:|---:|
| A contrôle | 0 | 1,972247 | 2,193953 |
| A contrôle | 1 | 1,973550 | 2,172328 |
| A contrôle | 2 | 1,965475 | 2,189754 |
| A contrôle | 3 | 1,974740 | 2,181486 |
| C LSTM partagé | 0 | 1,932749 | 2,139791 |
| C LSTM partagé | 1 | 1,933868 | 2,148826 |
| C LSTM partagé | 2 | 1,934258 | 2,177936 |
| **moyenne A** | 4 graines | **1,971503** | **2,184380** |
| **moyenne C** | 3 graines | **1,933625** | **2,155518** |

### Règle d’acceptation, écrite avant le verdict

C est **retenu** seulement si :

1. la bpc de **test** moyenne de C baisse d’au moins **0,05** par rapport à la moyenne de A ;
2. l’écart entre graines de C (maximum - minimum de la bpc test) est **plus petit** que ce gain.

Sinon C est **rejeté définitivement**. La validation est reportée, mais elle ne sert plus à sélectionner.

### Verdict

- bpc test moyenne A : **2,184380** ; bpc test moyenne C : **2,155518** ; gain : **0,028863**. C’est **moins que 0,05**.
- bpc test C : minimum **2,139791** (graine 0), maximum **2,177936** (graine 2) ; écart **0,038145**. C’est **plus grand que le gain**.
- bpc validation moyenne A : **1,971503** ; moyenne C : **1,933625** ; baisse **0,037878**, elle aussi sous 0,05. La validation ne sert plus à sélectionner, mais elle confirme le sens.
- top-1 p1 par graine : A **2,5 / 2,5 / 4,0 / 6,0 %** ; C **3,0 / 3,5 / 4,0 %**. Aucune graine C n’atteint +5 points, aucune n’a de suite exacte teacher (0/200 et 0/30 partout). A graine 3 fait même 6,0 % de top-1 p1, au-dessus de toutes les graines C.

**C est REJETÉ DÉFINITIVEMENT.** Les deux conditions de la règle échouent. Le gain de test de la graine 0 (`-0,0542` face à A graine 0) était un cas de graine, pas un effet du LSTM : les graines 1 et 2 donnent `-0,0451` et `-0,0160` face à A graine 0, et la moyenne de C sur trois graines face à A sur quatre tombe à `-0,028863`.

## 3. Ablation du cycle

Trois runs C, une graine chacun (graine 0), mêmes 2 800 pas. Les cellules partagées ont **exactement les mêmes paramètres** : 617 153. Seul le nombre de passages change.

| cellules | paramètres | temps | s/pas | bpc validation | bpc test | top-1 p1 | teacher 4/4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 617 153 | 403,5 s | 0,1441 | 1,936934 | **2,148425** | 3,00 % | 0/200 |
| 2 | 617 153 | 374,2 s | 0,1336 | 1,932749 | **2,139791** | 3,00 % | 0/200 |
| 3 | 617 153 | 542,0 s | 0,1936 | **1,930078** | 2,170355 | 2,50 % | 0/200 |

L’écart de bpc test entre 1 et 3 cellules est **0,030564**. L’écart entre graines de C à 2 cellules est **0,038145**, plus grand. L’écart de validation entre 1 et 3 cellules est **0,006856**. Le nombre de passages ne produit donc pas un effet plus grand que le bruit des graines. Deux cellules donnent la meilleure bpc test, trois cellules la meilleure validation ; ce n’est pas un signal stable, et il n’y a qu’une graine par profondeur. **Réponse : le nombre de passages n’explique rien de net ; c’est compatible avec du bruit.**

## 4. Ce que cette pièce ne mesure pas

- Une seule graine pour le test de mémorisation ; le tirage des 20 phrases est fixé, mais un autre tirage pourrait donner un autre nombre de débuts ambigus.
- Le test de mémorisation n’a pas de validation : il mesure la capacité, pas la généralisation.
- Le token de début a été testé seul, pas avec une clé de phrase unique.
- Les couches B et D ne sont pas réentraînées ; la pièce 15 reste la référence.
- Le test de mémorisation utilise un plein batch de 20 phrases, pas le batch 8 de l’entraînement normal.
- L’ablation du cycle n’a qu’une graine par profondeur ; l’effet profondeur ne peut pas être séparé de l’effet graine.
- A a quatre graines, C trois. L’écart entre graines est un maximum-minimum, pas un intervalle de confiance.
- Le run A graine 2 a pris 739,2 s, contre 431,5 à 497,5 s pour A graines 0 et 1. Ce n’est pas une comparaison de vitesse : les runs ne sont pas au même moment.

## 5. Prochaine pièce

**Le socle, pas une couche.** Le test 1 montre que le d48 peut stocker 20 phrases : 20/20 suites de 4 après amorce, 20/20 en libre, 816/820 fenêtres glissantes. Le verrou n’est donc pas la capacité de mémoire. Le verrou est le transfert : sur les 200 segments tenus à l’écart, teacher exact reste à 0 et top-1 p1 reste entre 2,5 et 4 %. C est rejeté définitivement, le cycle est du bruit.

La prochaine pièce doit tester le **socle** à budget égal, sans nouvelle couche : objectif multi-token (prédire les 4 prochains tokens au lieu du seul suivant), avec une frontière de phrase apprise, et la même autopsie sur les 200 segments. Si l’objectif multi-token ne lève pas le teacher exact, la voie n’est plus l’objectif mais l’architecture de contexte ou le décodage.
