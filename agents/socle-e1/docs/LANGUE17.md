# LANGUE17 — objectif multi-token et frontière de phrase

La pièce 16 a montré que le socle d48 mémorise 20 phrases (20/20 suites de 4 après amorce, 876/880 prédictions), mais ne transfère pas : 0/200 en teacher exact sur les segments tenus à l’écart. Cette pièce teste une seule idée : **prédire les 4 prochains tokens d’un même état**, avec une **frontière de phrase apprise**, sans nouvelle couche récurrente.

## 1. Protocole

- Corpus E10, BPE 1024, d48, batch 8, seq 128, AdamW 3e-3, clip 4,0, une graine, 2 800 pas, plafond 20 min.
- Trois graines multi-token : 0, 1 et 2.
- Un **témoin apparié** : même modèle, mêmes 240 paramètres ajoutés, même frontière, mais seule la première sortie reçoit une perte.
- Aucun module récurrent ajouté. Le tronc PULSE reste celui de la pièce 16.

### Paramètres exacts

| élément | paramètres |
|---|---:|
| socle d48 | 605 538 |
| quatre offsets de sortie (4 × 48) | **+192** |
| vecteur de frontière (48) | **+48** |
| **total** | **605 778** |

Le total ajoute **240 paramètres**. Le témoin a exactement 605 778 paramètres, mais seule la tête d’offset 0 est entraînée par la perte ; les offsets 1 à 3 ne reçoivent pas de gradient.

### Frontière de phrase

La frontière est un **signal appris de 48 valeurs**, ajouté à l’embedding du premier token d’une phrase. Elle n’ajoute pas de token au vocabulaire. Les frontières sont déduites du texte E10 par ponctuation finale et retour à la ligne : **136 272 frontières sur 4 603 786 tokens d’entraînement**, **16 457 sur 527 089 tokens de validation**.

Toute cible qui traverse une frontière est **masquée** : le modèle ne reçoit aucune perte pour prédire le premier token d’une phrase depuis la phrase précédente. Pour l’horizon k, la cible est valide seulement si aucune frontière ne se trouve dans les k positions qui suivent l’état. La perte ne punit donc pas la frontière.

## 2. Mesures

Mêmes 200 segments filtrés que les pièces 13 à 16. Le teacher exact est le nombre de segments dont les 4 tokens sont tous top-1. Le top-1 par position utilise le prefix vrai. Le « 4 d’un coup » lit les quatre sorties d’une seule passe et les compare aux quatre tokens cibles ; il est comparé au 4-gramme du corpus et à une copie naïve (les quatre derniers tokens de l’amorce).

| run | params | s/pas | secondes | RSS | bpc val (frontière masquée, signal inclus) | bpc test | top-1 p1 | teacher 4/4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| multi s0 | 605 778 | 0,2686 | 752,0 | 867,9 Mo | 2,061850 | 2,280815 | 3,00 % | 0/200 |
| multi s1 | 605 778 | 0,2913 | 815,5 | 865,5 Mo | 2,031390 | 2,294082 | 1,50 % | 0/200 |
| multi s2 | 605 778 | 0,3262 | 913,3 | 832,6 Mo | 2,025675 | 2,245577 | 2,50 % | 0/200 |
| témoin next s0 | 605 778 | 0,2903 | 812,9 | 855,1 Mo | 1,953261 | 2,168103 | 4,00 % | 0/200 |

Les trois graines multi ont une bpc test moyenne de **2,273491**, une bpc validation moyenne de **2,039638** et un top-1 p1 moyen de **2,333 %**. Le témoin apparié fait mieux : validation **1,953261**, test **2,168103**, top-1 p1 **4,00 %**. Pour mémoire, le contrôle p16 A graine 0 fait validation **1,972247**, test **2,193953** et top-1 p1 **2,5 %** ; le meilleur p1 p16 est **6,0 %**.

### Top-1 par position

| run | p1 | p2 | p3 | p4 |
|---|---:|---:|---:|---:|
| multi s0 | 3,00 % | 14,00 % | 21,50 % | 13,50 % |
| multi s1 | 1,50 % | 13,50 % | 20,00 % | 13,50 % |
| multi s2 | 2,50 % | 14,50 % | 20,00 % | 12,00 % |
| témoin next | 4,00 % | 13,50 % | 21,00 % | 13,50 % |
| 4-gramme | 4,50 % | 17,00 % | 27,00 % | 25,00 % |

### Les 4 tokens prédits d’un coup

| run | top-1 p1 | p2 | p3 | p4 | 4/4 exacts |
|---|---:|---:|---:|---:|---:|
| multi s0 | 3,00 % | 0,00 % | 1,00 % | 0,00 % | 0/200 |
| multi s1 | 1,50 % | 0,00 % | 1,00 % | 0,00 % | 0/200 |
| multi s2 | 2,50 % | 0,00 % | 1,00 % | 0,00 % | 0/200 |
| 4-gramme | 4,50 % | 17,00 % | 27,00 % | 25,00 % | 0/200 |
| copie naïve | 0,00 % | 0,50 % | 0,50 % | 1,50 % | 0/200 |

La copie naïve prédit les quatre derniers tokens de l’amorce. Les 4 sorties d’une seule passe sont **nettes : 0/200 suites exactes**, et le top-1 par position est sous le 4-gramme aux quatre positions. **Teacher exact : 0/200 pour les trois graines et pour le témoin.**

### Les 20 phrases de la pièce 16

| run | prédictions exactes | exactitude | suites 4 après amorce | libre 4/4 |
|---|---:|---:|---:|---:|
| multi s0 | 185/880 | 21,02 % | 0/20 | 0/20 |
| multi s1 | 178/880 | 20,23 % | 0/20 | 0/20 |
| multi s2 | 183/880 | 20,80 % | 0/20 | 0/20 |
| témoin next | 208/880 | 23,64 % | 0/20 | 0/20 |
| p16 A s0 | 207/880 | 23,52 % | 0/20 | 0/20 |

Le multi-token **ne conserve pas** la mémorisation du p16 : **20,2 à 21,0 %** de précision par jeton contre **23,5 %** pour p16 A s0 et **23,6 %** pour le témoin, soit une perte de **2,5 à 3,3 points**. Cette mesure est faite sur les modèles généraux, pas sur le checkpoint surappris de la pièce 16. Aucun de ces modèles généraux ne produit une suite de 4 après amorce.

## 3. Critère écrit d’avance

L’objectif est **retenu** si, sur au moins une des trois graines :

1. le teacher exact est **≥ 1/200** (un seul segment suffit), ou
2. le top-1 p1 gagne **au moins 3 points** sur le meilleur top-1 p1 de la pièce 16, qui est **6,0 %**, et ce gain apparaît sur **au moins 2 graines sur 3**.

Sinon il est **rejeté**. Si le teacher exact reste à 0/200, la conclusion écrite est : le verrou est l’**architecture de contexte** ou le **décodage**, et la voie « apprendre à parler par le socle » s’arrête.

## 4. Résultats et verdict

Le critère échoue sur les deux branches :

- teacher exact : **0/200** sur les trois graines, donc aucun segment sur 200 ;
- top-1 p1 : 3,0 %, 1,5 %, 2,5 % ; le meilleur p16 est 6,0 %. Le gain est **−3,0**, **−4,5** et **−3,5 points**. Aucune graine n’atteint +3.

**L’objectif multi-token est REJETÉ.** Le témoin apparié fait mieux en test et en p1 ; le multi-token ajoute du calcul et des paramètres sans transfert. Les 4 sorties d’un coup sont à **0/200** en suites exactes, comme le 4-gramme et la copie naïve.

**Conclusion écrite : le verrou est l’ARCHITECTURE DE CONTEXTE ou le DÉCODAGE.** Ce n’est ni la capacité de mémoire (20/20 en suites après amorce), ni l’objectif multi-token, ni la frontière de phrase. La voie « apprendre à parler par le socle » s’arrête ici.

## 5. Ce que je n’ai pas mesuré

- Une seule graine pour le témoin apparié.
- Aucune variante sans masque de frontière, ni avec un vrai token de frontière dans le vocabulaire.
- Aucun réglage du poids des quatre horizons : la perte est la somme simple des quatre entropies.
- Aucun décodage par faisceau ni reranking : le 4 d’un coup est un argmax indépendant par horizon.
- Aucun test avec une clé de phrase unique.
- Aucun d96, aucun contexte plus long, aucun corpus supplémentaire.

## 6. Fiche « ce qu’on retient pour l’architecture finale »

**Ce qui est établi :**

- Le socle d48 de **605 538 paramètres** mémorise 20 phrases (20/20 suites de 4 après amorce, 876/880 prédictions) mais ne transfère pas : 0/200 teacher exact sur les 200 segments tenus à l’écart.
- Ajouter quatre sorties multi-token et une frontière apprise coûte **+240 paramètres** (605 778 au total), **0,269 à 0,326 s/pas**, **752 à 913 s** par run, **833 à 868 Mo** de RSS. Le témoin apparié coûte 0,290 s/pas et 855 Mo.
- Ce prix n’achète aucun transfert : 0/200 teacher exact, top-1 p1 **1,5 à 3,0 %**, sous le meilleur p16 (6,0 %) et sous le 4-gramme (4,5 % en p1, 17 à 27 % en p2–p4).
- Les 4 tokens prédits d’un coup font **0/200 suites exactes** et **0 à 1 %** de top-1 en p2–p4. Le 4-gramme fait 0/200 mais 17 à 27 % par position.
- Le témoin next-token, mêmes 240 paramètres et même frontière, est **meilleur** : test 2,168103 contre 2,245577–2,294082, p1 4,0 % contre 1,5–3,0 %.

**Décision d’architecture :** ne pas ajouter de couche, ne pas garder l’objectif multi-token, ne pas garder la frontière telle quelle. Le facteur limitant est le **contexte** (ce que le modèle peut voir et maintenir) ou le **décodage** (comment une suite est produite), pas la capacité du socle. La prochaine architecture finale doit traiter l’un de ces deux points ; elle ne doit pas empiler un module de plus sur le d48.

**Prix total de la pièce :** quatre runs d’entraînement, **3 293,7 s** de calcul enregistré (54,9 min) : 752,0 + 815,5 + 913,3 + 812,9 s, plus l’évaluation non chronométrée. C’est sous le plafond de 75 minutes pour les runs ; l’évaluation et l’audit s’ajoutent.
