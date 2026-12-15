# Pièce 10 — données ou capacité

Question : à bpc égal, la donnée courte aide-t-elle, et la capacité 24 → 48 → 64 aide-t-elle ? Réponse : **la donnée non ; la capacité un peu, pour le top-1 seulement, pas pour les phrases.**

## 1. Données : trois protocoles, un seul valide

Protocole A écrit avant le premier essai ; B et C ont été consignés avant leur propre lancement, C après l'échec de A et B (`results/e16_protocol_c.txt`). Reprise de E13 `current_120`, sous-corpus de 9 402 phrases courtes, SGD, schedule cosinus 900 s, arrêt si le bpc de validation sort de **[2,12 ; 2,22]**.

| protocole | lr max | graine | pas | bpc final | dans la bande ? |
|---|---:|---:|---:|---:|---|
| A | 0,003 | 0 | 600 | 2,220200 | **non, +0,0002** |
| A | 0,003 | 1 | 600 | 2,220313 | **non, +0,0003** |
| B | 0,0015 | 0 | 1 600 | 2,220518 | **non, +0,0005** |
| C | 0,0005 | 0 | 2 931 | **2,197889** | **oui** |
| C | 0,0005 | 1 | 3 465 | **2,204303** | **oui** |

A et B sont des résultats négatifs : le sous-corpus fait monter le bpc plus vite que prévu. C est le seul point comparable ; il est dans la bande des deux côtés.

| run | bpc validation | top-1 | top-5 | 4 jetons exacts | B |
|---|---:|---:|---:|---:|---:|
| E13 départ | 2,170150 | 19,96 % | 39,46 % | 0/30 | 0/30 |
| données C, graine 0 | 2,197889 | **17,23 %** | 38,72 % | 0/30 | 0/30 |
| données C, graine 1 | 2,204303 | **17,26 %** | 38,61 % | 0/30 | 0/30 |

Le bpc est dans la bande mais **un peu plus mauvais** que E13 (+0,028 et +0,034) : la comparaison n’isole pas parfaitement l’effet données de l’effet bpc. Le top-1 **baisse tout de même de 2,7 points**. La donnée courte et simple n’est pas un levier ; elle déplace le modèle vers un français plus pauvre sans améliorer la prédiction du jeton suivant.

## 2. Capacité : 16 → 24 → 48 → 64

Même tokenizer BPE 4 000, même AdamW, 15 minutes, une graine, un run à la fois. Les modèles plus gros font moins de pas et voient moins de caractères.

| taille | paramètres | pas | caractères vus | s/pas | bpc validation | top-1 | top-5 | 4 jetons exacts | B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 198 082 | 6 205 | 22 644 843 | 0,145 | 2,022047 | 17,50 % | 34,93 % | 0/30 | 1/30 |
| 24 | 297 066 | 7 347 | 26 808 048 | 0,122 | 1,949530 | 19,41 % | 38,18 % | 0/30 | 1/30 |
| 48 | 605 538 | 5 309 | 19 374 437 | 0,170 | **1,879502** | **21,60 %** | **41,32 %** | 0/30 | 2/30 |
| 64 | 820 786 | 4 471 | 16 317 126 | 0,201 | **1,857339** | **22,03 %** | **42,01 %** | 0/30 | 0/30 |

La pente **16 → 24** vaut **+1,91 point** pour **-0,0725 bit** (2,64 points par 0,1 bit) ; la pente **24 → 48** vaut **+2,18 points** pour **-0,0700 bit** (3,12 points par 0,1 bit). La capacité agit donc **déjà avant 24**, un peu plus après : il n’y a pas de seuil net, et le saut 24 → 48 ne confirme pas la prémisse « la pente doit apparaître seulement entre 24 et 48 ». Le saut 48 → 64 vaut **+0,43 point** pour **+0,0222 bit**, avec **16 % de pas en moins**. La capacité aide progressivement, mais de moins en moins ; le prix en temps augmente.

**4 jetons exacts : 0/30 partout.** B reste à 0–2/30. Une meilleure prédiction du jeton suivant ne produit pas encore une suite de quatre jetons exacts.

## 3. Données ou capacité ?

**Ni l’une ni l’autre ne suffit seule.**

- La donnée courte **n’aide pas** : dans la bande, top-1 17,2 % contre 19,96 %, avec un bpc légèrement plus mauvais.
- La capacité **aide faiblement** : +2,18 points de top-1 de 24 à 48, +0,43 de 48 à 64 ; B ne décolle pas.
- Le blocage est le **budget de calcul et l’objectif** : un modèle de 605k paramètres fait 5 309 pas en 15 minutes, un modèle de 821k en fait 4 471. Le top-1 monte de 19,4 à 22,0 % quand les paramètres triplent, mais les 4 jetons exacts restent à zéro.

**Prix mesuré du prochain palier :** passer de 24 à 48 coûte **+308k paramètres**, **-2 038 pas**, **-7,4M caractères vus**, et donne **+2,18 points de top-1** ; passer à 64 coûte encore **+215k paramètres** et ne donne que **+0,43 point**. Il n’y a pas d’extrapolation honnête vers 35 % de top-1 : aucun run mesuré ne l’approche.

### Deux voies explicites

1. **Modèle plus gros et plus lent** : d48 pendant 60 minutes (environ 21 000 pas et 77M caractères, 4 fois le budget), ou d64 avec le même temps. Le top-1 et B de ces runs **ne sont pas mesurés** ; le prix est de 4× 900 s CPU par run. À 15 minutes, d64 ne gagne que 0,43 point sur d48.
2. **Objectif plus simple que la phrase complète** : entraîner le d48 à prédire un **mot ou un segment court** (4 jetons) plutôt qu’une phrase entière, avec le même budget de 900 s. Le prix est le même que d48 ; la cible change. Aucun résultat de cette voie n’est mesuré dans cette pièce.

## 4. Ce que ça change

La grille B 20/30 reste inutilisable à ce niveau : 0 à 2/30, avec 0/30 de suites exactes. Les scores continus sont la bonne mesure. La donnée n’est pas le levier ; la capacité est un levier lent et coûteux ; l’objectif d’entraînement reste le suspect principal.

## 5. Limites

- d48 et d64 n’ont **qu’une graine** chacun.
- Le protocole C a été écrit après l’échec de A et B ; il est valide, mais il n’était pas le protocole initial.
- Les comptes B sont une lecture humaine de 30 échantillons par run, avec ce critère écrit : **un segment d’au moins 4 mots consécutifs, syntaxiquement complet, sans mot malformé ni fragment de nom propre ; B=1 si au moins un segment passe**. Les références de lignes sont dans `results/e16_b_scores.csv` ; ce n’est pas un compteur automatique.
- 15 minutes par run : les gros modèles voient moins de texte, ce qui fait partie du résultat.
- Aucun run 60 minutes n’a été fait.

## 6. Verdict

**Partiel.**

Les trois mesures demandées sont faites : données à bpc dans la bande, capacité 48 et 64, décision avec prix. Mais la capacité n’a qu’une graine, les données ont demandé trois protocoles, et aucun modèle ne dépasse 2/30 en B.

## 7. Recommandation

**Commencer par l’objectif plus simple** (mot ou segment court) sur le modèle 48, même budget de 900 s, parce qu’il est moins cher que 4× plus de temps ; si le budget quadruple, prendre la voie modèle plus gros et plus lent. La capacité seule ne paie plus assez vite.

## 8. Fichiers

- `experiments/e16_data.py` : reprise lr faible, bande et arrêt.
- `experiments/e16_measure.py` : top-1/top-5, 4 jetons exacts, et 30 échantillons pour B avec invite corrigée.
- `results/e16_protocol.txt` : protocole écrit avant les runs.
- `results/e16_continuous.csv` : les cinq checkpoints mesurés.
- `results/e16_b_scores.csv` : comptes B.
- `results/e16_samples/` : 30 échantillons par checkpoint.
- `results/e16_runs/` : graines de données.
- `results/e11_runs/e16_arch_d48_s0/`, `e16_arch_d64_s0/` : runs de capacité.
