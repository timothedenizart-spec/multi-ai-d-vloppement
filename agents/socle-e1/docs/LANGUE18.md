# LANGUE18 — quatre décodeurs sur le socle gelé

Le socle ne change pas : c’est le d48 **605 538 paramètres** de la pièce 16, graine A s2. Cette graine est choisie parce que son top-1 p1 est **4,0 %**, le témoin annoncé. A s0 donne 2,5 % ; les deux sont dans la note 16.

Cette pièce ne réentraîne rien. Elle change uniquement le décodage : glouton, faisceau 4, faisceau 8, reranking de 8 candidats à T=0,8 et T=1,0, et score de fin de suite.

## 1. Ce qui est mesuré

La validation est celle des **200 mêmes segments** filtrés des pièces 13 à 17. Le test est le jeu gelé `e10_test_phrases.csv` ; 40 phrases y figurent, **32 donnent une amorce de 4 mots et 4 tokens cibles** après le filtre de préfixe BPE. Chaque segment a une amorce de 4 mots et **4 tokens cibles**. La validation fait donc **800 positions de tokens** et **200 suites de 4**, pas 880. Le nombre 880 est celui des prédictions du test de mémorisation de 20 phrases de la pièce 16. Il n’y a pas de « 880 suites » dans cette tâche ; je n’en invente pas.

Pour chaque décodeur :

- **teacher exact /200** : les 4 tokens sont tous top-1 avec le préfixe vrai ;
- **suite exacte /200** : la suite produite en libre est exactement la cible ;
- **top-1 par position** : le token produit à cette position est le bon ;
- **positions exactes /800** : somme des top-1 des quatre positions ;
- **candidat exact /200** : au moins un candidat du décodeur est exact, même s’il n’est pas choisi. C’est la mesure qui sépare « mal classé » de « jamais produit » ;
- **coût** : chemins évalués par phrase, passes d’échantillonnage, secondes, RSS maximal du processus.

## 2. Résultats

| décodeur | teacher exact | suites exactes | candidat exact | p1 | p2 | p3 | p4 | positions exactes /800 | secondes | RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| glouton | 0/200 | 0/200 | 0/200 | 4,0 % | 1,0 % | 1,0 % | 1,0 % | 14 | 2,86 | 525,2 Mo |
| faisceau 4 | 0/200 | 0/200 | 0/200 | 4,0 % | 0,5 % | 0,5 % | 0,0 % | 10 | 8,96 | 525,1 Mo |
| faisceau 8 | 0/200 | 0/200 | 0/200 | 3,5 % | 0,5 % | 0,5 % | 0,5 % | 10 | 18,62 | 525,1 Mo |
| rerank T=0,8 | 0/200 | 0/200 | 0/200 | 3,5 % | 1,5 % | 0,5 % | 0,5 % | 12 | 6,16 | 525,1 Mo |
| rerank T=1,0 | 0/200 | 0/200 | 0/200 | 0,5 % | 1,5 % | 1,0 % | 0,5 % | 7 | 6,27 | 525,0 Mo |
| score de fin T=0,8 | 0/200 | 0/200 | 0/200 | 2,0 % | 1,0 % | 0,5 % | 1,0 % | 9 | 6,89 | 525,0 Mo |

**Teacher exact reste à 0/200 pour tous.** Le teacher ne dépend pas du décodage : il confirme que le socle ne place jamais les 4 bons tokens en tête, même avec le préfixe vrai. Le teacher par position est **4,0 / 13,0 / 21,5 / 14,0 %**.

**Toutes les suites libres sont à 0/200.** Aucun décodeur ne produit une suite exacte. Le faisceau 8 et les 8 échantillons ne contiennent **aucun** candidat exact : ce n’est pas un problème de classement **dans ces 8 candidats**, la bonne suite n’est pas dans l’ensemble observé. Le score de fin de suite ne change rien.

### Test gelé

| décodeur | teacher exact | suites exactes | candidat exact | p1 | p2 | p3 | p4 | secondes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| glouton | 0/32 | 0/32 | 0/32 | 6,25 % | 6,25 % | 0,0 % | 0,0 % | 0,67 |
| faisceau 4 | 0/32 | 0/32 | 0/32 | 3,13 % | 3,13 % | 0,0 % | 0,0 % | 1,23 |
| faisceau 8 | 0/32 | 0/32 | 0/32 | 6,25 % | 6,25 % | 0,0 % | 0,0 % | 3,14 |
| rerank T=0,8 | 0/32 | 0/32 | 0/32 | 6,25 % | 0,0 % | 0,0 % | 0,0 % | 1,09 |
| rerank T=1,0 | 0/32 | 0/32 | 0/32 | 6,25 % | 3,13 % | 0,0 % | 0,0 % | 1,13 |
| score de fin T=0,8 | 0/32 | 0/32 | 0/32 | 6,25 % | 0,0 % | 0,0 % | 0,0 % | 0,76 |

Le teacher test par position est **6,25 / 9,38 / 31,25 / 18,75 %**. Le test confirme la validation : aucune suite exacte, aucun candidat exact, aucun gain de décodage.

### Coût par phrase

| décodeur | chemins scorés | passes d’échantillonnage | candidats finaux |
|---|---:|---:|---:|
| glouton | 4 | 0 | 1 |
| faisceau 4 | 13 | 0 | 4 |
| faisceau 8 | 25 | 0 | 8 |
| rerank T=0,8 | 8 | 32 | 8 |
| rerank T=1,0 | 8 | 32 | 8 |
| score de fin T=0,8 | 8 | 32 | 8 |

Un chemin scoré est un appel de modèle sur un préfixe. Pour le faisceau, le premier pas score 1 chemin, puis les 3 pas suivants scorent la largeur. Pour le reranking, 32 passes servent à tirer 8 suites de 4 tokens, puis 8 passes scorent les candidats complets.

## 3. Verdict

**Aucun décodeur n’est retenu.** Tous ont **0/200** suite exacte et **0/200** candidat exact en validation, et **0/32** sur le test. Le glouton reste le témoin : 4,0 % en p1, 0/200 exact. Le faisceau 4 égale p1 mais ne gagne aucune suite ; le faisceau 8 et les rerankings font moins bien ou égal.

La bonne suite n’est **pas dans les 8 faisceaux ni dans les 8 échantillons**. Le problème n’est donc pas le classement d’un candidat correct **dans ces ensembles** : le socle ne propose pas la suite correcte. **Le décodage n’est pas le verrou réparable ici.**

La deuxième graine n’a pas été lancée : aucun décodeur ne gagne, donc le garde-fou « vérifier un gagnant sur une deuxième graine » ne s’applique pas.

## 4. Ce que ça dit sur la voie suivante

Le décodage est fermé comme piste principale. Le faisceau ne fait pas apparaître un candidat correct, le reranking ne le trouve pas, et le score de fin ne le sauve pas. La prochaine pièce doit traiter le **contexte** : ce que le modèle peut voir et garder avant de produire les 4 tokens. Un contexte plus long, ou une architecture qui garde mieux le début de phrase, est la piste suivante. Un simple changement de décodeur ne suffit pas.

## 5. Ce que je n’ai pas mesuré

- Aucune recherche exhaustive de la suite cible dans le vocabulaire : 8 candidats, pas 1 024⁴. « Absente des candidats » veut dire absente des 8 faisceaux ou des 8 échantillons, pas de tout le vocabulaire.
- Le test gelé a 32 segments utilisables sur 40 phrases ; les 8 autres n’ont pas de préfixe de 4 mots qui donne 4 tokens cibles après le tokenizer.
- Aucun faisceau plus large que 8, aucun K plus grand que 8.
- Aucun score de reranking appris : uniquement la log-probabilité du modèle.
- Aucun décodage avec contrainte de phrase ou token de fin.
- Aucune deuxième graine, faute de gagnant.
- Le nombre 880 de la demande ne correspond pas à cette tâche : 200 segments × 4 = **800 positions**. J’ai mesuré 800 positions et 200 suites.
- Le teacher exact est identique pour tous les décodeurs : 0/200 en validation, 0/32 en test.
- Le temps affiché est **le décodage seul** ; le RSS inclut le modèle et le teacher. Les deux coûts ne sont pas mesurés sur la même fenêtre.
- La mémoire est le RSS maximal de chaque processus ; elle inclut le modèle et l’évaluation du teacher, pas seulement le décodeur.

## 6. Fiche « ce qu’on retient »

- Le socle gelé a **605 538 paramètres**. Le décodage ne coûte aucun paramètre.
- Le décodage le moins cher, glouton, fait **4,0 %** de p1, **0/200** suites exactes et **0/200** teacher exact. C’est le témoin.
- Le faisceau 4 coûte **8,96 s** pour 200 phrases et ne gagne rien.
- Le faisceau 8 coûte **18,62 s** et ne trouve aucun candidat exact.
- Les rerankings coûtent **6,16–6,27 s** et ne trouvent aucun candidat exact.
- **Décision :** rejeter les quatre décodeurs. Ne pas investir dans le décodage. La prochaine architecture doit changer le **contexte**, pas le classement de sortie.
