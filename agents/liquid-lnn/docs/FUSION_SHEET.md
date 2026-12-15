# Fiche fusion — ce qu'on intègre dans P.U.L.S.E.

Décision prise sur les trois passes. Chaque chiffre vient de `docs/RESULTS_ROUND2.md` et
`docs/RESULTS_ROUND3.md` (CSV : `results/*_r2.csv`, `results/*_r3.csv`).

## À intégrer

| élément | quoi | preuve chiffrée |
|---|---|---|
| **OUI** | **Élargir le petit LM + ajouter un adaptateur MLP sans état après le GRU** (`h + MLP(h)`, MLP 96→56→96, tanh), 10 908 paramètres de plus que le socle | à paramètres égaux (140 003 contre 139 992), l'adaptateur bat la base élargie de **0,057 / 0,062 / 0,066 bit** sur 3 graines sur 3, et de +1,50 / +7,25 / +5,25 points de décision (seuil atteint sur 2 graines sur 3) |
| **NON** | Module liquide (LTC simplifié) en lecture | perd contre un placebo sans dynamique de **0,076 bit** et **5,0 points**, 3 graines sur 3, pour 2,4× le temps par pas (passe 2) |
| **NON** | Élargir seulement le modèle (d_emb, d_hidden) sans adaptateur | +0,017 bit en moyenne, décision inchangée (0,700 contre 0,699), 0 graine sur 3 au seuil (passe 3) |

## Prix en calcul

| configuration | paramètres | s/pas | pic RSS | × base |
|---|---:|---:|---:|---:|
| socle | 129 088 | 0,058 | 414 Mo | 1,0× |
| **socle + adaptateur (à retenir)** | 139 992 | 0,075 | 415 Mo | **1,3×** |
| socle + adaptateur à moitié (option économe) | 134 588 | 0,072 | 415 Mo | 1,2× |
| socle + liquide (rejeté) | 139 996 | 0,181 | 427 Mo | 3,1× |

Gain par rapport au socle : **0,073 bit de BPC** et **+4,8 points** de décision en
moyenne (passe 2), pour **1,3× le temps par pas** et +1 Mo de mémoire vive.

## Risques

- Gain mesuré à petite échelle (130-140 k paramètres, 4000 pas, 1,4 époque) : à revérifier
  avant de généraliser ; l'effet peut se réduire avec un modèle plus grand ou mieux
  entraîné.
- Gain de décision moins solide que le gain de BPC : sur la graine 1234 il n'est que de
  +1,50 point (sous le seuil de 3 points, sous l'écart entre graines).
- L'adaptateur ajoute un hyperparamètre (largeur du MLP) ; la moitié suffit presque
  (0,7417 de décision, 2,3634 de BPC), donc commencer petit.
- Aucun test d'inférence en flux continu, aucun test hors français.
- Le module liquide est abandonné : ne pas le réintroduire dans le chemin de production
  sans un nouveau protocole à paramètres appariés.

## Formulation pour le rapport de projet

« À paramètres appariés, un adaptateur MLP sans dynamique bat une base élargie de
0,057-0,066 bit de BPC (3 graines sur 3) et de 1,5-7,3 points de décision (2 graines sur
3). Le module liquide à temps continu, testé au même budget, perd 0,076 bit et 5 points
contre ce même adaptateur, pour 2,4× le temps par pas. Conclusion : élargir avec un
adaptateur, pas ajouter de dynamique continue. »
