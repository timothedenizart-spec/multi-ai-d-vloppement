# Pièce 12 — budget seul

Question : plus de calcul, sans changer la taille, l’objectif, les données ni l’optimiseur, fait-il sortir les 4 jetons exacts de zéro et monter le top-1 ? Réponse : **le top-1 monte, mais ralentit ; les 4 jetons exacts restent à zéro. Le critère donne « incertain », pas « budget retenu ».**

## 1. Ce qui a été entraîné

Baseline d48, BPE 1024, 605 538 paramètres, AdamW, lr 3e-3, batch 8, seq_len 128, corpus2 et split E10 inchangés. Deux graines, 60 minutes chacune, un seul run lourd à la fois. Aucun changement d’objectif : entropie croisée du jeton suivant.

Des checkpoints sont sauvés à 15, 30, 45 et 60 minutes. Les mesures sont faites hors entraînement.

**Incident de run :** le premier essai de la graine 0 a été coupé par un redémarrage du runner à 27 minutes ; il a été jeté. La graine 1 a été reprise depuis son checkpoint de 50 min 56 s et a terminé à 60 min. La graine 0 finale est un run complet.

## 2. Résultats par jalon

Les deux graines n’ont pas le même débit machine : à 60 min, la graine 0 a fait 19 954 pas et 58,81M caractères ; la graine 1 a fait 25 995 pas et 76,63M caractères. Le budget est le même temps, pas le même nombre de pas.

| minutes | pas s0 / s1 | caractères s0 / s1 | bpc validation s0 / s1 | bpc test s0 / s1 | top-1 moyen (s0 / s1) | top-5 moyen | 4 jetons exacts | B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15 | 4 628 / 7 298 | 13,64M / 21,52M | 1,919142 / 1,884654 | 2,175987 / 2,089351 | **26,91 %** (26,22 / 27,60) | 48,95 % | 0/30 | 1/30 |
| 30 | 9 486 / 14 047 | 27,96M / 41,40M | 1,867928 / 1,848577 | 2,118396 / 2,065923 | **28,30 %** (27,94 / 28,67) | 50,43 % | 0/30 | — |
| 45 | 14 194 / 19 914 | 41,84M / 58,70M | 1,850129 / 1,832993 | 2,111621 / 2,043966 | **28,87 %** (28,67 / 29,07) | 50,97 % | 0/30 | — |
| 60 | 19 954 / 25 995 | 58,81M / 76,63M | 1,834803 / 1,826217 | 2,109984 / 2,058511 | **29,29 %** (29,18 / 29,40) | 51,46 % | 0/30 | 1/30 |

À 60 min, les 4 jetons exacts sont **0/30 pour chaque graine**, donc **0/60** au total. Les 4 mots exacts sont aussi **0/30** à chaque jalon mesuré. Les jetons proposés au dictionnaire restent entre 85 et 95 sur 120 selon la graine et le jalon.

## 3. Pente : elle ralentit

Gains moyens de top-1 entre jalons :

| intervalle | gain top-1 | caractères ajoutés | points par million de caractères | points par minute |
|---|---:|---:|---:|---:|
| 15 → 30 | +1,397 | +17,10M | 0,0817 | 0,0931 |
| 30 → 45 | +0,565 | +15,59M | 0,0362 | 0,0377 |
| 45 → 60 | +0,420 | +17,45M | 0,0241 | 0,0280 |

Le top-1 cumulé par minute est 1,79, 0,94, 0,64 puis 0,49 point. **La pente ralentit clairement** : le gain par million de caractères est divisé par 3,4 entre le premier et le dernier intervalle. Le bpc continue de baisser (1,919 → 1,835 pour s0 ; 1,885 → 1,826 pour s1), mais de moins en moins vite.

## 4. B et suites exactes

| jalon | s0 B | s1 B | 4 jetons exacts | 4 mots exacts |
|---|---:|---:|---:|---:|
| 15 min | 1/30 | 1/30 | 0/30 | 0/30 |
| 60 min | 1/30 | 1/30 | 0/30 | 0/30 |

Règle B : un segment d’au moins 4 mots consécutifs, syntaxiquement complet, sans mot malformé ni fragment de nom propre ; **B est binaire par run : B=1 dès qu’au moins un segment passe**, même si plusieurs passages sont listés comme exemples dans le CSV.

**B ne bouge pas.** Un seul échantillon par graine et par jalon passe, et ce n’est pas le même. Les 4 jetons exacts restent à zéro, comme les 4 mots exacts. Le budget améliore le jeton isolé, pas la suite de quatre.

## 5. Critère écrit et décision

Critère, dans `results/e18_protocol.txt`, avant les runs :

- budget retenu si le top-1 moyen à 60 min **dépasse 30,0 %** ou si **au moins une suite de 4 jetons exacts** apparaît sur les 60 préfixes ;
- budget rejeté si les 4 jetons exacts restent à 0 **et** si le top-1 moyen est **sous 28,0 %** ;
- entre 28,0 % et 30,0 % avec 0 suite exacte : **incertain**.

Top-1 moyen à 60 min : **29,289 %**. 4 jetons exacts : **0/60**. B : 1/30 dans les deux graines.

**Décision : incertain.** Le budget n’est pas rejeté (29,29 % > 28 %), mais il n’est pas retenu (29,29 % < 30 %, aucune suite exacte). Aucune promesse n’est faite.

## 6. Projection

- **Top-1 30 % :** il manque 0,711 point. Au dernier intervalle (0,028 point/min), il faudrait environ **25 min** de plus ; au rythme 30–45 min (0,038 point/min), environ **19 min**. La pente baisse, donc la vraie valeur est probablement plus longue. Ordre de grandeur : **20–50 min de plus**, sans garantie.
- **B 20/30 :** **aucune projection finie possible**. B vaut 1/30 à 15 min et 1/30 à 60 min ; le taux ne monte pas. Les 4 jetons exacts sont à zéro sur 60 préfixes au jalon 60. Avec zéro événement exact, aucune pente positive n’est identifiable : le temps pour 20/30 n’est pas chiffrable et dépasse certainement le budget mesuré de 60 min. On ne peut pas démontrer qu’il est sous 10 h ; on ne peut pas non plus le chiffrer. C’est une absence de projection, pas une promesse.

## 7. Verdict

**Partiel.**

Le protocole est complet : deux graines, quatre jalons, bpc validation et test, top-1/top-5, suites exactes, B manuel. Le résultat est clair mais ne tranche pas le critère : **top-1 29,29 %, pente qui ralentit, 4 jetons exacts 0/60, B 1/30 stable.** Le budget est un levier faible pour le top-1 et **pas un levier pour les suites de quatre** à 60 minutes.

## 8. Non mesuré

- Aucun run de 120 minutes.
- B n’a pas été recompté aux jalons 30 et 45 min, seulement à 15 et 60 min comme demandé.
- Les deux graines n’ont pas le même nombre de pas ni de caractères, à cause du débit machine et de la reprise.
- Aucun corpus long de phrases entières n’a été testé.

## 9. Prochaine pièce proposée

**Prolonger le budget à 120 minutes avec une seule graine** pour voir si le top-1 dépasse 30 % ; si les 4 jetons exacts restent à 0, arrêter le budget et passer au corpus long de phrases entières.

## 10. Fichiers

- `experiments/e18_train.py` : run 60 min, checkpoints 15/30/45/60, reprise.
- `experiments/e18_measure.py` : mesures des checkpoints.
- `results/e18_protocol.txt` : critère écrit avant les runs.
- `results/e18_continuous.csv` : huit lignes, deux graines x quatre jalons.
- `results/e18_b_scores.csv` : comptes B à 15 et 60 min.
- `results/e18_samples/` : échantillons B.
- `results/e18_runs/` : deux runs et le run interrompu.
