# Pièce 3 — rejeu sur 3 graines, balayage du taux, tenue sur 3 tâches

Dernière pièce. Rien de la pièce 1 ni de la pièce 2 n'est refait.

```bash
.venv/bin/python -m bench.retention3     # 3 graines × 3 bras, suite A → B → C
.venv/bin/python -m bench.replay_rate    # 5 / 10 / 25 % sur Titans + rejeu
.venv/bin/python -m unittest discover -s tests   # 25 tests
```

Tests : **25 / 25 passent** (21 précédents + 4 nouveaux : formes et masque de la
tâche C, cible égale au comptage recalculé, déterminisme par graine, tampon de
la tâche B).

Régime identique à la pièce 2 : tâche A = langue (250 pas), tâche B = rappel
associatif (250 pas), lambda EWC hors sujet ici. Le rejeu prélève 10 % du lot
(3 séquences sur 32) dans un tampon de 48 fenêtres de 129 tokens (24,2 ko).

## 1. Rejeu sur 3 graines (1337, 2025, 4242) — chute sur A après B

| bras | chute de bpc sur A | bits/token sur B | exactitude B |
|---|---|---|---|
| socle | 5,1476 ± 0,0511 | 4,6428 ± 0,1672 | 0,1575 |
| rejeu 10 % | **0,1075 ± 0,0037** | 4,7584 ± 0,0989 | 0,1406 |
| Titans + rejeu 10 % | **0,2116 ± 0,0029** | **3,8512 ± 0,1132** | 0,2278 |

Gains appariés par graine, contre le socle :

| mesure | rejeu 10 % | Titans + rejeu 10 % |
|---|---|---|
| chute sur A | **−5,0400 ± 0,0528** | **−4,9360 ± 0,0484** |
| bits/token sur B | +0,1156 ± 0,1241 | −0,7916 ± 0,0546 |

Lecture : le gain sur la rétention est de 5,04 bpc pour un écart entre graines de
0,053 — **95 fois plus grand que la dispersion**. Le rejeu est confirmé.
Sur B, le coût du rejeu seul (+0,116 bit/token) est plus petit que l'écart entre
graines (±0,124) : il n'est pas distinguable de zéro. Avec Titans, B est
franchement meilleure (−0,792 ± 0,055).

## 2. Balayage du taux (Titans + rejeu, graine 1337)

| taux | chute sur A | exactitude B | bits/token B | ms par pas de B | tampon |
|---|---|---|---|---|---|
| 5 % | +0,3025 | 0,270 | 3,7938 | 107,0 | 24,2 ko |
| **10 %** | **+0,2111** | 0,211 | 3,9688 | 112,0 | 24,2 ko |
| 25 % | +0,2699 | 0,184 | 4,2866 | 123,7 | 24,2 ko |

La chute varie de 0,21 à 0,30 bpc entre 5 % et 25 % : **c'est un plateau**, pas
une pente. 10 % est le meilleur point sur la rétention ; 5 % protège un peu
moins A mais garde une meilleure tâche B pour 5 ms de moins par pas. 25 % est le
plus cher et le moins bon : à ce taux, le lot de B est trop dilué (8 séquences
de A sur 32) et B s'apprend moins bien.

Conclusion : **10 % est dans le plat, et c'est le meilleur compromis mesuré.**
Il n'y a pas de réglage caché nettement meilleur ; 5 % est une variante
acceptable si le calcul est serré.

## 3. Troisième tâche (A langue → B associatif → C comptage)

Tâche C : un chiffre cible, 12 chiffres tirés au hasard, un marqueur ; la réponse
est le nombre d'occurrences du chiffre cible modulo 10. Pendant C, le rejeu tire
10 % du lot dans A et dans B, moitié-moitié.

| mesure | socle | rejeu 10 % | Titans + rejeu 10 % |
|---|---|---|---|
| bpc A avant | 2,6820 | 2,6820 | 2,6024 |
| bpc A après B | 7,8295 | 2,7895 | 2,8140 |
| bpc A après C | 5,8936 | **2,8096** | **2,8963** |
| chute sur A après C | 3,2115 ± 1,0094 | **0,1276 ± 0,0097** | **0,2939 ± 0,0150** |
| exactitude B après B | 0,1575 | 0,1406 | 0,2278 |
| exactitude B après C | **0,0000** | 0,0651 | 0,1120 |
| bits/token B après C | 9,0545 ± 1,5349 | 6,3045 ± 0,0609 | 6,1527 ± 0,2780 |
| exactitude C | 0,4740 | 0,4479 | 0,4635 |

(les bpc « avant » et « après B » sont les moyennes des 3 graines ; le détail par
graine est dans `results/retention3.csv`.)

Trois constats :

1. **la protection de A tient sur trois tâches.** Après C, A reste à 0,13 bpc de
   son niveau d'origine avec rejeu (96 % de l'oubli évité), 0,29 avec Titans
   (91 %), contre 3,21 pour le socle. Le socle, lui, est à 5,89 bpc sur A
   (il remonte un peu après B : 7,83 → 5,89, sans revenir près du départ).
2. **la tâche B, elle, se dégrade quand même.** Son exactitude tombe de 0,141 à
   0,065 (rejeu) et de 0,228 à 0,112 (Titans), et son coût passe de 4,76 à
   6,30 bits/token. Le socle est pire encore : exactitude 0,000, c'est-à-dire
   plus rien. Donc le rejeu **amortit** la casse de B sans l'empêcher.
3. **la tâche C s'apprend normalement** dans les trois bras (0,45–0,47), avec
   une très légère baisse chez les bras qui rejouent (−0,026 d'exactitude,
   ± 0,009) : le budget de pas est partagé, c'est le prix direct du rejeu.

Cause probable de la dégradation de B : à 10 % et moitié-moitié, B ne reçoit que
1,6 séquences par lot pendant C (contre 3 pour A). Le tampon est aussi petit
(48 fenêtres). Ce n'est pas un défaut du principe, c'est un défaut de dose sur la
deuxième tâche — je ne l'ai pas corrigé, faute de temps dans cette pièce.

## Verdict par point

| point | critère | résultat |
|---|---|---|
| 1. rejeu sur 3 graines | gain > écart entre graines | **confirmé** : −5,04 ± 0,05 bpc, écart 0,053 ; sur B, coût +0,116 ± 0,124 (non distinguable de zéro) |
| 2. meilleur taux | existe-t-il mieux que 10 % ? | **non, plateau 5–25 %** ; 10 % meilleur sur la rétention, 5 % acceptable et moins cher, 25 % à éviter |
| 3. tenue sur 3 tâches | la protection tient-elle ? | **partielle** : A protégée à 96 % (rejeu) et 91 % (Titans) ; B perd environ la moitié de son exactitude (0,141→0,065 et 0,228→0,112) mais reste loin devant le socle (0,000) |

## Ce que je n'ai pas mesuré

- le balayage du taux n'a **qu'une graine** (1337) : les écarts de 0,06–0,09 bpc
  entre 5 %, 10 % et 25 % ne sont pas accompagnés d'un intervalle de confiance ;
- pas de contrôle « tâche C seule » : je ne peux pas dire si C plafonne à 0,45
  à cause de l'interférence ou parce que la tâche est difficile ;
- pas de correction de la dose par tâche (quota réservé par tâche, tampon plus
  grand, rejeu équiréparti) — c'est la piste évidente pour sauver B ;
- pas de 4e tâche, pas de retour sur A après C (réapprentissage) ;
- les tâches ont chacune 250 pas, aucune n'est convergée ;
- pas de consolidation de la mémoire Titans dans les poids lents.

## Fiche finale — ce qu'on intègre dans P.U.L.S.E.

**Titans avec momentum + rejeu à 10 %.**

| élément | réglage | prix mesuré |
|---|---|---|
| mémoire Titans | `d_k = d_v = 32`, η appris, μ = 0,9, porte d'oubli non retenue | +16 385 paramètres (+11 %), ×3,4 en temps par pas (84,6 ms contre 25,2 ms, T = 128, B = 16), +35 Mo de RSS |
| rejeu | tampon de 48 fenêtres de 129 tokens (24,2 ko), 10 % du lot, un pas de perte supplémentaire | ×1,6 de temps par pas sur la phase B, aucun paramètre |
| ensemble | — | ×3,9 de temps sur un cycle complet mesuré (54 s contre 14 s pour 250 + 250 pas), 163 835 paramètres |

Ce qu'on achète : rappel associatif à d = 1000 de 0,970 contre 0,343 (+62,8 points,
stable sur 3 graines), bpc de langue −0,038 ± 0,025, et l'oubli de la première
tâche coupé de 96 % sur une suite de trois tâches.

Ce qu'on n'achète pas : la protection des tâches **intermédiaires**. B perd la
moitié de son exactitude quand C arrive. Avant la mise en production, il faut
soit un quota de rejeu réservé par tâche, soit un tampon plus grand. C'est le
prochain chantier, et il coûte uniquement de la mémoire et du temps de calcul,
pas des paramètres.
