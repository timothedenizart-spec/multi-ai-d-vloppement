# M3 — Le plafond de 0,634 vient-il du budget ou du socle ?

Rappel de la note precedente, a garder tel quel : **le rejeu ne conserve rien.** Il garde 15 a 16 %
de ce que garde une copie gelee sur les taches sequentielles (B rappel, D copie, E inverse), et il
fait 100 % uniquement la ou le modele final est deja bon : il termine sur les taches faciles.

Trois taches qui echouent, une a la fois, aucune interference. Graine declaree : **0** pour
l'initialisation et l'ordre des donnees, **4242** pour la sonde de 400 exemples. Une seule graine :
c'est une courbe, pas une estimation d'ecart-type.

Commandes : `python3 -m pulse.m3`, log `runs/m3.log`, donnees `runs/m3.json`.

## Correction importante, avant les courbes

**F parite est a la chance, pas a 0,48 de competence.** Une parite de 4 bits se devine une fois sur
deux : la chance est 0,50. Mes mesures : 0,495 / 0,495 / 0,505 a 900, 1 800 et 3 600 pas, et 0,505
avec le socle d96. La perte reste a 0,693 = ln 2. Le modele repond une classe fixe. F n'est pas
appris du tout, et il ne l'est jamais dans cet essai.

Consequence sur M2 : F ajoutait un faux 0,5 dans toutes les moyennes. Sans F (6 taches) :

| bras M2 | moyenne 6 taches (par graine) | minimum (par graine) |
|---|---|---|
| gele (plafond) | 0,660 (0,823 / 0,621 / 0,535) | 0,249 (0,520 / 0,113 / 0,113) |
| tete par tache | 0,391 (0,391 / 0,379 / 0,402) | 0,098 (0,080 / 0,093 / 0,120) |
| rejeu | 0,355 (0,363 / 0,349 / 0,354) | 0,066 (0,067 / 0,067 / 0,063) |

Le plafond monte a 0,660 et le rejeu descend a 0,355 : l'ecart entre conserver et ne pas conserver
est encore plus grand que je ne l'ai ecrit. Aucun bras ne change de verdict.

## 1. Courbe de budget (socle d48, 79 737 p)

| tache | chance | 900 pas | 1 800 pas | 3 600 pas | lecture |
|---|---|---|---|---|---|
| B rappel | 0,063 | 0,455 | 0,512 | **0,518** | +0,06 puis **plateau** (2x plus de pas : +0,005) |
| F parite | 0,500 | 0,495 | 0,495 | **0,505** | **plat a la chance** sur les 3 budgets |
| C comptage | 0,100 | 0,640 | 0,650 | **0,760** | +0,12, encore en hausse a 3 600 |

Pertes finales : B 0,776 (elle ne descend pas vers 0), F 0,693 (= ln 2), C 0,478.

## 2. Courbe de capacite (socle d96, 173 241 p, au meilleur budget de chaque tache)

| tache | d48 | d96 | ecart | pas |
|---|---|---|---|---|
| B rappel | 0,518 | 0,480 | **-0,038** | 3 600 |
| F parite | 0,505 | 0,505 | **0,000** | 3 600 |
| C comptage | 0,760 | 0,745 | **-0,015** | 3 600 |

Doubler la largeur ne fait rien gagner sur les trois taches, et coute +93 504 parametres
(x2,2) et +6 a +8 s par essai.

## 3. Tableau complet des essais

| tache | largeur | pas | exactitude | parametres | secondes | memoire (poids + momentum) |
|---|---|---|---|---|---|---|
| B rappel | d48 | 900 | 0,455 | 79 737 | 9,5 | 637 896 o |
| B rappel | d48 | 1 800 | 0,512 | 79 737 | 15,8 | 637 896 o |
| B rappel | d48 | 3 600 | 0,518 | 79 737 | 33,9 | 637 896 o |
| B rappel | d96 | 3 600 | 0,480 | 173 241 | 36,0 | 1 385 928 o |
| F parite | d48 | 900 | 0,495 | 79 737 | 5,1 | 637 896 o |
| F parite | d48 | 1 800 | 0,495 | 79 737 | 11,7 | 637 896 o |
| F parite | d48 | 3 600 | 0,505 | 79 737 | 20,7 | 637 896 o |
| F parite | d96 | 3 600 | 0,505 | 173 241 | 28,6 | 1 385 928 o |
| C comptage | d48 | 900 | 0,640 | 79 737 | 7,8 | 637 896 o |
| C comptage | d48 | 1 800 | 0,650 | 79 737 | 15,4 | 637 896 o |
| C comptage | d48 | 3 600 | 0,760 | 79 737 | 29,6 | 637 896 o |
| C comptage | d96 | 3 600 | 0,745 | 173 241 | 30,5 | 1 385 928 o |

## 4. Reponse : ni budget ni capacite, pour deux taches sur trois

**B rappel : ni budget ni capacite.** Le budget sature des 1 800 pas (0,512) et 3 600 pas
n'ajoutent que 0,005. Le socle elargi fait moins bien (0,480). La tache est apprise a moitie et
s'arrete la, avec une perte qui ne descend pas sous 0,76.

**F parite : ni budget ni capacite, et pas apprise du tout.** 0,495 / 0,495 / 0,505 : c'est la
chance a chaque budget, a 3 600 pas comme a 900, et le socle d96 donne exactement le meme chiffre.
La perte reste a ln 2. C'est le resultat majeur de cette piece : **une tache reste non apprise a
3 600 pas et avec un socle elargi**, et le modele ne le signale pas — il repond une classe fixe et
affiche 0,50, qui ressemble a une competence moyenne.

**C comptage : le budget aide, la capacite non.** 0,640 -> 0,760 entre 900 et 3 600 pas (+0,12,
toujours en hausse), et d96 n'ajoute rien (-0,015). C'est la seule des trois ou allonger le budget
paie, et elle n'est pas finie a 3 600 pas.

Donc le plafond de 0,634 de M2 ne vient pas d'un manque de largeur : elargir ne rend rien. Il vient
pour partie du budget (C), et pour le reste d'un plafond d'apprentissage qui n'est ni l'un ni
l'autre : le socle a une seule cellule recurrente, une tete liee aux embeddings, et l'entrainement
est du SGD. B sature, F ne demarre pas. Ces deux echecs sont des echecs de **procedure
d'apprentissage**, pas de ressources : plus de pas ni plus de neurones ne les corrigent.

## 5. Ce que je n'ai pas mesure

- Une seule graine (0), comme annonce. Les courbes disent la tendance pour cette graine, pas la
  dispersion. F atteignait 1,00 sur une autre graine dans l'etape 3 de la fusion : la tache est
  instable, pas impossible. Je ne peux donc pas dire "F est inapprenable", seulement "F n'est pas
  apprise ici, ni a 3 600 pas, ni a d96".
- La largeur d96 seulement, jamais d192, et seulement au meilleur budget (pas de courbe 2D complete).
- Aucun autre optimiseur (Adam), aucun autre type de cellule, aucune normalisation : je ne separe
  donc pas "optimisation" de "representation". C'est la prochaine experience a faire, et elle est
  moins chere que d'elargir.
- Pas de sonde sur les representations internes : je ne sais pas si l'information est absente ou
  presente mais mal lue par la tete.
- B et C n'ont pas ete poussees au-dela de 3 600 pas : C etait encore en hausse, son point
  d'apprentissage n'est pas trouve.
