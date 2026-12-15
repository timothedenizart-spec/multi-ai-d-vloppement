# M4 — Optimiseur, tete de sortie ou recurrence : laquelle des trois causes ?

Deux taches qui echouent (F parite, B rappel), une a la fois, aucune interference.
1 800 pas partout, meme donnee (graine 0 et 1 pour l'init et l'ordre, sonde 400 exemples,
graine 4242). Chance : F parite **0,500**, B rappel **0,0625**.

Commandes : `python3 -m pulse.m4 --arms sgd,adam,head,gru --tasks F_parite,B_rappel --seeds 0,1`,
log `runs/m4.log`, donnees `runs/m4.json`.

Bras :

- `sgd` : temoin, socle d48 (adaptateur + Titans), SGD Nesterov lr 0,2 ;
- `adam` : memes poids, Adam lr 3e-3 ;
- `head` : tete de sortie decouplee 48 -> 64 -> vocabulaire (tanh), SGD, embeddings plus lies a la sortie ;
- `gru` : recurrence a etat, cachee declaree 48, sortie liee aux embeddings, SGD.

## Tableau des essais

| tache | bras | exactitude (graine 0 / 1) | pas | parametres | secondes |
|---|---|---|---|---|---|
| F parite | sgd (temoin) | 0,495 / 0,505 | 1 800 | 79 737 | 8,4 / 8,2 |
| F parite | adam | 0,505 / 0,495 | 1 800 | 79 737 | 9,1 / 9,7 |
| F parite | tete decouplee | 0,505 / 0,505 | 1 800 | 160 418 | 8,5 / 8,6 |
| F parite | gru | 0,495 / 0,505 | 1 800 | 71 376 | 4,4 / 5,4 |
| B rappel | sgd (temoin) | 0,513 / 0,498 | 1 800 | 79 737 | 14,0 / 13,7 |
| B rappel | adam | 0,090 / 0,098 | 1 800 | 79 737 | 13,0 / 14,2 |
| B rappel | tete decouplee | 0,500 / 0,513 | 1 800 | 160 418 | 14,3 / 13,3 |
| B rappel | gru | 0,515 / 0,473 | 1 800 | 71 376 | 7,3 / 6,3 |

## Le diagnostic qui tranche : F parite repond toujours la meme chose

Sur la sonde de 400 exemples, le modele temoin predit **bit 0 sur 400 exemples sur 400**.
Exactitude 0,495 : c'est exactement la part de « pair » dans la sonde. Ce n'est pas une competence
faible, c'est une reponse constante. Le meme test sur B rappel donne des predictions reparties
(37, 37, 35, 34 sur les quatre valeurs les plus frequentes) et une exactitude de 0,512 : la, le
modele aprend vraiment quelque chose, a moitie.

## Combien de graines pour distinguer un vrai 0,60 de la chance ?

Formule : n = 2 s² (1,96 + 0,84)² / 0,10², avec s l'ecart-type entre graines.

- **F parite** : s = 0,0052 sur les 8 essais (tous bras confondus), donc n = **0,04**.
  Une seule graine suffit : la dispersion est plus petite que la distance a mesurer. Et les 8 essais
  sont tous dans 0,495-0,505, ce qui est la signature d'une reponse constante, pas d'un vrai 0,60.
- **B rappel** : s = 0,189 en incluant Adam (le seul bras qui s'effondre), donc n = **57** graines.
  Sans Adam, s = 0,0165 et n = **0,43** : une graine suffit aussi. J'ai fait 2 graines par bras,
  soit 8 essais au total par tache.

## Reponse : aucune des trois causes

**F parite** : 0,495 a 0,505 sur les 8 essais et les 4 bras. Adam ne la sort pas de la chance,
la tete decouplee non plus, la recurrence GRU non plus. Le modele repond une classe fixe dans tous
les cas. Aucune des trois causes n'est la bonne, et le fait qu'aucun des trois changements ne bouge
d'un millieme indique que le probleme est en amont des trois : la tache n'est pas representable
par ce que le modele recoit (4 bits + un tag, une seule cellule ou 48 unites GRU), pas par la facon
dont on optimise ou dont on sort le resultat.

**B rappel** : tous les bras sauf Adam plafonnent entre 0,473 et 0,515, c'est-a-dire la meme
moitie de tache apprise. Tete decouplee : 0,500 et 0,513. GRU : 0,515 et 0,473. Le plafond ne bouge
pas. Adam fait nettement pire (0,09-0,10), donc l'optimiseur adaptatif, seul, n'aide pas : il lui
manque des pas ou un autre reglage, et je ne l'ai pas explore.

**Conclusion** : ni l'optimisation (Adam), ni la representation de sortie (tete decouplee), ni la
memoire interne (GRU) ne debloquent F parite ou B rappel a 1 800 pas. Les trois ensemble ? Je ne les
ai pas combines, donc je ne peux pas repondre a cette variante. Ce que je peux dire : pris
separement, les trois echouent, et F echoue de la meme facon exacte dans les quatre cas.

Ce qui change, en revanche, c'est le prix : le GRU atteint les memes scores avec **71 376 p**
(soit -10 % contre 79 737) et **2 fois moins de temps** (0,0035-0,0040 s/pas contre 0,008). La tete
decouplee coute **2 fois plus de parametres** (160 418) pour la meme exactitude.

## Ce que je n'ai pas mesure

- La combinaison des trois changements (demandee comme variante : non faite).
- Un balayage de lr pour Adam (3e-3 seulement) : son echec sur B peut etre un mauvais reglage.
- D'autres tailles de cachee GRU (48 seulement) ni de tete (64 seulement).
- F parite avec plus de bits ou moins de bits : le point ou elle devient apprenable n'est pas cherche.
- Aucune sonde interne : je ne sais pas si l'etat contient l'information de parite et que la lecture
  la perd, ou si l'information n'y est jamais. C'est la mesure qui manque pour conclure entre
  « representation » et « tache mal posee ».
- 2 graines par bras, pas 57 : pour B, la borne haute (0,189) dit qu'il faudrait 57 graines pour
  separer un vrai 0,60 de 0,50 si Adam reste dans l'echantillon ; je ne les ai pas faites.
