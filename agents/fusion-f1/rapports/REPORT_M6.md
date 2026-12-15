# M6 — Decouplage lecture / recurrence : re-injection et test generalise

Graine 0, sonde 400 exemples (graine 4242). Meme budget total dans les deux bras :
**1 800 pas**. Bras decouple = 900 pas joints (recurrence + lecture actuelle) puis recurrence gelee
et 900 pas de tete seule. Commandes : `python3 -m pulse.m6`, log `runs/m6.log`, donnees `runs/m6.json`.

## 1. Re-injection : la tete apprise seule, remise dans le modele

Socle temoin entraine 1 800 pas sur F parite (exactitude jointe **0,495**), puis gele. Tete
48 -> 32 -> vocabulaire (40 937 p), Adam, 900 pas sur l'etat fige.

| tete entrainee sur | exactitude F | bpc langue | top-1 langue | secondes |
|---|---|---|---|---|
| F parite seule | **0,495** | 10,71 | 0,000 | 2,9 |
| langue seule | 0,000 | 2,90 | 0,309 | 45,1 |
| melange (texte + F) | **0,505** | 3,00 | 0,299 | — |

**La re-injection ne reproduit pas le 1,000 de la sonde.** La tete remise dans le modele donne
0,495, exactement le score de la lecture jointe. Le seul point positif : une tete entrainee seule
sur le texte atteint 2,90 bpc (top-1 0,309) sur un socle qui n'a jamais vu de texte, donc une tete
peut apprendre quelque chose sur un etat fige. Mais pour F parite, non.

## 2. Decouplage generalise : joint contre decouple, 1 800 pas chacun

| tache | joint | decouple | ecart | parametres | secondes |
|---|---|---|---|---|---|
| B rappel | 0,5125 | 0,5025 | **-0,010** | 79 737 -> 120 674 | 12,3 -> 10,3 |
| C comptage | 0,6500 | 0,5275 | **-0,1225** | 79 737 -> 120 674 | 11,4 -> 9,1 |
| langue (top-1) | 0,3779 | 0,3750 | **-0,0029** | 79 737 -> 120 674 | 159,9 -> 941 (*) |
| langue (bpc) | 2,1969 | 2,2798 | **+0,083** (pire) | | |

(*) Le temps du bras decouple sur la langue est fausse par la contention : un autre calcul tournait
sur les memes 4 coeurs pendant cette mesure (sec_trunk 895 s au lieu de ~40 s). Je ne l'utilise pas
comme cout reel.

**Le decouplage ne gagne pas.** Il perd sur les trois taches : -0,010 sur B, -0,1225 sur C, et sur
la langue le top-1 est identique a 0,003 pres mais le bpc est **moins bon de 0,083**. Il coute
+40 937 parametres (+51 %) dans tous les cas. Aucun point ou il gagne, meme petit.

## 3. Pourquoi le 1,000 de la sonde ne se retrouve pas

Trois differences, mesurees ou constatees :

1. **La sonde a 1,000 etait hors du modele** : classifieur 48 -> 32 -> 2 entraine sur 3 000
   caracteristiques mises en cache, avec 1 500 pas d'Adam a lr 0,02, sur une tache a 2 classes.
   La tete testee ici a 1 141 sorties (tout le vocabulaire), 900 pas, lr 1e-2 : ce n'est pas le
   meme probleme d'optimisation.
2. **Le socle gele n'a vu que 900 pas** dans le bras decouple (contre 1 800 pour la sonde) : l'etat
   sur lequel la tete apprend est moins forme.
3. **Le cout** : la tete ajoute 40 937 p (+51 %) pour un resultat inferieur.

Je n'ai pas pu finir le balayage qui aurait separe ces trois causes (tete a 2 sorties, 2 000 pas,
lr 0,03 ; tete a 1 141 sorties, 2 000 pas, lr 0,03) : le calcul a ete tue par la limite de temps
avant d'ecrire un seul resultat. Je ne peux donc pas dire si une tete mieux reglee rattrape le
1,000, ni si le probleme est la dimension de sortie, le nombre de pas ou le socle gele trop tot.

## 4. Verdict

- La re-injection echoue : **0,495** contre 0,495 en joint, sur le meme socle.
- Le decouplage generalise echoue : **-0,010 / -0,1225 / -0,0029** (et +0,083 bpc) sur B, C, langue,
  pour +51 % de parametres.
- Il ne tient sur **aucune** des trois taches, donc la condition demandee (gagner sur au moins deux
  taches) n'est pas remplie, et de loin.

Le resultat de M5 reste vrai — l'information est dans l'etat, la lecture jointe ne l'extrait pas —
mais **la solution "geler la recurrence et entrainer une tete a part" ne la rend pas exploitable**
dans les conditions testees. Le point ouvert n'est donc pas resolu : il est deplace vers le reglage
de la tete (dimension de sortie, nombre de pas, lr), que je n'ai pas fini de balayer.

## 5. Ce que je n'ai pas mesure

- Le balayage de tete qui devait separer dimension de sortie / nombre de pas / socle gele trop tot :
  tue par la limite de temps, zero resultat.
- Une seule graine (0) partout.
- Le temps reel du bras decouple sur la langue (mesure faussee par la contention).
- Aucun test du decouplage sur les taches D, E, G, H, ni sur un curriculum a plusieurs taches.
- Aucun essai ou la tete est entrainee sur un socle gele apres 1 800 pas joints (le protocole
  demande 900 + 900, je n'ai pas teste 1 800 + 900).
