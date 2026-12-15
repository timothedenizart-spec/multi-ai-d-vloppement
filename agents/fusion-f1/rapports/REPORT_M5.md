# M5 — F parite : tache mal posee, information absente, ou lecture ?

Temoin : socle d48 (adaptateur + Titans), SGD Nesterov lr 0,2, 1 800 pas, graine 0.
Sonde 400 exemples, graine 4242. Commandes : `python3 -m pulse.m5`, log `runs/m5.log`,
donnees `runs/m5.json` (+ un essai de sonde non lineaire lance a la main, chiffres ci-dessous).

## 1. La tache est bien posee : comptes exacts

| jeu | exemples | cible « pair » (bit 0) | cible « impair » (bit 1) | part de bit 0 | alignement entree -> etiquette |
|---|---|---|---|---|---|
| entrainement (graine 0) | 5 000 | 2 551 | 2 449 | 0,510 | 5 000 justes / 0 faux |
| sonde (graine 4242) | 5 000 | 2 446 | 2 554 | 0,489 | 5 000 justes / 0 faux |
| sonde 2 (graine 777) | 5 000 | 2 515 | 2 485 | 0,503 | 5 000 justes / 0 faux |

La tache est equilibree (49 a 51 %), et le controle d'alignement recalcule la parite depuis les
4 bits d'entree : 15 000 exemples sur 15 000 tombent juste, aucun decalage d'un pas. Donc mon 0,495
n'est pas la frequence d'une classe majoritaire : la reponse constante a 0 donne 0,489 a 0,510
selon la sonde, et le modele fait 0,495.

## 2. Sonde interne : l'information est la, la lecture la perd

Etat cache du temoin entraine (position juste avant la reponse), classifieur lineaire entraine
separement sur 3 000 exemples, teste sur 1 000 :

| sonde sur l'etat | exactitude test | reference (classe majoritaire) |
|---|---|---|
| parite (la cible) | 0,565 puis **0,882** | 0,509 |
| dernier bit lu (controle) | **1,000** | 0,510 |
| nombre de 1 dans les 4 bits (controle) | **1,000** | 0,369 |
| parite, sonde non lineaire 48 -> 32 -> 2 | **1,000** | 0,509 |

Deux chiffres pour la meme sonde lineaire : 0,565 en 600 pas de descente (lr 0,05), 0,882 en
1 500 pas (lr 0,02). La premiere etait sous-entrainee, je garde les deux pour ne pas choisir apres
coup.

Ce que ces chiffres disent :

- l'etat contient **le compte exact** des 1 (1,000 sur 5 classes) et **le dernier bit** (1,000) :
  la sonde fonctionne, la cellule unique n'a pas perdu l'entree ;
- l'etat contient la parite **decodable a 100 %** (sonde 48->32->2 : 1,000) ;
- le modele, lui, repond bit 0 sur 400 exemples sur 400, exactitude 0,495.

L'information n'est donc pas absente. Elle est formee dans l'etat et perdue a la lecture.

## 3. Adam : mauvais reglage, ou vrai echec ?

1 800 pas, graine 0, 400 exemples de sonde.

| tache | adam 1e-3 | adam 3e-3 | adam 1e-2 | temoin SGD 0,2 |
|---|---|---|---|---|
| F parite | 0,495 | 0,505 | 0,505 | 0,495-0,505 |
| B rappel | 0,078 | 0,090 | 0,148 | 0,513 |

Sur F, Adam ne sort pas de la chance, quel que soit le reglage : ce n'est pas le taux
d'apprentissage. Sur B, Adam monte avec le lr (0,078 -> 0,148) mais reste 3,5 fois sous le SGD.
L'echec d'Adam sur B n'est donc pas un simple mauvais reglage dans cette plage, mais il n'est pas
demontre non plus qu'aucun reglage n'y arriverait (je n'ai pas teste au-dela de 1e-2, ni un
echauffement, ni un autre momentum).

## 4. Verdict sur l'origine de l'echec de F

- **Tache mal posee : non.** Equilibree, alignee, 15 000 controles justes.
- **Information absente : non.** Sonde non lineaire sur l'etat : 1,000 ; compte des 1 : 1,000.
- **Perdue a la lecture : oui.** Le modele suit la sortie lineaire unique de la cellule et se pose
  sur la reponse constante, qui est le meilleur ajustement lineaire quand la parite n'est pas
  lineairement separable. Une tete non lineaire entrainee conjointement en SGD n'a rien change
  (M4 : 0,505) ; la meme tete entrainee seule sur etat fige, en Adam, atteint 1,000.

Donc l'echec n'est ni dans la cellule, ni dans la representation, ni dans la classe de fonction de
lecture : il est dans **l'optimisation jointe** de la lecture avec le reste du modele. C'est le seul
endroit ou les trois experiences convergent.

## 5. Phrase utilisable pour l'architecture finale

«Sur ces taches, la cellule unique porte l'information jusqu'a l'etat — le compte des bits est
decodable a 100 % — mais l'optimisation jointe d'une lecture lineaire ne l'extrait pas : ajouter
de la largeur, de la recurrence ou Adam ne change rien, alors qu'une petite tete non lineaire
entrainee sur etat fige atteint 1,000. La fusion doit donc decoupler l'entrainement de la lecture
de celui de la recurrence, ou retirer F parite de la metrique de retention : son 0,495 mesure la
frequence de la classe, pas une competence.»

## 6. Ce que je n'ai pas mesure

- Une seule graine pour la sonde et pour Adam ; pas d'intervalle de confiance sur le 1,000 de la
  sonde non lineaire (1 000 exemples de test : 95 % de confiance vaut au moins 0,996).
- Aucune experience ou l'on entraine *seulement* la tete sur etat fige puis on la remet dans le
  modele : c'est la suite logique, et elle n'est pas faite.
- Le balayage Adam s'arrete a 1e-2, sans echauffement ni decroissance : l'echec d'Adam sur B n'est
  pas prouve comme definitif.
- Rien sur les autres taches : le decouplage lecture/recurrence n'est mesure que sur F parite.
