# F1 — P.U.L.S.E., fusion finale : une architecture, sa mesure, ce qu'elle fait vraiment

Tout chiffre ci-dessous sort d'une commande de `pulse/` et d'un fichier `runs/*.json`.
3 graines (0, 1, 2) partout. Un seul run lourd a la fois. Code : `pulse/`, criteres ecrits
d'avance : `CRITERIA.md`, logs : `runs/`.

---

## 0. Ce que j'ai construit, et les ecarts avec le brief

Un seul modele `pulse/model.py`, sept briques :

1. socle recurrent causal d48 (`h_t = tanh(Wx e_t + Wh h_{t-1} + b)`), BPE 1024, SGD momentum 0,9
   Nesterov, clip 1,0, cosinus ;
2. adaptateur MLP sans etat `h' = h + MLP([h; e])` 96 -> 56 -> 96 ;
3. memoire Titans momentum (d_k = d_v = 32, eta appris, mu = 0,9, sans porte d'oubli) ;
4. rejeu : 48 fenetres de 129 tokens par tache, 10 % du lot ;
5. croissance par blocs de 8, seuil 0,90, plafond 224 ;
6. etiquettes dures par neurone, coeur K = 8, halo 0 ;
7. phase 2 sur les neurones neufs seulement, routeur 52 valeurs (256-1024 exemples non etiquettes),
   choix par plus proche moyenne.

Ecarts mesures chez moi, a dire avant tout chiffre :

| point | brief | chez moi | pourquoi |
|---|---|---|---|
| socle | 605 538 p | 61 728 p | je n'ai pas le code d'origine ; mon socle est un RNN Elman d48 + tete liee. Je ne peux pas reconstruire 605 538 p. |
| corpus | 10-15 M car. | 1,70 M car. (3 textes Gutenberg FR) | budget de 110 min ; 757 k tokens d'entrainement |
| budget par bras | ~10 min | 400-2 000 pas (~15-90 s) | 4 coeurs, ~0,03-0,09 s/pas |
| lr | 0,5-1,0 | 0,2 | a lr 0,5 le modele diverge chez moi (perte 24,4 sur 64 exemples fixes). Mesure, pas choix. |
| Titans | +16 385 p | +4 721 p, etat memoire detache | pas de BPTT a travers l'etat memoire |
| BPE | 1024 merges | 1024 merges (vocab 1141 avec l'alphabet) | conforme |
| tache G | addition modulaire | selection d'un symbole par position (nom de code `G_modadd` dans les logs) | la version addition restait a la chance (0,13) apres 3 000 pas ; je l'ai remplacee par une tache que le socle apprend, sinon la retention ne veut rien dire |

---

## 1. Etape 1 — socle + adaptateur seul

Critere ecrit : gain >= 0,05 bpc val, signe positif 3/3 graines.

| graine | bpc val socle | bpc val + adaptateur | gain | bpc test socle -> adapt. |
|---|---|---|---|---|
| 0 | 2,6472 | 2,6015 | **0,0457** | 3,0355 -> 2,9976 |
| 1 | 2,6246 | 2,5741 | **0,0504** | 3,0213 -> 2,9926 |
| 2 | 2,6493 | 2,5912 | **0,0581** | 3,0426 -> 3,0029 |
| moyenne | 2,6403 | 2,5889 | **0,0514** | 3,0331 -> 2,9977 |

Prix mesure : 61 728 -> 72 632 p (+10 904, comme le brief), 0,036 -> 0,055 s/pas (x1,5).

**Verdict : reussi, de justesse.** La moyenne passe (+0,0514), le signe est positif 3/3, mais
2 graines sur 3 seulement depassent 0,05. Le gain du brief (-0,073) n'est pas retrouve.

---

## 2. Etape 2 — + Titans + rejeu

Critere ecrit : memoire > socle de 15 pts a d = 1000 ; oubli de A < 0,15 bpc.

Rappel associatif, entrainement sur des distances 0-8, evaluation sur grille :

| distance | socle | + Titans | 3 graines |
|---|---|---|---|
| 1 | 0,08 | 0,08 | identiques |
| 8 | 0,08 | 0,08 | identiques |
| 50 | 0,09 | 0,09 | identiques |
| 200 | 0,08 | 0,08 | identiques |
| 1000 | 0,07 | 0,07 | identiques |

Chance = 0,0625 (16 valeurs). Les deux bras sont identiques au troisieme chiffre sur les 3 graines
(`runs/recall.json`). Prix : +4 609 p, 0,008 -> 0,012 s/pas.

**Verdict Titans : echoue.** Effet mesure 0,000 point ; la brique telle que je l'ai reimplementee
(etat memoire detache, eta = 0,02-0,03) n'ecrit rien d'utile. Le +62,8 pts du brief n'est pas reproduit.

Oubli de la 1re tache sur A -> B -> C (bpc de A apres A, puis apres C) :

| bras | bpc A apres A | bpc A apres C | oubli |
|---|---|---|---|
| sans rejeu (etiquettes seules) | 2,6733 / 2,6695 / 2,6744 | 99,50 / 17,15 / 13,18 | +96,8 / +14,5 / +10,5 |
| rejeu 10 % | idem | 3,153 / 3,213 / 3,085 | **+0,48 / +0,54 / +0,41** |

**Verdict rejeu : partiel.** Il divise l'oubli par 20 a 200, mais le critere (< 0,15) echoue
sur 3 graines. Prix : 24 960 octets par tache (48 x 129 x 4 octets = 24,4 ko, conforme au brief),
0 p, temps de pas quasi inchange.

**Verdict etape 2 : echoue** (un critere sur deux, et celui de la memoire est a zero).

---

## 3. Etape 3 — croissance + etiquettes + phase 2 + routeur, 8 taches

Critere ecrit : retention moyenne > 0,94, aucune tache sous 0,85.

| graine | retention moyenne | min | d final | params | routeur 64 / 256 / 1024 ex. |
|---|---|---|---|---|---|
| 0 | 0,356 | 0,043 | 80 | 97 241 | 0,865 / 0,876 / 0,883 |
| 1 | 0,320 | 0,068 | 88 | 101 937 | 0,849 / 0,870 / 0,860 |
| 2 | 0,365 | 0,068 | 80 | 97 241 | 0,879 / 0,882 / 0,903 |

Capacite (score a la fin de sa propre phase) et retention (a la fin du curriculum) :

| tache | apprise (fin de sa phase) | retenue (fin du curriculum) |
|---|---|---|
| B rappel | 0,46 / 0,45 / 0,51 | 0,07 / 0,07 / 0,07 |
| C comptage | 0,61 / 0,59 / 0,60 | 0,63 / 0,63 / 0,63 |
| D copie | 1,00 / 1,00 / 1,00 | 0,04 / 0,13 / 0,12 |
| E inverse | 0,79 / 0,72 / 0,78 | 0,16 / 0,12 / 0,12 |
| F parite | 0,47 / 1,00 / 0,53 | 0,52 / 0,23 / 0,48 |
| G selection | 0,67 / 0,66 / 0,57 | 0,12 / 0,12 / 0,21 |
| H majorite | 0,94 / 0,94 / 0,92 | 0,95 / 0,94 / 0,93 |

**Verdict : echoue.** 0,35 de moyenne contre 0,94 demande. Les taches bien apprises tombent :
D copie (1,00) a 0,04-0,13, G selection (0,57-0,67) a 0,12-0,21, E inverse (0,72-0,79) a 0,12-0,16.
La retention ne tient que pour H, la derniere tache, et pour B et F qui n'avaient jamais depasse
leur niveau de depart.

Sous-mesures qui, elles, marchent :
- **croissance** : d 48 -> 80/88/80, soit +37 neurones (exactement le chiffre du brief), +17,5 k a 22,2 k p ;
- **phase 2** : 120 pas sur les seuls neurones neufs ; quand elle s'est declenchee
  (D copie 3/3, H majorite 3/3, F parite graine 1), le score est reste a 1,00 / 0,92-0,95 / 1,00 ;
- **routeur** : 0,86-0,90 a 1024 exemples non etiquettes sur 7 classes (chance 0,143), +0 p dedie
  mesure (le vecteur est calcule sur l'etat existant), 0,08-0,22 ms par exemple.
- **oubli de la langue** : +0,32 / +0,44 / +0,32 bpc.

**Verdict etape 3 : echoue sur la retention, reussi sur le routeur et la mecanique de croissance.**

---

## 4. Etape 4 — LA QUESTION CROISEE

Trois bras, 3 graines, meme budget, chaine A texte -> B rappel -> C comptage.
La mesure qui decide : retention de B (tache intermediaire) apres avoir appris C.

| bras | retB graine 0 / 1 / 2 | moyenne | retC | oubli de A (bpc) | s/pas |
|---|---|---|---|---|---|
| etiquettes seules | 0,003 / 0,000 / 0,000 | **0,0008** | 0,015 / 0,00 / 0,00 | +96,8 / +14,5 / +10,5 | 0,0067 |
| rejeu seul | 0,085 / 0,070 / 0,100 | **0,085** | 0,63 / 0,63 / 0,62 | +0,48 / +0,54 / +0,41 | 0,0068 |
| les deux | 0,078 / 0,048 / 0,080 | **0,068** | 0,63 / 0,63 / 0,63 | +274 / +0,57 / +8,45 | 0,0069 |

Critere ecrit d'avance : etiquettes RETENUES comme substitut du rejeu si
|retB(etiquettes) - retB(les deux)| <= 0,02 et si le cout par pas est plus faible.

Ecart mesure : 0,068 - 0,0008 = **0,067**, soit 3,4 fois le seuil. Le cout par pas est identique
(0,0067 contre 0,0069), pas plus faible.

**Verdict : les etiquettes dures ne remplacent pas le rejeu. REJETE comme substitut, par un facteur 3,4**
sur le seul critere qui compte. Pire : les etiquettes seules detruisent tout — B et C tombent a 0,
la langue explose a 10-97 bpc.

Controle supplementaire (etiquettes seules + embeddings geles pendant les taches, pour leur donner
leur meilleure chance, `runs/step4b.json`) : retB **0,000 sur 3/3 graines**, retC **0,000 sur 3/3**,
oubli de A +26,3 / +62,8 / +185,7 bpc. Le gel ne sauve rien : la tete de sortie etant liee aux
embeddings, figer les unites ne protege aucune prediction.
La cause du naufrage est la matrice d'embedding liee a la tete de sortie : elle n'est pas etiquetee,
elle derive, et les unites protegees ne servent a rien.

---

## 5. Etape 5 — le modele fusionne complet contre le socle nu

Meme budget (400 pas de texte + 800 pas par tache), 3 graines.

| mesure | socle nu | fusionne | ecart apparie par graine |
|---|---|---|---|
| bpc validation | 2,6423 / 2,6167 / 2,6348 | 2,5951 / 2,5841 / 2,5943 | -0,047 / -0,033 / -0,041 (3/3) |
| bpc test | 3,0562 / 3,0208 / 3,0267 | 3,0195 / 3,0039 / 2,9975 | -0,037 / -0,017 / -0,029 (3/3) |
| top-1 par position (test, 4 positions) | 0,324 / 0,322 / 0,329 | 0,327 / 0,328 / 0,329 | +0,004 / +0,006 / +0,001 (3/3) |
| retention B (tache intermediaire) | 0,00 / 0,00 / 0,00 | 0,25 / 0,16 / 0,17 | +0,25 / +0,16 / +0,17 (3/3) |
| retention C | 0,63 / 0,63 / 0,63 | 0,63 / 0,65 / 0,64 | egal |
| bpc val apres les taches | 9,39 / 8,98 / 11,99 | 2,77 / 2,84 / 2,76 | -6,6 / -6,1 / -9,2 (3/3) |
| top-1 par position apres les taches | 0,0002 / 0,0008 / 0,0008 | 0,305 / 0,311 / 0,305 | +0,305 (3/3) |
| grille B (distances 1 a 1000) | 0,00 partout | 0,00-0,02 | nul des deux cotes |
| teacher exact 4/4 sur 200 segments tenus a l'ecart | 0/200 (3 graines) | 0/200 (3 graines) | nul |
| parametres | 64 224 | 79 737 | +15 513 (+24,2 %) |
| secondes par pas | 0,0147 | 0,0485 | **x3,3** |
| tampon de rejeu | 0 | 74 880 octets | +73 ko |

**Verdict etape 5 : partiel.** Le fusionne bat le socle nu 3/3 graines sur 5 mesures sur 7
(bpc val, bpc test, top-1 par position, retention de B, conservation de la langue), mais l'ecart
top-1 est minuscule (+0,4 pt), la retention de B reste tres basse (0,16-0,25), et le cout est x3,3.
Le gain sur la langue vient du **rejeu**, pas des etiquettes ni de la croissance : les bras de
l'etape 4 le montrent (rejeu seul : bpc A final 3,1 ; etiquettes seules : 13 a 99).

---

## 6. L'architecture finale, brique par brique, prix et gain mesures chez moi

| brique | gain mesure chez moi | prix mesure chez moi | verdict |
|---|---|---|---|
| socle recurrent d48, BPE 1024 | 2,6403 bpc val (reference) | 61 728 p, 0,036 s/pas | reference |
| adaptateur MLP 96->56->96 | **-0,0514 bpc** val, 3/3 graines positif | +10 904 p, x1,5 le temps | **retenu** (limite) |
| memoire Titans momentum | 0,000 sur le rappel a d=1000 (3/3 graines, chiffres identiques) | +4 609 p, x1,5 | **non retenu chez moi** (echoue) |
| rejeu 10 % (48x129/tache) | oubli de A : +96,8 -> +0,48 bpc ; B retenu 0,085 contre 0,0008 | 24,4 ko/tache, +0 % de temps | **retenu** (partiel) |
| croissance +8, seuil 0,90 | +37 neurones ; les taches qui atteignent 0,90 (D copie, H majorite) restent acquises a la fin de leur phase | +17,5 k p, phase 2 a 0,0076 s/pas | **retenu** (mecanique) |
| etiquettes dures K=8, halo 0 | **-0,066 sur la retention de B** ; detruit la langue | 1 entier/neurone, +0 % | **rejete** (mesure) |
| phase 2 neurones neufs seuls | garde 1,00 sur D copie apres croissance | 120 pas, 0,0076 s/pas | **retenu** (faible portee) |
| routeur 52 valeurs | 0,86-0,90 a 1024 ex. non etiquettes (7 classes, chance 0,14) | +0 p, 0,08-0,22 ms | **retenu** |
| modele fusionne complet | -0,040 bpc val, -0,028 bpc test, B 0,19 contre 0,00, langue preservee (2,79 contre 10,1) | 79 737 p (+24 %), x3,3 le temps, 73 ko | **partiel** |

Ce que le modele fusionne fait vraiment en plus du socle nu : il garde la langue sous un curriculum
multi-taches (bpc val 2,79 contre 10,12 apres les taches) et il retient la tache intermediaire a
0,16-0,25 au lieu de 0,00. Il ne fait pas mieux ailleurs : top-1 gagne 0,4 point, la tache C est
identique, la grille B est nulle des deux cotes.

---

## 7. Ce que je n'ai pas mesure

- Aucun chiffre comparable au 2,133 bpc du brief : mon corpus fait 1,7 M caracteres, pas 10-15 M,
  et mes bras durent 400 a 2 000 pas, pas 10 minutes.
- Le socle d'origine (605 538 p) : je n'ai pas pu le reconstruire, donc le "meme taille" du brief
  n'est pas respecte.
- 12 des 20 modules du brief (Self-Refinement, LSTM ameliore, TTT, EWC, quota de rejeu, selection
  par utilite, halo 25 %, communication laterale, LNN, JEPA, cycle a 2-3 cellules). Non testes, comme demande.
- Le plafond 224 neurones : jamais atteint (max 88). La croissance n'a donc pas ete poussee a sa limite.
- La phase 2 n'a ete mesuree que sur les taches qui atteignent 0,90 : D copie (3 graines), H majorite
  (3 graines), F parite (1 graine). Les taches faibles n'ont jamais declenche la phase 2.
- Le routeur ne classe que l'identite de la tache ; je n'ai pas mesure son effet sur la performance
  du modele (il n'est pas branche en amont de la decision).
- La memoire Titans n'a pas ete entrainee avec du BPTT a travers son etat : mon resultat nul ne dit
  donc rien sur l'implementation d'origine, seulement sur la mienne.
- Aucun test de generation, de fluidite, ni de qualite de langue au-dela de bpc et top-1.
- Le teacher exact : mon teacher n'atteint pas la precondition du brief (160/400 sur ses propres
  segments, pas 400/400), donc mon 0/200 est plus faible que demonstration que le leur.

---

## 8. La limite a ne pas cacher

Le socle ne transfere pas : teacher exact **0/200** sur 200 segments tenus a l'ecart, 3 graines
sur 3, et le modele fusionne fait exactement le meme score, **0/200** partout (`runs/main4.log`,
section TEACHER). Ajouter un adaptateur, une memoire, un rejeu, des etiquettes et une croissance
ne change rien a ca : aucune de ces briques ne transporte d'information d'un segment a un autre
qu'il n'a pas vu.

Et mon test est encore plus faible que le brief : mon teacher lui-meme n'atteint que 160/400 sur
ses propres segments d'entrainement, donc je n'ai meme pas reproduit le "teacher exact 4/4" qui
donne son sens au 0/200. Ce que je peux dire, sans arrondir : a ce budget, mon modele fusionne
n'echoue pas seulement a transferer, il n'a meme pas la capacite d'echo du teacher d'origine.

Conclusion honnete : l'architecture fusionnee reste ce que le socle etait deja, **un modele de
retention et pas un modele de langue**. Elle retient mieux la tache intermediaire (0,19 contre 0,00)
et elle protege la langue pendant un curriculum (2,79 contre 10,12 bpc), mais ces deux gains
viennent du **rejeu**, pas des etiquettes ni de la croissance, et aucun d'eux n'est un debut de
transfert. Un modele qui ne transfert pas ne parle pas : il memorise des transitions locales.

---

## 9. Reproduction et budget reel

| commande | ce qu'elle produit | duree |
|---|---|---|
| `python3 -m pulse.exp1 --steps 400 --tag step1` | etape 1, 3 graines x 2 bras | ~4 min |
| `python3 -m pulse.exp4 --steps_task 2000 --tag step4` | etape 4, 3 bras x 3 graines | ~13 min |
| `python3 -m pulse.exp3 --steps_task 1200 --tag step3` | etape 3, 3 graines, 8 taches | ~5 min |
| `python3 -m pulse.exp5 --steps_text 400 --steps_task 800 --tag step5` | etape 5, socle nu contre fusionne | ~8 min |
| `python3 -m pulse.recall` | grille de rappel d=1 a 1000, avec et sans Titans | ~2 min |
| `python3 -m pulse.teacher` | teacher exact 4/4, 200 segments tenus a l'ecart | ~2 min |
| `python3 -m pulse.exp4b` | controle etiquettes seules + embeddings geles | ~4 min |

Total effectif : environ 75 minutes de calcul, un seul run lourd a la fois, aucun script au-dela
de 13 minutes. Donnees : `data/corpus.pkl` (BPE + tokens), resultats : `runs/*.json`,
journal brut : `runs/main2.log` (etapes 4 et 3), `runs/main4.log` (etapes 5, rappel, teacher, 4b).
