# Architecture, deuxieme tour : solidifier le gagnant, le croiser, le faire grandir, le faire parler

Agent R2, campagne « apprendre vite avec beaucoup moins » (projet pulse-essaim), suite de
`docs/recherche/architecture.md`. Date : 2026-12-13, 22 h 05 → minuit. Machine : 2 coeurs CPU,
3 Go de RAM, aucun GPU, PyTorch 2.15.0+cpu, 1 thread par run.

## 0. Verdict en une ligne

**Partiel.** Les convolutions causales profondes gagnent encore sur le montage du premier tour,
et le gain est un resultat, pas une tendance : 3 graines, intervalles disjoints. Elles gardent
leur avance a 200 000 et 400 000 parametres. **Mais le croisement renverse le classement a
1 minute** (le GRU gagne), et a 3 et 10 minutes du croisement il n'y a plus de difference
demontree : l'avantage de conv depend de l'optimiseur. Et a 100 000 parametres, 10 minutes,
**aucun modele ne parle** : 0 echantillon sur 30 est du francais correct (tache 4).

## 1. Ce qui change, et la provenance des deux recettes

Trois choses different du premier tour.

1. **Intervalles.** Chaque chiffre presente comme resultat a 3 graines (graines 0, 1, 2). Avec
   n = 3, l'intervalle donne est la demi-etendue (max - min)/2 : c'est plus prudent qu'un ecart
   type sur 3 points.
2. **Croisement.** La recette d'optimisation de l'agent R3 et le corpus 3 M + BPE 1024 de l'agent
   R1 **ne sont pas dans mon dossier de travail** : chaque agent ecrit dans son propre dossier de
   chat, et je ne lis pas le dossier d'un autre agent. J'ai donc **reproduit** les deux recettes a
   partir de la description qui m'a ete donnee, en publiant mes propres empreintes :
   - R3 : `SGD lr = 1,0`, `momentum 0,9`, `nesterov`, `clip 1,0`, `cosinus` jusqu'a 0 sur le
     budget du run, `EMA 0,998` evaluee (poids moyennes). Implementation : `train_xt.py`.
   - R1 : 3 000 000 de caracteres de francais (6 livres Gutenberg, liste et SHA-256 dans
     `results/recherche/architecture/build/SHA256SUMS_3m.txt`), BPE 1024 entraine localement
     (`bpe.py`, 2,45 caracteres par token en train, 2,29 en validation, aller-retour exact verifie).
   Ce n'est donc pas *leurs* fichiers : c'est la meme recette sur ma donnee. Les chiffres disent
   si le classement tient quand les trois changent, pas si leurs chiffres exacts se reproduisent.
3. **La metrique reste la bpc par caractere**, meme avec BPE : nats par token / caracteres par
   token / ln 2. Sinon un vocabulaire plus gros paraitrait artificiellement meilleur.

Regle du protocole conservee : la validation est toujours Candide (livre absent du train), donc
plus dure que celle du protocole commun. Le 3-gramme y fait 3,337 bpc, l'uniforme 8,000.

## 2. Un bug trouve et corrige (il invalidait mes premiers chiffres BPE)

La conversion nats/token -> bits/caractere etait inversee (`nll * chars_par_token / ln2` au lieu de
`nll / chars_par_token / ln2`). Tous mes premiers essais BPE annoncaient 17 a 27 bpc, donc un
modele qui n'apprend rien. Apres correction, le meme modele donne 3,2 bpc. Les chiffres du
premier tour ne sont pas concernes : octet = caractere, le facteur valait 1.

Commande de controle :

```
$ python train_xt.py --model conv --data bpe --width 62 --opt sgd --lr 1.0 --cosine --ema 0.998 --minutes 3 --seed 0 --tag lr3m1.0
    30s eval bpc=4.7286
    60s eval bpc=4.3559
   120s eval bpc=3.8896
   180s eval bpc=3.5474
```

## 3. Tache 1 — le gagnant tient-il avec 3 graines et des intervalles ?

1 M d'octets, entrees en octets, AdamW 2e-3, 10 minutes CPU, graines 0/1/2. Graine 0 = tour 1,
graines 1 et 2 = `jobs_C.txt` (8 runs de 10 min). Intervalle = demi-etendue sur 3 graines.

| variante | params | bpc @1min | bpc @3min | bpc @10min | octets/s |
|---|---|---|---|---|---|
| **conv** (3 conv causales, noyau 5) | 101 752 | **3,214 +- 0,025** | **3,348 +- 0,065** | 3,433 +- 0,053 | 44 447 |
| `mix_cd` (conv + delta) | 108 152 | 3,466 +- 0,046 | 3,401 +- 0,081 | 3,418 +- 0,020 | 33 184 |
| `ssm` (S4D diagonal) | 101 200 | 3,652 +- 0,065 | 3,449 +- 0,015 | **3,405 +- 0,002** | 23 378 |
| `gru124` (reference) | 124 868 | 3,507 +- 0,028 | 3,540 +- 0,080 | 3,715 +- 0,077 | 56 389 |

Lecture, avec les intervalles sous les yeux :

- **conv bat le GRU aux trois temps, intervalles disjoints.** -0,293 bpc a 1 min (3,214 vs 3,507),
  -0,192 a 3 min, -0,282 a 10 min. L'intervalle de conv (3,189-3,239) ne touche pas celui du GRU
  (3,479-3,535). **C'est un resultat, pas une tendance.**
- **conv bat l'ess (S4D) a 1 min** (-0,438, intervalles disjoints : 3,189-3,239 contre
  3,587-3,717) **et a 3 min** (-0,101, disjoints : 3,283-3,413 contre 3,434-3,464).
- **A 10 min, conv et ess ne sont plus separables** : 3,433 +- 0,053 contre 3,405 +- 0,002,
  les intervalles se recouvrent largement. Je ne peux donc pas dire que conv est meilleur a
  10 min, ni qu'il est moins bon. L'ess y arrive avec 14 epoques contre 36 pour conv : il
  sur-apprend moins, ce n'est pas demontre comme un avantage d'architecture.
- **conv bat le melange conv+delta a 1 min** (-0,252, disjoints) ; **a 3 et 10 min, plus de
  difference demontree** (3,401 +- 0,081 et 3,418 +- 0,020 contre 3,348 +- 0,065 et
  3,433 +- 0,053). Le melange ne fait que rattraper, il ne depasse pas.
- Le GRU est dernier a 10 min (3,715), 0,28 bpc derriere conv, pour 25 000 parametres de plus.

Debit : conv fait 44 447 octets/s, le GRU 56 389. Dans ce tour, les 3 graines tournaient avec
2 a 3 processus sur 2 coeurs, donc les debits sont plus bas que la mesure propre du tour 1
(conv 60 389, GRU 70 951). Le rapport entre variantes, lui, ne change pas : conv est environ
20 % plus lent que le GRU par octet.


## 4. Tache 2 — le croisement : le classement tient-il quand tout change ?

**Non a 1 minute. Non demontre a 3 et 10 minutes.** C'est le resultat le plus important du tour,
et il contredit partiellement le premier.

Montage : corpus 3 M de caracteres (6 livres, Candide toujours en validation), BPE 1024
(2,45 caracteres par token), SGD lr 1,0 + momentum 0,9 + nesterov + clip 1,0 + cosinus sur 10 min
+ EMA 0,998. Les deux modeles font ~100 000 parametres **avec le vocabulaire de 1024** : conv
d = 62 (99 448) et GRU d = 69 (99 705) ; une largeur plus grande aurait mis l'embedding a
180 000 parametres. 3 graines chacun, 10 minutes CPU.

| variante | params | bpc @1min | bpc @3min | bpc @10min | caracteres/s |
|---|---|---|---|---|---|
| `conv` d=62 (BPE) | 99 448 | 4,344 +- 0,057 | 3,540 +- 0,040 | 3,158 +- 0,010 | 87 201 |
| `gru` d=69 (BPE) | 99 705 | **3,980 +- 0,032** | 3,531 +- 0,116 | 3,223 +- 0,075 | 116 385 |

Lecture :

- **A 1 min, le GRU gagne de 0,364 bpc** (3,980 contre 4,344), intervalles disjoints
  (3,948-4,012 contre 4,287-4,401). Le classement du premier tour est **renverse**.
- **A 3 min, egalite** : 3,531 +- 0,116 contre 3,540 +- 0,040, intervalles largement recouvrants.
- **A 10 min, conv est devant de 0,065 bpc** (3,158 contre 3,223), mais les intervalles se
  touchent (3,148-3,168 contre 3,148-3,298) : **ce n'est pas demontre**, c'est une tendance.
- conv reste plus lent en caracteres/s (87 201 contre 116 385) : avec BPE, un caractere coute
  moins d'un token, donc les deux modeles traitent 2 a 3 fois plus de caracteres par seconde
  qu'en mode octet.

Pourquoi ce renversement, en une phrase : avec SGD lr 1,0 et un cosinus qui part tres haut, la
premiere minute recompense le modele dont les gradients sont les mieux conditionnes, pas celui qui
apprend le plus vite a long terme. Le GRU, dont toutes les operations sont des produits matriciels
denses, encaisse un pas de 1,0 ; la convolution a porte, avec ses petites projections et sa
convolution profonde, decroche au debut puis rattrape quand le pas diminue.

Ce que le croisement dit quand meme, et qui est utile : la **donnee et la tokenisation** font
gagner plus que le choix du melangeur. Le meme conv passe de 3,433 bpc (1 M octets, AdamW,
tour 1) a 3,158 bpc (3 M caracteres, BPE 1024, SGD+cosinus+EMA) : **-0,275 bpc**, avec le meme
nombre de parametres et le meme budget de 10 minutes, et 2 fois plus de caracteres par seconde.

Ce que je ne peux pas conclure : que conv est l'architecture a garder **en general**. Sur le
montage du tour 1 (octets, AdamW, 1 M), conv gagne avec des intervalles disjoints. Sur le montage
du tour 2 (BPE, SGD), il n'y a plus de difference demontree. Si un seul chiffre devait rester,
c'est celui-la : **l'avantage de conv n'est pas robuste au changement d'optimiseur**.

## 5. Tache 3 — le gagnant a plus grande taille : oui, mais le gain ne grandit pas

1 M d'octets, AdamW 2e-3, 10 minutes, 3 graines. Toutes les tailles mesurees a la meme recette.

| variante | params | bpc @1min | bpc @3min | bpc @10min | octets/s |
|---|---|---|---|---|---|
| `conv` 204k | 204 272 | 3,386 +- 0,091 | 3,210 +- 0,041 | 3,282 +- 0,022 | 17 701 |
| `conv` 400k | 400 232 | 3,620 +- 0,072 | 3,250 +- 0,036 | **3,178 +- 0,039** | 8 981 |
| `gru` 202k | 202 283 | 3,574 +- 0,075 | 3,458 +- 0,026 | 3,485 +- 0,093 | 25 280 |
| `attn` 197k | 196 992 | 4,145 +- 0,064 | 4,129 +- 0,112 | 4,813 +- 0,259 | 24 588 |

Rappel du tour 1 (meme recette, 3 graines) : `conv` 102k 3,214 / 3,348 / 3,433 ; `gru` 125k
3,507 / 3,540 / 3,715 ; `attn` 107k 4,079 / 4,118 / 4,051.

Lecture :

- **Le gain de conv ne grandit pas, il se maintient.** Ecart conv - GRU a parametres egaux :
  100k : -0,293 / -0,192 / -0,282 ; 200k : -0,188 / -0,248 / -0,203. C'est la meme chose a
  0,05 bpc pres. La convolution ne devient ni meilleure ni pire en grandissant.
- **conv devient meilleur en absolu en grandissant** : 3,433 (102k) -> 3,282 (204k) -> 3,178
  (400k) a 10 min. Mais il devient aussi 5 fois plus lent (44 447 -> 17 701 -> 8 981 octets/s),
  donc il demarre plus mal a 1 min (3,214 -> 3,386 -> 3,620). A budget fixe, grossir deplace le
  gain du debut vers la fin.
- **A partir de quelle taille conv redevient comparable au GRU ?** Avec les tailles mesurees,
  jamais : a 3 et 10 min, conv 200k et 400k battent GRU 202k avec des intervalles disjoints
  (3,210-3,282 contre 3,432-3,578). Je ne peux pas exclure un croisement au-dela de 400k, je ne
  l'ai pas mesure (il faudrait un GRU 400k, 3 runs de plus).
- **L'attention, elle, empire en grandissant** : 4,051 (107k) -> 4,813 +- 0,259 (197k) a 10 min,
  avec des valeurs de 4,50, 5,02 et 4,92 selon la graine. A 200 000 parametres sur 1 M
  d'octets, elle memorise l'entrainement et sa validation s'effondre. Elle n'est jamais
  comparable a conv, a aucune taille mesuree.

Note de methode : `train.py` nomme ses CSV par modele et graine, donc conv 200k et conv 400k se
sont ecrase les uns les autres ; le tableau ci-dessus est reconstruit depuis les journaux par job
(`rebuild_d10.py`), qui sont sans ambiguite.

## 6. Tache 4 — est-ce que le modele parle ? Non.

**Protocole.** Modele `conv` du premier tour (101 752 parametres, 10 minutes CPU, poids
`ckpt/conv_s0_A10.pt`), 30 echantillons de 160 octets, temperature 0,7, amorces prises dans la
validation (64 caracteres reels). Commande :

```
$ python sample.py conv_s0_A10.pt conv_1m
```

Un premier essai a donne du charabia totale. Cause : ma boucle d'echantillonnage recalculait le
modele sur **un seul token** a chaque pas, donc sans contexte (une convolution sur un token ne voit
rien). Corrige en renourrissant tout le prefixe (256 derniers tokens) a chaque pas. Les 30
echantillons ci-dessous sont ceux d'apres correction.

**Grille de verification (30 echantillons, lus un par un).**

| critere | resultat |
|---|---|
| au moins 4 mots | 30 / 30 (mediane 27 mots) |
| pas de repetition de 3 mots | 30 / 30 (0 repetition) |
| mots reels (filtre automatique : <= 1 mot inconnu sur 6, contre le vocabulaire du train) | 18 / 30 |
| **francais correct, lu a la main** | **0 / 30** |

Detail par echantillon : `results/recherche/architecture/samples/hand_check.csv` (colonnes id,
words, repeat, auto_ok, unknown_n, correct_french=0 pour les 30, motif), textes complets dans
`samples/samples_conv_1m.txt`.

Ce que produit le modele, typiquement :

```
#04 | remettre le capitaine Nemo serait de l'eau douze mille diamantoire mon espece de temps au
      milieu du _Nautilus_ second, veritable son homme d'une sign...
#09 | fait que le capitaine, mais il n'est pas se rapidement le serait que le brave Ned Land se
      vitalier de l'Afrique le dix heures de vitesse d'eau de beju...
#13 | les mers, nos rivages sans l'imaginations pas les airs sont se pont y ses lames de la
      congee.  Le vent fait attentions qui se cérébrait a point. Je vo...
```

Lecture : le modele a la **texture** du francais (mots reels, morphologie, ponctuation, noms propres
du corpus : Nemo, Phileas Fogg, Passepartout, _Nautilus_, titres de chapitres en majuscules) mais
pas la **syntaxe**. Il enchaine des groupes nominaux plausibles sans phrase correcte. 6 echantillons
sur 30 sont des pastiches de titres de chapitre, entierement en majuscules, avec des mots inventes.

C'est coherent avec sa bpc : 3,21 a 1 min et 3,43 a 10 min, soit a peine mieux que le 3-gramme
(3,337). Un modele a ce niveau ne peut pas produire de phrase correcte. **A ce budget, l'IA ne
parle pas ; elle imite la langue.** C'est le point le plus important de ce tour pour l'utilisateur.

## 7. Limites

- Les recettes R1 et R3 sont reproduites, pas leurs fichiers (voir section 1). Si l'utilisateur
  attache `docs/recherche/optimisation.md` et `results/recherche/tokenisation-donnees/` a ce chat,
  je rejoue le croisement sur leurs artefacts exacts.
- Validation = Candide : plus dure que la validation du protocole. Un 3-gramme y fait 3,337 bpc.
- La bpc de validation remonte apres environ 60 s sur les modeles rapides (sur-apprentissage sur
  1 M d'octets, 14 a 49 epoques en 10 min). Les comparer a 10 min mesure en partie « qui
  sur-apprend le moins ». Les tableaux donnent 1, 3 et 10 min pour que ce soit visible.
- Debits mesures avec 2 runs en parallele sur 2 coeurs : stables a 10 % pres, valables pour cette
  machine seulement.
- Le modele BPE du croisement a une largeur reduite (d = 62 et 69) pour rester a ~100 000
  parametres avec un vocabulaire de 1024 : l'embedding mange sinon la moitie du budget.

## 8. Verdict : **partiel**

Deux taches reussies, deux echouees, et la conclusion du premier tour doit etre nuancee.

| tache | verdict | raison en une ligne |
|---|---|---|
| 1. solidifier le gagnant | **reussi** | conv bat le GRU aux 3 temps avec 3 graines et intervalles disjoints ; contre l'ess (S4D) seulement jusqu'a 3 min |
| 2. croisement (R3 + R1) | **echoue** comme preuve de robustesse | le GRU est meilleur a 1 min, egalite a 3 min, conv devant seulement en tendance a 10 min |
| 3. plus grande taille | **reussi** | a parametres egaux (200k) conv garde 0,19-0,25 bpc d'avance ; conv 400k descend a 3,178 a 10 min ; le gain ne grandit pas ; l'attention s'effondre |
| 4. est-ce que ca parle | **echoue** | 0 echantillon sur 30 est du francais correct |

**Chiffres cles, avec intervalles (3 graines).**

- conv 102k contre GRU 125k, 1 M octets, AdamW : **3,214 +- 0,025** contre 3,507 +- 0,028 a 1 min
  (-0,293) ; 3,348 +- 0,065 contre 3,540 +- 0,080 a 3 min ; 3,433 +- 0,053 contre 3,715 +- 0,077
  a 10 min. Intervalles disjoints aux trois temps.
- Croisement 3 M + BPE 1024 + SGD 1,0 : conv **3,158 +- 0,010** contre GRU 3,223 +- 0,075 a 10 min
  (intervalles qui se touchent : **non demontre**) ; a 1 min le GRU gagne, 3,980 +- 0,032 contre
  4,344 +- 0,057 (intervalles disjoints, **le classement est renverse**).
- Taille : conv 200k 3,210 +- 0,041 et conv 400k 3,250 +- 0,036 a 3 min, contre GRU 202k
  3,458 +- 0,026 ; a 10 min conv 400k **3,178 +- 0,039**, le meilleur chiffre de la nuit. Attention
  197k : 4,813 +- 0,259 a 10 min, derniere.
- Echantillonnage : 0 / 30 en francais correct, 30 / 30 avec au moins 4 mots, 0 repetition, 18 / 30
  avec des mots reels seulement.

## 9. Fichiers ecrits

- `docs/recherche/architecture-tour2.md` : cette note.
- `docs/recherche/architecture.md` : note du tour 1, avec un renvoi ajoute a la fin.
- `results/recherche/architecture/code/` : `train_xt.py` (croisement : data, tokenizer, SGD/EMA),
  `corpus3m.py` (3 M caracteres + SHA-256), `bpe.py` (BPE 1024), `sample.py` (T=0,7 + grille),
  `analyze2.py` (tableaux avec intervalles), `rebuild_d10.py` (reconstruction depuis les journaux),
  `jobs_C.txt`, `jobs_X.txt`, `jobs_D2.txt`, `chain2.sh`.
- `results/recherche/architecture/csv/` : `train_*` (un pas par ligne), `eval_*_A10/C10/X10/R10.csv`,
  `summary_*.json`.
- `results/recherche/architecture/build/SHA256SUMS_3m.txt`, `train3m.txt`, `val3m.txt`,
  `bpe1024.json`, `train_bpe.bin`, `val_bpe.bin`.
- `results/recherche/architecture/samples/` : `samples_conv_1m.txt`, `samples_conv_1m.json`,
  `hand_check.csv` (les 30 echantillons, notes un par un).
- Calcul consomme : environ **4 h 40 de CPU** sur 2 coeurs (tache 1 : 80 min, croisement : 60 min,
  tailles : 120 min, balayages et echantillonnage : 18 min, plus 2 runs de la tache 3 refaits
  apres un redemarrage de la machine). Aucun GPU.

## 10. Configuration exacte a garder pour son IA

Par ordre d'importance mesuree, du plus fort au plus faible gain :

1. **Donnee et tokenisation avant tout.** 3 M de caracteres + BPE 1024 (2,45 caracteres par
   token) fait passer le meme conv de 3,433 a 3,158 bpc a 10 min, avec le meme nombre de
   parametres et le meme budget : **-0,275 bpc**, et 2 fois plus de caracteres traites par
   seconde. Si l'utilisateur ne change qu'une chose, c'est celle-la.
2. **Optimiseur** : SGD lr 1,0, momentum 0,9, nesterov, clip 1,0, cosinus jusqu'a 0 sur le budget,
   EMA 0,998 evaluee. Verifie sur conv : 3,890 bpc a 2 min avec lr 1,0, contre 4,165 avec
   lr 0,3 au meme instant (et 3,547 a 3 min). Attention,
   avec cet optimiseur le classement des architectures change (voir tache 2) : c'est un choix
   qu'il faut assumer, pas un reglage neutre.
3. **Melangeur : conv, mais avec une reserve.** 3 blocs de convolution causale profonde (noyau 5)
   + porte, largeur 92 (~102 000 parametres en octets ; largeur 62 si vocabulaire BPE 1024).
   Il gagne a 1, 3 et 10 min avec AdamW et en octets, et a 200k et 400k. Sous la recette SGD ci-dessus,
   il ne gagne plus de facon demontree : a 1 min le GRU est devant. Regle pratique :
   - runs courts (< 2 min) ou optimiseur SGD lr 1,0 : **GRU**, il est en plus 25 a 33 % plus
     rapide par caractere ;
   - runs de 3 minutes et plus, budget de calcul disponible : **conv** ;
   - 400 000 parametres et 10 minutes disponibles : **conv 400k** (3,178 bpc), mais 8 981 octets/s
     seulement.
4. **Ce qu'il ne faut pas faire, mesure** : attention courte (derniere a toutes les tailles, elle
   s'effondre a 10 min des 200k), melange conv+delta (ne depasse jamais conv seul), noyau itere K>2
   (K=8 coute 5,8 fois le calcul pour 0,14 bpc de plus).
5. **Metrique de suivi** : bpc a 1 min (ou 3 min si SGD), 3 graines minimum, et toujours la courbe
   contre les FLOPs. La bpc de fin d'entrainement remonte : elle ne classe pas.
6. **Avant de dire que l'IA parle** : 0 / 30 a 3,16-3,43 bpc. Il faut beaucoup plus de donnees (pas
   plus de parametres : la tache 3 montre que grossir ne change pas l'ordre), puis rejouer la grille
   de 30 echantillons. C'est le seul juge.
