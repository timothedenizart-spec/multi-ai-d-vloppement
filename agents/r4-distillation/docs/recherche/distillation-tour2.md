# Tour 2 — pousser la seule recette gagnante, et fermer les cinq points ouverts

Agent R4, campagne « apprendre vite avec beaucoup moins », projet pulse-essaim.
Suite de `docs/recherche/distillation.md` (tour 1). Rien du tour 1 n'a ete modifie.
Code et resultats de ce tour : `results/recherche/distillation-tour2/`.

**Calcul utilise : 171 minutes de temps machine** (13/12 23 h 14 → 14/12 02 h 05), 2 coeurs,
1 fil par run, 2 runs en parallele. Total des runs comptabilises dans les fichiers de resultats :
**65 runs, 285 minutes-coeur**, plus ~20 minutes-coeur pour les runs jetes ou tues (professeur
concurrent, tentative a 21 600 pas). Plafond 3 h respecte.

## Verdict par point

| point | verdict | chiffre cle |
|---|---|---|
| 1. cibles precalculees a T = 1, poussees a fond | **reussi, avec une limite de budget** | a nombre de pas egal : -0,087 / -0,063 / -0,045 bpc (3 600 / 7 200 / 10 800 pas). A cout total egal (construction du cache comptee) : rentable a partir d'environ **5 500 pas** d'eleve, soit ~3 min ; perd ~0,05 bpc en dessous |
| 2. taille de l'eleve | **reussi** | eleve 320 k : 2,351 distille contre 2,422 texte seul (**-0,071**). Eleve 109 k : -0,045. Eleve 30 k (tour 1) : +0,207. La distillation paie a partir de ~100 k |
| 3. temperatures avec le KL corrige | **T > 1 n'aide pas (echoue pour le bpc)** | T = 1 / 2 / 4, cibles precalculees, 7 200 pas : 2,434 / 2,568 / 2,699. En direct, 1 800 pas : 2,673 / 2,844 / 2,959. Monotone, sans exception |
| 4. cibles douces melangees au vrai texte | **reussi, gain faible mais monotone** | lambda = 1 : **2,415** contre 2,468 pour le texte seul (**-0,053**) ; lambda = 0,5 : -0,035 ; 0,3 : -0,017 ; 0,1 : -0,001 |
| 5. synthetique a budget constant | **partiel** | a cout total egal : 100 % vrai 2,599 ; 75 % 2,546 ; 50 % 2,562 ; 25 % 2,634. Mais l'ecart vient du nombre de pas, pas de la donnee : a nombre de pas egal, tout est dans 0,02 |

## Controle de derive de la machine

Trois verifications, toutes refaites aujourd'hui avec le code du tour 2 :

| controle | tour 1 | tour 2 | ecart |
|---|---|---|---|
| poids du professeur re-evalues (`evalckpt`) | 2,3194 | **2,3194** | 0,0000 |
| poids de l'eleve `ce_s0` re-evalues | 2,4901 | **2,4901** | 0,0000 |
| eleve texte seul, 5 min, 3 graines | 2,466 +- 0,021 | **2,468 +- 0,001** | +0,002 |

Le resultat ne derive pas. En revanche **le debit de la machine a baisse de 30 %** entre les deux
tours : 77 263 car/s au tour 1 contre 54 040 car/s pour le meme run refait (`ce5`). Les
comparaisons de ce tour sont donc faites **a nombre de pas egal** des que c'est possible, et
toutes les paires « budget egal » tournent dans les memes conditions.

Point de methode : le professeur n'a pas ete reentraine (30 min machine). Le controle porte sur
la re-evaluation exacte de ses poids et sur 3 graines d'eleve reentrainees. Un premier essai de
professeur a 10 min a ete jete : deux processus a 2 fils se disputaient les 2 coeurs et il
tournait 2 fois trop lentement (`teacher_repro_CONCURRENT_discarded.csv`).

## 1. Cibles precalculees a T = 1, poussees a fond

Protocole : l'eleve de 109 312 parametres apprend sur les logits du professeur calcules une
seule fois (`data/teacher_logits.f16.npy`, 160 Mo, 1 M de lignes, contexte 64 caracteres),
perte = KL a T = 1, sans professeur dans la boucle. 3 graines. Comparaison : meme modele, meme
texte, meme nombre de pas, texte seul.

| pas | cibles precalculees (bpc) | texte seul (bpc) | gain |
|---|---|---|---|
| 3 600 | 2,5358 +- 0,0064 | 2,6227 +- 0,0119 | **-0,087** |
| 7 200 | 2,4337 +- 0,0156 | 2,4964 +- 0,0141 | **-0,063** |
| 10 800 | 2,4103 +- 0,0061 | 2,4557 +- 0,0029 | **-0,045** |
| 7 935 (= 5 min de texte seul) | 2,4337 (a 7 200) | 2,4679 +- 0,0013 | **-0,034** |

Le gain decroit avec le nombre de pas : il ne double pas avec le budget, il s'amortit. A
10 800 pas le cache est encore devant de 0,045 bpc, mais la pente est claire.

**Le cache est-il rentable, et a partir de quand ?** La construction coute 69,9 s a 2 fils, soit
**140 secondes-coeur** une fois pour toutes. Un pas d'eleve coute 0,034 s avec le cache et
0,038 s sans : le cache vaut donc **4 112 pas d'eleve**. Comparer a cout total egal revient a
comparer `cache(n)` avec `texte(n + 4 112)` :

| n (pas avec cache) | cache(n) | texte(n + 4 112), interpole | verdict |
|---|---|---|---|
| 3 600 (+ 140 s) | 2,5358 | 2,486 a 7 712 pas | le texte gagne de 0,05 |
| 7 200 (+ 140 s) | 2,4337 | 2,454 a 11 312 pas | **le cache gagne de 0,02** |
| 10 800 (+ 140 s) | 2,4103 | ~2,44 a 14 912 pas | le cache gagne |

**Reponse : le cache devient rentable a partir d'environ 5 500 pas d'eleve (3 min environ),
quand la construction est payee une fois.** En dessous, il coute plus qu'il ne rapporte. Les
valeurs de la colonne « texte » au-dela de 10 800 pas sont interpolees a partir des deux points
mesures, pas mesurees : a lire comme une tendance.

**Et a 8x ? Non mesure, et je le dis.** L'arme a 21 600 pas (2 graines prevues, 15 min par
graine) a ete lancee deux fois et tuee deux fois : d'abord par ma propre coupe de budget, puis
par le redemarrage du runner a 01 h 59. Aucun chiffre n'existe pour ce point
(`p1c21600_s0.csv` est un run interrompu sans poids sauves, il ne contient pas de resultat).
Ce que la courbe mesuree autorise a dire : le gain vaut -0,087 / -0,063 / -0,045 bpc a
3 600 / 7 200 / 10 800 pas, soit une decroissance d'environ 0,02 par doublement. Si la
decroissance continue, a 8x (28 800 pas) le cache serait devant de 0,03 bpc environ et la
courbe serait plate. C'est une extrapolation, pas une mesure.

## 2. Taille de l'eleve

Meme budget (5 min), meme texte, meme recette (cibles precalculees, T = 1, lambda = 1) :

| eleve | params | texte seul | distille | gain | pas (ce / kd) |
|---|---|---|---|---|---|
| petit (tour 1) | 30 228 | 2,738 +- 0,007 | 2,945 +- 0,009 | **+0,207** | 12 241 / 11 022 |
| protocole | 109 312 | 2,4679 +- 0,0013 | 2,4337 +- 0,0156 | **-0,034** | 7 935 / 7 200 |
| gros | 320 320 | 2,4218 +- 0,0133 | 2,3507 +- 0,0195 | **-0,071** | 4 604 / 4 592 |

**Reponse : oui, la distillation aide des que l'eleve a la capacite d'exploiter le signal doux,
et le gain augmente avec la taille** : -0,207 (30 k) -> -0,034 (109 k) -> -0,071 (320 k). A
320 k, l'eleve distille (2,351) fait mieux que l'eleve de 320 k sur texte seul et mieux que
l'eleve de 109 k sur texte seul (2,468). Le 30 k reste le cas ou la distillation degrade : il
n'a pas la capacite de representer la distribution du professeur, qui est plus fine que la
sienne.

## 3. Temperatures, avec le KL corrige (moyenne par jeton)

Le bug `batchmean` du tour 1 est corrige (perte moyennee par jeton, verifie : la perte de
depart est de l'ordre de 2 a 3 nats et non 80).

| T | cibles precalculees, 7 200 pas | en direct, 1 800 pas |
|---|---|---|
| 1 | **2,4337 +- 0,0156** | **2,6726 +- 0,0122** |
| 2 | 2,5676 +- 0,0067 | 2,8436 +- 0,0140 |
| 4 | 2,6989 +- 0,0103 | 2,9594 +- 0,0122 |

**Reponse : non, T > 1 n'aide pas, meme avec le bug corrige.** Le classement est monotone dans
les deux cadres, avec des ecarts larges (0,13 et 0,17 bpc par doublement de T) et des barres
d'erreur dix fois plus petites. Les cibles plus douces demandent plus de pas pour converger.

Une nuance qui compte pour la qualite : les mots reels augmentent avec T. Echantillons a
T = 0,7, mots attestes dans le corpus : 0,79 (T = 1) -> 0,84 (T = 2) -> 0,88 (T = 4), contre
0,80 pour le texte seul. T = 4 ecrit un francais local plus propre tout en etant le pire modele
au bpc. C'est exactement le piege que R5 a signale : bpc et qualite de surface divergent.

## 4. Cibles douces posees sur le vrai texte (lambda)

Perte = lambda x KL(T = 1, cibles precalculees) + (1 - lambda) x entropie croisee sur le vrai
texte. 5 min, 3 graines. La borne basse est le texte seul (lambda = 0).

| lambda | 0 | 0,1 | 0,3 | 0,5 | 1 |
|---|---|---|---|---|---|
| bpc | 2,4679 +- 0,0013 | 2,4667 +- 0,0255 | 2,4512 +- 0,0089 | 2,4332 +- 0,0204 | **2,4147 +- 0,0363** |
| mots reels | 0,798 | 0,793 | 0,779 | 0,795 | 0,797 |
| pas moyens | 7 935 | 7 596 | 9 244 | 8 171 | 10 314 |
| graines | 3 | 3 | 3 | 3 | 2 |

**Reponse : oui, lambda > 0 bat le vrai texte seul, et le meilleur point est lambda = 1**
(2,415 contre 2,468, soit **-0,053 bpc**, 2,1 % de perte en moins). Le gain est monotone a
partir de lambda = 0,3 : 0,1 n'apporte rien (-0,001), 0,3 apporte 0,017, 0,5 apporte 0,035,
1,0 apporte 0,053. Autrement dit : garder un peu de texte dur ne sert a rien ici, c'est le
signal doux seul qui paie.
Reserve a lire avec le chiffre : lambda = 1 n'a que 2 graines (2,440 puis 2,390) et son ecart
type est de 0,036, plus large que le gain de 0,053. Avec 3 graines l'ecart final serait
peut-etre de 0,03 a 0,05, pas 0,053. C'est la seule case du tableau ou la barre d'erreur est
du meme ordre que l'effet.

## 5. Synthetique a budget constant

Cette fois la generation est payee. Cout mesure de la generation : 450 000 caracteres a
2 800-3 350 car/s, soit 150 s sur un coeur. Chaque run de cette serie recoit **2,5 min de
generation + 2,5 min d'apprentissage = 5 min de budget total**, et se compare au texte seul sur
2,5 min. Textes generes : `data/synth_t{0.7,1.0,1.2}.txt` du tour 1 (inchanges).

| part de vrai texte | 25 % | 50 % | 75 % | 100 % (reference) |
|---|---|---|---|---|
| bpc | 2,6343 +- 0,0205 | 2,5620 +- 0,0265 | 2,5462 +- 0,0348 | **2,5993 +- 0,0234** |
| mots reels | 0,767 | 0,779 | 0,752 | 0,718 |
| pas faits en 2,5 min | 4 168 | 5 448 | 5 412 | 4 395 |

Lecture honnete : les trois melanges paraissent meilleurs que le texte seul (jusqu'a -0,053),
mais **ils ont fait 23 % de pas de plus** dans le meme temps (5 412 contre 4 395), pour une
raison de debit que je n'ai pas elucidee. A nombre de pas egal (interpolation de la courbe
texte `p1t`, 3 600 -> 7 200 pas), tout se rejoint : 75 % de vrai = 2,546 contre 2,552 pour le
texte au meme nombre de pas ; 50 % = 2,562 contre 2,556 ; 25 % = 2,634 contre 2,606.

**Reponse : a budget constant, aucune fraction de synthetique ne bat le vrai texte.** 25 % est
clairement pire de 0,03 a 0,04 bpc ; 50 % et 75 % sont dans le bruit. Ce qui resiste, c'est la
qualite de surface : les eleves nourris de synthetique ecrivent plus de mots attestes
(0,75-0,78) que l'eleve sur texte seul (0,72) au meme budget court, alors que leur bpc est egal
ou pire. Le bpc seul aurait fait conclusion inverse sur 75 %.

## Table complete des runs

`results/recherche/distillation-tour2/collect2.txt`, produite par
`.venv/bin/python results/recherche/distillation-tour2/code/collect2.py`. Les bpc a 1 et 3 min
sont dans chaque CSV ligne par ligne.

## Ce qui a echoue

1. **Le professeur reentraine a 10 min** : jete, deux processus a 2 fils se disputaient les
   coeurs (3,25 bpc a 180 s contre 2,93 au tour 1). Aucun chiffre de ce fichier n'est utilise.
   Meme cause a 23 h 22 : deux professeurs lances en parallele, tous les deux a moitie vitesse.
2. **T = 2 et T = 4** : perdent 0,13 a 0,29 bpc a chaque doublement de temperature, dans les
   deux cadres. Ils ne servent qu'a ameliorer la surface (mots reels 0,88 a T = 4).
3. **lambda = 0,1** : aucun effet (-0,001 bpc). Il faut au moins 0,3 pour voir quelque chose.
4. **25 % de synthetique** : pire que le vrai texte de 0,035 bpc a budget egal.
5. **Le 8x** : non mene a son terme. Deux tentatives tuees (coupe de budget, puis redemarrage
   du runner) : aucun chiffre. La courbe mesuree s'arrete a 10 800 pas (3 graines).
6. **lambda = 1 a 3 graines** : 2 graines seulement (la troisieme a ete tuee par le
   redemarrage du runner). C'est la case ou l'ecart type (0,036) est du meme ordre que le gain.

## Recommandation finale (3 lignes, directement utilisable)

1. Precalculez une fois les logits du professeur (70 s, 160 Mo) et apprenez l'eleve sur ces
   cibles seules, a **T = 1** (lambda = 1) : 2,415 contre 2,468 pour le texte seul a 5 min, et
   l'ecart monte a 0,071 bpc si l'eleve fait 300 k parametres.
2. Ne le faites que si l'eleve fait **au moins 100 k parametres** et si l'entrainement dure
   **plus de ~3 min** (le cache coute 4 112 pas d'eleve une fois pour toutes) ; en dessous de
   30 k, la distillation degrade de 0,21 bpc.
3. Gardez **T = 1** : T = 2 ou 4 coutent 0,13 a 0,29 bpc. N'ajoutez du texte synthetique que si
   vous n'avez pas de vrai texte (25 % = -0,035 bpc), et mefiez-vous du bpc : a T = 4 et sur du
   synthetique, la surface s'ameliore pendant que le bpc se degrade.

## Ce qu'il me faudrait pour aller plus loin

1. **Un professeur vraiment plus fort** : 300 min-coeur au lieu de 60. C'est la seule maniere de
   savoir si le plafond de -0,07 bpc vient de l'eleve ou du professeur (il n'est que 0,147 bpc
   devant l'eleve).
2. **Deux coeurs de plus** : la courbe a 8x et la verification des courbes de texte au-dela de
   10 800 pas sont interpolees faute de temps, pas faute d'idee. 40 min machine suffiraient.
3. **Un debit stable** : la machine a perdu 30 % de vitesse entre les deux tours, et les runs de
   synthetique ont tourne 23 % plus vite que leur controle. Un banc qui mesure le debit avant
   chaque paire d'armes supprimerait cette source d'erreur.
