# ESSAIM S1 — angle DONNÉES

Campagne « essaim P.U.L.S.E. — apprendre à parler ». Agent **S1 (données)**.
Date : 14 décembre 2026. Un run lourd à la fois.

Hypothèse testée : le corpus court actuel (phrases de 5 à 12 mots, coupées) est
la cause des 0/30 suites de 4 jetons exactes et de la grille B à 0,5/30. La
donnée, et non la taille du modèle ni l'objectif, limite le modèle.

---

## Fait

- Corpus « phrases entières » construit depuis 27 livres Gutenberg français : 11,32 M caractères en train (11,72 M au total), 103 809 phrases, 19,82 mots par phrase en moyenne, 100 % de phrases complètes, sans doublon ni coupe de mot.
- Témoin court construit avec le même texte, recoupé en fenêtres de 5 à 12 mots : la comparaison isole la découpe, pas le vocabulaire.
- Harnais BPE 1024 + GRU d=160 (318 400 paramètres) entraîné en 2 800 pas sur 2 graines, un run lourd à la fois.
- Critère de décision écrit avant les runs : retenue si top-1 > 30 % ou ≥ 2/30 suites de 4 jetons exactes ; rejet si top-1 < 26 % et 4 jetons exacts à 0 ; sinon partiel.
- 4 runs terminés (2 corpus × 2 graines), grille B recomptée à la main sur 120 échantillons.

## Chiffres (test, moyenne des 2 graines)

| mesure | corpus long | corpus court témoin |
|---|---|---|
| top-1 | 32,92 % | 32,37 % |
| top-5 | 54,43 % | 54,74 % |
| bpc test | 4,617 | 4,659 |
| échantillons avec ≥ 1 suite de 4 jetons exacte | 4,5 / 30 | 1,5 / 30 |
| grille B v1 | 5,0 / 30 | 0 / 30 |
| grille B recomptée à la main | 0 / 30 | 0 / 30 |
| mots générés au vocabulaire du train | 91,6 % | 92,5 % |

Verdict : **partiel**. Le critère écrit est rempli (top-1 32,92 % > 30 %), mais le témoin court fait aussi bien et les deux corpus restent à 0/30 phrases correctes à la main.

## Reste à faire

- Refournir le dépôt `pulse-essaim` d'origine pour rejouer le run d48 de référence, les 205 tests et comparer au corpus court d'origine.
- Lancer l'expérience proposée : corpus « phrases complètes de 5 à 12 mots », même modèle, même budget, 2 graines.
- Durcir la règle B avec un contrôle grammatical : la v1 accepte 5/30 échantillons de charabia.

---

## 0. État de départ (donné, non refait)

| mesure | valeur annoncée |
|---|---|
| top-1 à 2 800 pas (corpus court) | 24,97 % |
| top-1 à 5 500 pas (corpus court) | 26,86 % |
| suites de 4 jetons exactes | 0 / 30 |
| grille B | 0,5 / 30 |
| piste objectif 4 jetons | rejetée (−1,36 pt) |
| piste données courtes | rejetée (top-1 17,2 %) |
| 205 tests | passent |

**Limite de départ, à lire avant les chiffres.** Le dépôt `pulse-essaim` n'est
pas présent dans cet espace de travail : aucun fichier, aucun test, aucun run
d48, aucun résultat E9, aucun corpus court d'origine. Je n'ai donc pas pu
réutiliser le modèle de la pièce 11, ni recompter les 205 tests (ils n'existent
pas ici : je n'ai rien cassé, mais je n'ai rien vérifié non plus). J'ai
reconstruit un harnais comparable et documenté (§2). Tous les chiffres de ce
document viennent de commandes exécutées ici ; ceux du tableau ci-dessus
viennent de l'énoncé et servent seulement de point d'ancrage.

---

## 1. Corpus « phrases entières »

### 1.1 Sources

Fichiers texte du Projet Gutenberg, domaine public, français littéraire du
XIXᵉ et du début du XXᵉ siècle. 27 livres, téléchargés une fois et gardés hors
ligne dans `data/raw/` (non versionné). Le détail par livre — identifiant
Gutenberg, auteur, œuvre, caractères, phrases, doublons retirés — est dans
`mesures/s1_corpus_stats.csv` (lignes `corpus=livre`).

Séparation **par livre**, donc aucune fuite entre parties :

- **train** : Hugo (Les Misérables I–V, Notre-Dame de Paris), Zola (Germinal,
  L'Assommoir, Nana, Au bonheur des dames), Dumas (Monte-Cristo I, Les trois
  mousquetaires), Verne (Vingt mille lieues, Le tour du monde, Voyage au centre
  de la Terre, Michel Strogoff, De la terre à la lune), Stendhal (Le rouge et
  le noir), Flaubert (Madame Bovary), Proust (Du côté de chez Swann),
  Maupassant (Œuvres complètes vol. 1 et 2, Boule de Suif, Le Horla)
- **validation** : Voltaire, *Candide*
- **test** : Maurice Leblanc, *Arsène Lupin, gentleman-cambrioleur*

### 1.2 Règles de construction (`code/build_corpus_long_fr.py`)

1. en-tête et pied de page Gutenberg retirés ;
2. bruit éditorial retiré : sommaires, titres en capitales, numéros de page,
   appels de note `[1]`, marques d'italique, lignes de crédits ;
3. mots coupés par un tiret en fin de ligne recollés (`quel-\nque` → `quelque`) ;
4. découpage en phrases sur `. ! ? …` suivi d'une majuscule, avec protection des
   abréviations (`M.`, `Mme.`, `etc.`) et des numéros de roi (`Louis XIV.`) ;
5. une phrase est gardée si : 4 à 60 mots, commence par une majuscule (ou un
   guillemet), finit par `. ! ? …`, sans caractère de balisage, moins de 20 % de
   chiffres — donc jamais de coupe au milieu d'un mot ni d'une phrase ;
6. dédoublonnage exact et sur la forme normalisée (minuscules, espaces) ;
7. corpus **court témoin** (`data/corpus/s1_short/`) : exactement le même texte,
   regroupé en fenêtres aléatoires de 5 à 12 mots **sans respecter les fins de
   phrase** (graine 20240614). C'est ma reconstruction du corpus court décrit
   dans l'énoncé : le vrai corpus court n'étant pas disponible, ce témoin isole
   la découpe et **pas** la pauvreté du vocabulaire (les deux corpus ont les
   mêmes mots, 60 564 types).

Commande : `python3 code/build_corpus_long_fr.py`

### 1.3 Statistiques mesurées (partie 2 de la demande)

Source : `mesures/s1_corpus_stats.csv`, colonnes `corpus=s1_long` et
`corpus=s1_short`, partie `total` / `train`.

| mesure | corpus long | corpus court témoin |
|---|---|---|
| caractères (train) | **11 321 022** | 11 198 954 |
| caractères (total) | 11 716 844 | 11 590 725 |
| lignes (train) | 103 809 | 225 862 |
| mots par ligne, moyenne (train) | **19,82** | 9,11 |
| mots par ligne, min / max (train) | 4 / 60 | 5 / 12 |
| part de phrases complètes (train) | **1,000** | 0,005 |
| part de lignes finissant par une ponctuation (train) | **1,000** | 0,059 |
| types (train) | 60 564 | 60 564 |
| type/token ratio (train) | 0,0294 | 0,0294 |
| lignes (test) | 2 549 | 4 558 |
| caractères (test) | 230 715 | 228 706 |
| mots par ligne (test) | 16,44 | 9,19 |
| part de phrases complètes (test) | 1,000 | 0,008 |

Lecture : le corpus long remplit l'objectif de 10 à 15 M caractères (11,3 M en
train, 11,7 M au total). Il double la longueur moyenne de ligne (19,8 mots contre
9,1), porte la part de phrases complètes de 0,5 % à 100 % et la part de lignes
ponctuées de 5,9 % à 100 %. Le vocabulaire ne change pas : la comparaison isole
la découpe, pas la richesse lexicale. La comparaison avec le corpus court
d'origine (longueur, vocabulaire réels) n'a pas pu être faite : ce corpus n'est
pas dans l'espace de travail.

---

## 2. Protocole d'entraînement

Même modèle pour les deux corpus, un seul facteur change : la découpe du texte.

- tokenizer BPE 1024 appris sur la partie train du corpus concerné, byte-level
  (aucun jeton inconnu possible) ;
- GRU causal 1 couche, embedding `d = 160`, tête de sortie liée à l'embedding →
  **318 400 paramètres** (ordre de grandeur de la référence « 300k ») ;
- AdamW, lr 3e-3, cosinus jusqu'à 3e-4, warmup 200 pas, weight decay 0,01,
  clipping 1,0 ;
- batch 64 × 128 jetons = 8 192 jetons par pas, flux de jetons continu ;
- **2 800 pas**, plafond **900 s**, arrêt au premier des deux ;
- 2 graines, 1234 et 5678.

Le débit mesuré est de 0,11 à 0,15 s/pas (`train_lm.py --bench-steps 20`),
donc les 2 800 pas tiennent en 363–389 s : le plafond de 900 s n'a jamais été
atteint, les deux corpus ont bien reçu le même budget de pas et de jetons
(22,9 M jetons vus, 4,9 époques du train).

Commande d'un run (répétée 4 fois, jamais en parallèle) :

```
.venv/bin/python code/train_lm.py --corpus data/corpus/s1_long \
    --seed 1234 --steps 2800 --time-budget 900 --d 160 --batch 64 --seq 128 \
    --tag s1_long_s1234
```

## 3. Critère de décision — écrit AVANT les runs

Écrit le 14/12/2026 avant toute exécution d'entraînement.

- **Donnée longue retenue** si, sur la moyenne des 2 graines :
  - top-1 (test) **> 30 %**, ou
  - au moins **2 échantillons sur 30** donnent une suite de 4 jetons exacte en
    génération forcée.
- **Donnée seule rejetée** si, sur la moyenne des 2 graines :
  - top-1 (test) **< 26 %**, et
  - 4 jetons exacts à **0** (aucun échantillon sur 30).
- Entre les deux : **partiel**.

« Suite de 4 jetons exacte » = 4 prédictions greedy consécutives justes, en
génération forcée (le contexte reste la phrase réelle), sur 30 phrases de test
tirées au hasard (graine du run + 11).

Grille B, règle automatique **v1** (écrite avant les runs) : majuscule initiale
et ponctuation finale, 4 à 20 mots, tous les mots au vocabulaire du train, aucun
mot répété 3 fois, aucun segment de 5 mots copié du train, au moins un verbe
conjugué connu. Elle ne teste pas la grammaire ; c'est pourquoi la demande
impose un **recomptage à la main** (§4.3).

---

## 4. Résultats

### 4.1 Les quatre runs (`mesures/s1_results.csv`)

| run | corpus | graine | pas | secondes | bpc val | bpc test | top-1 val | top-1 test | top-5 test | 4-jetons exacts (positions) | échantillons avec une suite de 4 | grille B v1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_long_s1234 | long | 1234 | 2800 | 367,7 | 5,012 | 4,610 | 27,41 % | **32,98 %** | 54,49 % | 0,968 % | 6/30 | 5/30 |
| s1_long_s5678 | long | 5678 | 2800 | 389,2 | 4,972 | 4,625 | 27,39 % | **32,86 %** | 54,36 % | 1,022 % | 3/30 | 5/30 |
| s1_short_s1234 | court | 1234 | 2800 | 377,4 | 4,915 | 4,649 | 28,98 % | 32,42 % | 54,81 % | 0,882 % | 0/30 | 0/30 |
| s1_short_s5678 | court | 5678 | 2800 | 363,4 | 4,927 | 4,669 | 28,72 % | 32,31 % | 54,68 % | 0,896 % | 3/30 | 0/30 |

### 4.2 Moyennes des 2 graines, face à la référence

| mesure (test) | corpus long | corpus court (témoin) | écart | référence annoncée |
|---|---|---|---|---|
| top-1 | **32,92 %** | 32,37 % | +0,55 pt | 24,97 % (2 800 pas) / 26,86 % (5 500 pas) |
| top-5 | 54,43 % | 54,74 % | −0,32 pt | non annoncé |
| bpc test | 4,617 | 4,659 | −0,042 | non annoncé |
| bpc val | 4,992 | 4,921 | +0,071 | non annoncé |
| top-1 val | 27,40 % | 28,85 % | −1,45 pt | non annoncé |
| 4-jetons exacts (part des positions) | 0,995 % | 0,889 % | +0,106 pt | 0 (0/30) |
| échantillons avec ≥ 1 suite de 4 exacte | 4,5 / 30 | 1,5 / 30 | +3,0 | 0 / 30 |
| grille B, règle v1 | 5,0 / 30 | 0 / 30 | +5 | 0,5 / 30 |
| grille B, recomptée à la main | **0 / 30** | **0 / 30** | 0 | 0,5 / 30 |
| mots générés présents au vocabulaire du train | 91,6 % | 92,5 % | −0,9 pt | non annoncé |

Les 4-jetons et la grille B sont comptés dans les jetons BPE de **chaque**
corpus ; les deux tokenizers diffèrent, donc ces deux lignes se comparent mal
en absolu entre long et court. Le top-1 et le bpc, eux, sont comparables (même
formule, même texte).

### 4.3 Grille B recomptée à la main (`mesures/s1_grid_b_manual.csv`)

J'ai lu les 120 échantillons (4 runs × 30). Les 10 échantillons que la règle v1
accepte sont tous incorrects en français :

| run | B v1 (auto) | B manuel | exemple accepté par v1 | pourquoi c'est faux |
|---|---|---|---|---|
| s1_long_s1234 | 5/30 | 0/30 | « Il avait été trembler. » | temps composé impossible |
| s1_long_s1234 | 5/30 | 0/30 | « Il lui semblait l'interroge. » | « l'interroger » attendu |
| s1_long_s1234 | 5/30 | 0/30 | « Arrivé, elle avait fait d'aller. » | « fait d'aller » n'est pas français |
| s1_long_s5678 | 5/30 | 0/30 | « C'était un grande. » | accord du déterminant (une grande) |
| s1_long_s5678 | 5/30 | 0/30 | « Julien avait bien virgule. » | nom au lieu d'un participe |
| s1_short_s1234 | 0/30 | 0/30 | — | tous des fragments |
| s1_short_s5678 | 0/30 | 0/30 | — | tous des fragments |

Le corpus court produit des fragments sans début ni fin (« respect, elle sait,
elle n'y avait pas », « de le télégerie, et je sentais à »). Le corpus long
produit des phrases qui ont la forme d'une phrase mais pas la grammaire :
« Il y a des yeux du moins huit celle-ci, il aurait pu se passer. » Un
échantillon mélange même le français et l'anglais : « Sherem, only would
dilight uting walked all thely ».

**Conséquence méthodologique** : une grille automatique qui ne teste que
vocabulaire + longueur + non-recopie donne 5/30 sur du charabia. Elle ne peut
pas servir de critère ; il faut la grammaire (ou un juge humain) dans la règle.

## 5. Verdict

**Partiel.**

- Le critère écrit est **rempli** : top-1 test moyen 32,92 % > 30 %, et
  4,5 échantillons sur 30 (6/30 puis 3/30) ont une suite de 4 jetons exacte.
  Au sens du protocole, la donnée longue est retenue.
- Mais l'hypothèse causale n'est **pas** confirmée. À budget égal et à texte
  égal, le témoin court fait aussi bien sur le top-1 (32,37 %, soit −0,55 pt,
  dans le bruit entre graines : 0,12 pt pour le long, 0,11 pt pour le court) et
  sur le bpc. Le seul avantage net du corpus long est la forme du texte produit
  (phrases complètes, 0/30 → 5/30 sur la grille v1) et une suite de 4 jetons
  exacte un peu plus souvent (4,5/30 contre 1,5/30, mais 0/30 pour une graine
  du témoin : résultat instable).
- Les deux corpus restent à **0/30 phrases correctes** au recomptage manuel.
  La donnée longue ne débloque donc pas l'écriture de phrases correctes ; elle
  change la forme, pas la compétence.
- Le critère lui-même est mal calibré : il est réglé sur 24,97 %, que **les
  deux** corpus dépassent ici. Sans colonne témoin, il aurait fait retenir la
  donnée longue pour une raison qui n'a rien à voir avec elle. La version
  corrigée doit comparer long et court, pas long et référence.

Ce qui n'a pas été mesuré :

- le run de référence d48 (absent) : je compare à un modèle de 318 400
  paramètres, pas au vrai GRU de la pièce 11 ;
- le budget 5 500 pas (hors budget de 900 s et hors demande) ;
- un deuxième livre de test : le test est un seul livre (Arsène Lupin,
  97 024 jetons, 2 549 phrases), donc le top-1 peut être propre à ce livre ;
- la pauvreté lexicale du corpus court d'origine (indisponible) : mon témoin a
  le même vocabulaire que le corpus long, seul le découpage diffère ;
- la qualité grammaticale à grande échelle : 120 échantillons lus à la main,
  pas d'évaluation automatique de grammaticalité ;
- l'effet de la taille du modèle et de l'objectif : hors de mon angle, non
  refaits.

## 6. Prochaine expérience proposée sur cet angle

**Corpus « phrases complètes de 5 à 12 mots ».** Prendre le corpus long et ne
garder que les phrases de 5 à 12 mots (finies, ponctuées). Cela sépare les deux
facteurs que mon témoin confond : la **complétude** de la phrase et la **fenêtre
courte**. Si ce corpus donne plus de 2/30 phrases correctes, la complétude est
le facteur ; sinon, la longueur de contexte l'est. Même modèle, même budget,
2 graines, même grille B avec la règle grammaticale durcie.

Deuxième piste, si la première ne donne rien : **sous-corpus à mémoriser**
(1 M caractères de phrases simples, 18 époques en 2 800 pas) pour voir si le
modèle apprend d'abord des patrons de phrase avant de généraliser.

## 7. Fichiers produits

- `code/build_corpus_long_fr.py` — construction du corpus long et du témoin
- `code/train_lm.py` — modèle, entraînement, métriques, grille B
- `code/make_results_csv.py` — `mesures/s1_results.csv`
- `code/grid_b_manual.py` — `mesures/s1_grid_b_manual.csv`
- `mesures/s1_corpus_stats.csv` / `.json` — statistiques du corpus
- `mesures/s1_run_*.json` — résultats complets par run (+ `.fourgram.json`)
- journaux d'entraînement : gardés hors dépôt (non versionnés)
