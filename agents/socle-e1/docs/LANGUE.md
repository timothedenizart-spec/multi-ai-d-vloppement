# Parler à 125 000 paramètres — expérience E7

Ce document mesure ce que « parler » veut dire pour P.U.L.S.E. Il n'y a pas de
démo : le corpus, la boucle, les références et les chiffres d'abord.

## 1. Réponse courte

| question | réponse mesurée |
|---|---|
| corpus | **1 468 951 caractères**, 256 632 mots, 15 898 phrases, 19 477 mots de vocabulaire, 33 octets |
| P.U.L.S.E. | **125 100 paramètres**, **2,209 bits par caractère** sur les 32 fenêtres (2,226 sur la validation complète) |
| uniforme | 5,044 bits par caractère |
| 3-gramme de caractères | 2,239 bits par caractère sur les 32 fenêtres (2,305 sur la validation complète) |
| GRU de taille comparable | 2,166 bits par caractère sur les 32 fenêtres |
| niveau atteint | **A non atteint** (A partiel à T = 0,2 ; B et C non atteints) |
| projection niveau B | 181 413 084 paramètres, 263 814 heures CPU (rendement mesuré, extrapolé) |
| projection niveau C | 91 831 661 719 paramètres, 67 599 784 heures CPU, **plus des données d'instruction** |

Le modèle apprend : la perte de validation passe de 5,79 nats (8,35 bits) au
hasard à 1,531 nat (2,209 bits). Mais « apprendre » n'est pas « parler ». La
section 8 dit à quel niveau on arrive, et la section 9 donne le prix pour aller
plus loin.

## 2. Trois niveaux, posés d'avance

« Parler » n'est pas une grandeur physique. On le découpe en trois tests
opérationnels, du plus faible au plus fort. Les seuils sont des choix, pas des
vérités ; ils sont écrits avant de lire les échantillons finaux.

| niveau | définition | test | seuil de réussite |
|---|---|---|---|
| **A** | produit des mots français réels et des enchaînements plausibles, sans phrase complète | 10 échantillons à T = 0,7 et 10 à T = 0,2 ; dictionnaire, trigrammes du corpus, lecture | validité des mots ≥ 0,80 **et** trigrammes présents ≥ 0,10 à T = 0,7 ; aucune phrase complète exigée |
| **B** | produit des phrases courtes compréhensibles sur un sujet simple | 30 échantillons à T = 0,7, vérifiés à la main | ≥ 20 / 30 contiennent une phrase correcte (sujet, verbe, sens), d'au moins 4 mots, hors invite |
| **C** | répond à une consigne courte par une phrase correcte, sur un jeu de test tenu à l'écart | 30 consignes jamais vues, réponses vérifiées à la main | ≥ 20 / 30 réponses correctes ; **non testé** : il faut un corpus d'instructions et un entraînement supervisé, que ce travail n'a pas |

Une phrase correcte, pour le test B, doit avoir un sujet et un verbe, être
compréhensible sans contexte, et ne pas être une suite de mots français sans
structure. Une période isolée dans du bruit ne compte pas. Le comptage est fait
à la main sur `results/echantillons/niveau_b_30.txt`, pas par une formule.

## 3. Corpus

### 3.1 Sources

Trois livres du domaine public, téléchargés une fois depuis Project Gutenberg et
gardés dans `data/corpus/raw/`. Le module `pulse/corpus.py` ne télécharge rien :
il lit ces fichiers locaux.

| livre | auteur | année | Gutenberg | octets bruts | caractères nettoyés | mots |
|---|---|---|---|---|---|---|
| *Candide, ou l'optimisme* | Voltaire | 1759 | [#4650](https://www.gutenberg.org/ebooks/4650) | 234 120 | 193 492 | 35 331 |
| *Le Tour du monde en quatre-vingts jours* | Jules Verne | 1872 | [#800](https://www.gutenberg.org/ebooks/800) | 462 173 | 415 085 | 72 384 |
| *Vingt mille lieues sous les mers* | Jules Verne | 1870 | [#5097](https://www.gutenberg.org/ebooks/5097) | 942 632 | 860 372 | 148 917 |

Licence : domaine public. Les empreintes SHA-256 des fichiers bruts sont dans
`data/corpus/meta.json` et dans `data/corpus/raw/*.sha256`.

### 3.2 Taille exacte

| mesure | total | entraînement | validation |
|---|---|---|---|
| caractères | **1 468 951** | 1 321 987 | 146 963 |
| mots | **256 632** | 230 549 | 26 083 |
| phrases | **15 898** | 14 035 | 1 863 |
| paragraphes | 6 133 | — | — |
| vocabulaire de caractères | **33** | — | — |
| vocabulaire de mots | **19 477** | — | — |

Définitions, pour que les chiffres soient reproductibles :

- un **caractère** est un octet après nettoyage, espaces et sauts de ligne
  compris ; le texte entier fait 1 468 951 octets ;
- un **mot** est une suite de `a-z` ; `l'homme` compte donc deux mots, `l` et
  `homme` ;
- une **phrase** est un segment entre `.`, `!` ou `?` qui contient au moins une
  lettre ; le découpage est naïf et compte les abréviations (`m.`, `etc.`) comme
  des phrases, donc 15 898 est une borne haute ;
- le **vocabulaire observé** est l'ensemble des formes distinctes, pas des
  lemmes.

L'alphabet exact, après nettoyage :

```
abcdefghijklmnopqrstuvwxyz '.,!?
```

soit 26 lettres, l'espace, l'apostrophe, le point, la virgule, `!`, `?` et le
saut de ligne = **33 octets**. Les accents sont repliés, les chiffres et la
ponctuation non listée sont retirés. C'est une perte assumée : le modèle
n'apprend pas les accents.

### 3.3 Nettoyage et découpage

Le nettoyage, dans `clean_text` :

1. retire l'en-tête et le pied de page Project Gutenberg ;
2. retire la table des matières et la préface : le texte commence au **dernier**
   titre « chapitre i / premier » de la première moitié du fichier (le premier
   est celui de la table des matières) ;
3. replie les accents (`é` → `e`, `œ` → `oe`), baisse les majuscules ;
4. garde l'alphabet ci-dessus, ramène `;` et `:` à une virgule, les tirets et les
   guillemets à une espace ;
5. reforme les paragraphes : un retour à la ligne simple de Gutenberg est une
   césure de mise en page, pas une fin de phrase ; un paragraphe est séparé par
   un seul `\n`.

Le découpage est fait **livre par livre** à 90 %, au saut de paragraphe le plus
proche. Les parties entraînement sont ensuite mises bout à bout, et les parties
validation aussi. Chaque livre est donc présent dans les deux ensembles, et
aucun paragraphe n'est coupé en deux. Le résultat mesuré est 89,97 % / 10,03 %.

### 3.4 Dictionnaire

`data/corpus/dictionnaire.txt` contient **43 995 mots** français. Source :
[FrequencyWords](https://github.com/hermitdave/FrequencyWords), liste `fr_50k.txt`
(2018, dérivée d'OpenSubtitles, licence CC BY-SA 4.0). Le fichier de 50 000
entrées est filtré : accents repliés, doublons retirés, seules les suites de
`a-z` de 1 à 30 lettres sont gardées.

Deux biais à dire :

- la liste vient de sous-titres : elle contient des noms propres, des mots
  étrangers et des formes parlées ; la validité des mots est donc un peu
  **optimiste** ;
- elle est moderne : des mots du corpus de Voltaire ou de Verne (`icelui`,
  `anabaptiste`) peuvent manquer ; la validité est alors un peu **pessimiste**
  sur ces textes.

Ce n'est pas un dictionnaire académique, c'est une liste de mots courants
incluse dans le dépôt pour que la mesure soit reproductible.

### 3.5 Ce que ce corpus n'est pas

Trois livres, 1,47 M de caractères, deux auteurs, XVIIIe-XIXe siècle, prose
narrative. Ce n'est pas du français contemporain, pas de dialogue moderne, pas
d'instructions. Le modèle fait environ 2,9 passages sur le texte
d'entraînement en 3 754 pas. Les conclusions valent pour ce corpus, pas pour
« le français » en général.

## 4. Modèle et boucle d'entraînement

### 4.1 Modèle

C'est le P.U.L.S.E. assemblé de `pulse/model.py`, avec les réglages du design
final (un seul pas de raffinement, un seul tick) :

| réglage | valeur |
|---|---|
| `d_model` | 68 |
| têtes | 4 |
| ticks CTM | 1 |
| pas de raffinement | 1 |
| vocabulaire | 256 octets |
| tête de copie | non |
| encodeur d'octets | non (inutile pour un flux d'octets) |
| paramètres | **125 100** |

Le choix de `d_model = 68` vient de la contrainte `d_model % 4 == 0` des
sous-espaces orthogonaux : 68 donne 125 100 paramètres, à +5,1 % de la cible de
119 000. Le nombre exact est dans le CSV, pas arrondi dans le texte.

Le modèle lit des **octets bruts**, pas des jetons appris. L'alphabet observé
fait 33 octets, mais la couche de sortie a 256 classes ; les 223 classes jamais
vues sont écrasées par l'entraînement. Au départ, le modèle est donc pire que
l'uniforme sur 33 octets (8,35 bits), puis il apprend à rendre ces classes
improbables. À l'échantillonnage, on masque ces classes pour ne pas produire
d'octets hors alphabet. C'est une contrainte de décodage, dite ici : la perte de
validation, elle, est mesurée sur les 256 classes, sans masque. La comparaison
de bpc avec l'uniforme et le 3-gramme est donc légèrement défavorable au modèle,
puisque ces deux références n'ont que 33 sorties.

### 4.2 Boucle

`pulse/langue.py` :

- graine fixe (`seed=0`) ; un lot dépend de `(seed, pas)`, pas de l'ordre
  d'appel ;
- lots de 8 × 128 octets = 1 024 octets par pas ;
- AdamW, `lr=3e-3`, `weight_decay=0.01`, gradient coupé à 1,0 ;
- validation toutes les 100 pas, sur 32 fenêtres fixes de 128 octets (4 096
  octets), réparties sur toute la validation ;
- point de contrôle tous les 250 pas : modèle, optimiseur, pas, temps consommé,
  état aléatoire ; la reprise est testée ;
- arrêt borné par `max_seconds` (16 min pour le run final) **et** `max_steps`
  (4 000) ; l'arrêt sur le temps écrit le point de contrôle et la dernière
  mesure ;
- `log.csv` : une ligne par **évaluation** (perte d'entraînement moyenne depuis
  la dernière évaluation, perte de validation, bits par caractère) ;
- `steps.csv` : **une ligne par pas**, avec la perte d'entraînement du pas, la
  dernière validation connue et la colonne `evaluated` qui dit si la validation
  est fraîche. C'est le journal par pas demandé.

Matériel : 2 cœurs CPU, PyTorch 2.15.0+cpu, `OMP_NUM_THREADS=2`. Débit mesuré :
4 002 octets/s sur le modèle final, soit 3 754 pas en 16,0 minutes. Aucun GPU,
aucun service externe, aucune clé API.

## 5. Les trois références

Mêmes octets, même découpage, même tâche (prédire l'octet suivant), mêmes
fenêtres de validation.

| référence | paramètres | ce que c'est | bits par caractère |
|---|---|---|---|
| octet uniforme | 0 | une probabilité égale sur les 33 octets observés | **5,044** |
| 3-gramme de caractères | 6 844 contextes | comptage, repli 3 → 2 → 1 → uniforme, add-0,5 | **2,239** |
| GRU | 123 904 | embedding 64, GRU 128, sortie 256 ; mêmes lots, budget de 4 000 pas | **2,166** |
| P.U.L.S.E. | 125 100 | le modèle du dépôt | **2,209** |

Pourquoi ces références :

- l'uniforme est le plancher : sans apprentissage, 5,044 bits ;
- le 3-gramme est la référence classique bon marché : il modélise les suites
  locales de trois caractères et ne comprend rien ;
- le GRU a presque le même nombre de paramètres et la même tâche, mais une
  récurrence directe sur les octets. Il est plus rapide par pas que P.U.L.S.E.
  sur CPU ; le budget comparé est le nombre de pas et de jetons, pas le temps
  machine. C'est une référence d'architecture, pas une victoire facile.

Le 3-gramme n'est pas un réseau de neurones : son « 6 844 » est un nombre de
contextes stockés, pas de paramètres entraînés. Il est là pour situer la barre,
pas pour concourir au même titre.

Les quatre références ci-dessus sont notées sur les **32 mêmes fenêtres** de 129
octets (128 octets notés chacune, 4 096 au total), réparties régulièrement sur
la validation — pas les 32 premières, qui sont plus difficiles. Sur la
validation complète (146 963 octets), le 3-gramme fait 2,305 et P.U.L.S.E.
2,226 ; le classement ne change pas. Le GRU n'a pas été réévalué sur la
validation complète (aucun point de contrôle conservé).

Deux réserves de protocole. Le GRU a reçu 4 000 pas ; P.U.L.S.E. s'est arrêté à
3 754 au plafond de temps, donc le GRU a eu 6,6 % de pas en plus. La comparaison
n'est pas à l'avantage de P.U.L.S.E., et l'écart de 0,043 bit reste défavorable
malgré cela. Ensuite, P.U.L.S.E. et le GRU sortent 256 classes ; l'uniforme et le
3-gramme en ont 33. La perte de P.U.L.S.E. paie donc 223 classes inutiles que
l'uniforme ne paie pas : le 2,209 est même un peu pessimiste pour lui.

## 6. Mesures sur la validation

### 6.1 Bits par caractère

| modèle | 32 fenêtres (comparaison) | validation complète | écart à l'uniforme (32 fenêtres) |
|---|---|---|---|
| uniforme | 5,044 | 5,044 | — |
| 3-gramme | 2,239 | 2,305 | −2,805 |
| GRU | 2,166 | non mesuré | −2,878 |
| P.U.L.S.E. | **2,209** | **2,226** | **−2,835** |

`bits = perte_nats / ln(2)`, moyenne pondérée sur les octets de validation. Plus
bas est mieux. Un écart de 0,1 bit sur 147 k octets n'est pas une petite
différence : c'est environ 1,8 Ko de choix de modèle.

### 6.2 Texte généré

Les métriques sont calculées sur 10 échantillons de 140 octets par température,
avec l'invite `il `, après 3 754 pas.

| métrique | T = 0,7 | T = 0,2 | définition |
|---|---|---|---|
| mots dans le dictionnaire | 0,880 | 0,981 | proportion de suites `a-z` présentes dans les 43 995 mots |
| trigrammes du corpus | 0,075 | 0,411 | proportion de suites de 3 mots présentes dans le corpus d'entraînement (192 658 trigrammes distincts) |
| longueur avant la première faute | 28,7 caractères | 83,25 caractères | moyenne, sur les échantillons fautifs, du nombre de caractères avant le premier mot hors dictionnaire |
| échantillons sans faute | 0,000 | 0,600 | proportion d'échantillons dont tous les mots sont au dictionnaire |
| « phrase » (proxy) | 0,000 | 0,600 | proportion d'échantillons avec un segment entre `. ! ?` d'au moins 4 mots, tous au dictionnaire ; ce n'est **pas** un test de grammaire |
| mots par échantillon | 29,9 | 32,4 | longueur moyenne en mots |

Lecture : la validité des mots mesure le vocabulaire, pas la syntaxe. Les
trigrammes mesurent des enchaînements locaux, pas une phrase. La première faute
mesure la tenue locale avant le premier mot inventé. Aucune de ces métriques ne
prouve qu'une phrase a un sens ; c'est pourquoi le niveau B est vérifié à la
main. L'invite `il ` est incluse dans les 299 et 324 mots comptés, soit un mot
sur environ trente : elle ne change pas les conclusions. Le cas de T = 0,2 est
instructif : les chiffres montent (0,981 de mots, 0,411 de trigrammes, 0,600 de
« phrases ») mais la lecture montre une boucle répétitive autour de « le
capitaine de l'avait pas ». Le proxy de phrase mesure une suite de mots connus
entre deux points, pas une proposition.

## 7. Échantillons bruts

Les 10 échantillons à T = 0,7 et les 10 à T = 0,2 sont dans
`results/echantillons/pulse_T0.7_01.txt` … `pulse_T0.2_10.txt`. Le journal
toutes les 500 itérations est dans `results/echantillons/journal.txt`.

Quelques exemples, tels quels (T = 0,7) :

```
il s'accellaires de l'eau, le ne s'avoir vous de nous le mogg se mande a l'huit parceaux, mais ou les mers y en a une conseil est toute a la il
il se glace, il de la porese, la terre de l'icute, se voyait passion de presse pointe les planternique vu pressister. fix hencipauvert a lo nou
il ne vaste se regagnes ne du vers les pieds de lieux, et je resperent le comments eprouve, de conseil ne savelonce qu'ile les tente pour le ca
```

À T = 0,2, la répétition est visible :

```
il et le capitaine de l'avait pas et le capitaine nemo de l'avait pas a l'autre de la main de l'autre de l'arreter les trouver les profois de l
il ne se pouvait par le capitaine de l'arreter le capitaine de la main de la presses de la mer de la terre de l'elevait le capitaine de l'avait
il se de la contre de l'arreter les pour le capitaine de la mer le capitaine de la comme de l'arreter au moins de l'arreter de la marins de l'a
```

## 8. Niveau atteint

**Niveau A : non atteint au seuil fixé, mais proche sur les mots.** À T = 0,7, la
validité des mots est 0,880 (seuil 0,80) mais les trigrammes du corpus ne sont
que 0,075 (seuil 0,10). À T = 0,2, les deux passent (0,981 et 0,411), mais le
texte devient une boucle répétitive : les trigrammes sont fréquents parce que la
phrase tourne en rond, pas parce qu'elle est plausible. Aucun échantillon ne
contient de phrase complète. Le niveau A est donc **non atteint** au critère
écrit, avec une réserve : à basse température, les mots et les enchaînements
locaux passent, mais la diversité et le sens s'effondrent.

**Niveau B : non atteint.** 0 / 30 échantillons à T = 0,7 contiennent une phrase
correcte d'au moins 4 mots. Les échantillons contiennent des mots français,
parfois des débuts de proposition (« il fut… », « le capitaine… »), mais pas de
sujet-verbe-complément qui ait un sens. Le test est dans
`results/echantillons/niveau_b_30.txt` ; le comptage est manuel.

**Niveau C : non testé.** Il n'y a pas de corpus d'instructions ; un modèle de
caractères n'a pas de canal pour recevoir une consigne. Le test C exigerait 30
consignes tenues à l'écart et un entraînement supervisé, absents de ce travail.

Coût du niveau atteint : **125 100 paramètres**, **16,0 minutes CPU** pour
3 754 pas, **1,47 M caractères** de corpus, aucun GPU. Le modèle tient dans
~500 Ko de poids et prédit un octet par passage, mais il ne tient pas une
conversation.

## 9. Courbe d'échelle et projection

### 9.1 La courbe mesurée

Quatre tailles de P.U.L.S.E., mêmes données, mêmes 1 000 pas, même validation.
Le budget est volontairement court (1 000 pas) pour que les quatre points soient
comparables ; le modèle final est entraîné plus longtemps (3 754 pas),
donc la courbe est **pessimiste** sur la perte absolue.

| `d_model` | paramètres | pas | octets vus | perte de validation | bits par caractère | octets/s |
|---|---|---|---|---|---|---|
| 24 | 28 652 | 1 000 | 1 024 000 | 1,847 | 2,664 | 5 887 |
| 36 | 49 196 | 1 000 | 1 024 000 | 1,764 | 2,545 | 6 439 |
| 48 | 74 060 | 1 000 | 1 024 000 | 1,725 | 2,489 | 4 816 |
| 68 | 125 100 | 1 000 | 1 024 000 | 1,676 | 2,418 | 5 540 |

L'ajustement `ln(bpc) = ln(a) − alpha · ln(paramètres)` donne
**alpha = 0,065**, **R² = 0,985** sur 4 points. Le rendement est faible :
doubler les paramètres ne gagne que quelques centièmes de bit. C'est le résultat
central de cette section : à cette architecture et à ce budget, la taille seule
paie très peu.

### 9.2 Projection

Deux cibles de fluence, exprimées en bits par caractère. Ce sont des
**indices**, pas les définitions de B et C : aucune valeur de bpc ne garantit
qu'une phrase a du sens.

| cible | bpc visé | paramètres | jetons (20 / paramètre) | heures CPU sur cette machine |
|---|---|---|---|---|
| B (indice) | 1,5 | 181 413 084 | 3 628 261 677 | **263 814** |
| C (indice) | 1,0 | 91 831 661 719 | 1 836 633 234 381 | **67 599 784** |

Hypothèses, toutes explicites :

- l'ajustement en loi de puissance est valide **localement**, entre 28 652 et
  125 100 paramètres ; les cibles 1,5 et 1,0 sont une extrapolation de 3 à 6
  ordres de grandeur ;
- 20 jetons d'entraînement par paramètre (régime de calcul standard), alors que
  les runs mesurés en utilisent environ 8 par paramètre ;
- le débit CPU baisse comme l'inverse du nombre de paramètres, mesuré au plus
  gros run (5 540 octets/s à 125 100 paramètres) ;
- 2 cœurs, aucun GPU, aucun temps de données ni d'ingénierie.

Conséquences honnêtes :

- **B** demande environ 181 413 084 paramètres et 263 814 heures CPU, soit
  30,1 ans sur cette machine. Ce n'est pas un plan ;
- **C** demande environ 91 831 661 719 paramètres et 67 599 784 heures CPU, soit
  7,7 millions d'années. Le chiffre n'est pas crédible comme plan : il montre
  que le rendement mesuré ne mène pas à C par la taille seule ;
- C exige en plus un **corpus d'instructions** et un objectif supervisé
  (réponse correcte à une consigne). Le modèle de caractères n'a aucun canal
  pour recevoir une consigne. La projection en paramètres est donc un minorant
  du coût, pas une recette.

Une projection plus utile n'est pas « 91,8 milliards de paramètres » : c'est
« changer de régime ». Un modèle de 100 M à 1 Md de paramètres, entraîné sur
beaucoup plus de texte et sur des instructions, avec un GPU, est la voie la plus
plausible vers B/C, mais elle n'est pas mesurée ici. Ce travail mesure seulement
que le régime actuel (125 k paramètres, 1,47 M caractères, CPU) plafonne bas.

## 10. Ce qui n'a pas marché

- **Le premier découpage était faux** : la table des matières était prise pour
  le début du roman, et la fenêtre de coupure donnait 95 / 5 au lieu de 90 / 10.
  Corrigé, puis reconstruit ; les chiffres ci-dessus sont ceux du corpus corrigé.
- **Le 3-gramme est une barre sérieuse** : à 1 000 pas, les quatre tailles de
  P.U.L.S.E. sont derrière lui (2,418 à 2,664 contre 2,239). Le modèle ne passe
  devant qu'avec un entraînement plus long (3 754 pas, 2,209), et il ne rattrape
  pas le GRU (2,166), qui a pourtant presque le même nombre de paramètres. Sur
  la validation complète, P.U.L.S.E. fait 2,226 contre 2,305 pour le 3-gramme :
  le passage est réel mais faible (+0,079 bit). Ce n'est pas une victoire
  d'architecture, c'est le temps d'entraînement.
- **Pas de phrase** : les échantillons contiennent des mots français et des
  fragments locaux, pas des phrases complètes. Le niveau B échoue sur la lecture
  humaine, pas seulement sur une métrique.
- **Les accents sont perdus** et la ponctuation est réduite à huit symboles. Le
  modèle ne peut pas restituer l'orthographe accentuée ni la ponctuation
  absente ; il peut produire du français sans accents, pas un texte français
  complet au sens typographique.
- **La sortie a 256 classes pour 33 octets utiles** : 223 classes sont
  supprimées par l'entraînement. C'est un coût de paramètres et un biais de
  mesure (la perte inclut ces classes), même s'il est petit à convergence.
- **Le dictionnaire n'est pas neutre** : liste de sous-titres, biaisée vers le
  français parlé et les noms propres.
- **La courbe d'échelle est courte** : 4 points, 1 000 pas, une seule graine.
  L'ajustement R² = 0,985 est bon localement, mais une loi de puissance à deux
  paramètres sur quatre points n'est pas une preuve de loi d'échelle.
- **Le niveau C n'a pas été testé** : il n'y a pas de corpus d'instructions dans
  ce dépôt, et un modèle de caractères ne peut pas suivre une consigne.

## 11. Reproduire

```bash
# 1. corpus (les fichiers bruts sont déjà dans data/corpus/raw/)
python -m pulse.corpus --root data/corpus --rebuild --stats
# 167 tests passent : python -m pytest tests -q

# 2. dictionnaire (facultatif, déjà livré)
python -m pulse.corpus --root data/corpus --dictionary

# 3. entraînement + références + échelle + échantillons
OMP_NUM_THREADS=2 python experiments/e7_langue.py --stage all \
  --steps 4000 --max-minutes 16 --scale-steps 1000 --scale-minutes 5

# 4. tests
python -m pytest tests -q
```

Fichiers produits :

- `results/e7_langue.csv` — mesures de P.U.L.S.E., du GRU, du 3-gramme et de
  l'uniforme ;
- `results/e7_echelle.csv` — les quatre tailles ;
- `results/e7_projection.csv` — la projection B/C et ses hypothèses ;
- `results/e7_run/log.csv` — une ligne par évaluation ;
- `results/e7_run/steps.csv` — une ligne par pas ;
- `results/e7_run/checkpoint.pt` — reprise ;
- `results/echantillons/` — 10 + 10 échantillons bruts, le journal, les 30
  échantillons du test B.
