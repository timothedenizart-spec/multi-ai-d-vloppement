# Sprint P.U.L.S.E. — couche de reconnaissance et routage (21/12/2026)

Branche : `freebuff/sprint-reconnaissance`. Dossier : `agents/sprint-reconnaissance/`.
Tous les chiffres viennent de commandes exécutées sur DESKTOP-K9A2S55, 1 thread
(`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0`), 1 processus à la fois,
Python 3.12 + PyTorch 2.15.0+cpu. Aucun entraînement lourd : 6 tâches synthétiques,
un réseau caché de 64 neurones, 3 graines (0, 1, 2).

## 0. Ce qui existait déjà (non refait)

Lus dans les branches du dépôt (pas de dossier `plans/` dans le dépôt) :

- `freebuff/neurones-routeur` (code + `RAPPORT.md`, `RESULTS*.md`) :
  - croissance par blocs + étiquettes dures `T<k>-<id>` + halo 0 % = meilleure config v1
    (rétention 0,958 ; halo 25 % = 0,886) ;
  - phase 2 : « neurones neufs seuls » rétention 0,964 contre 0,866 (tout entraîner),
    mais 1,7× plus lent et +101 neurones ;
  - routeur sur descripteur statistique : 0,907 global mais **0,542 sur la paire proche
    T11/T12** ; il faut 256 à 1024 exemples non étiquetés, le descripteur riche (97
    valeurs) n'apporte rien à nombre d'exemples égal ;
  - la communication latérale n'a aucun effet mesurable ; le halo 25 % dégrade.
- `freebuff/reseau-350-couches` (`RAPPORT.md`) :
  - P14 = 350 couches × 350 dimensions ; N retenu 4096 neurones/couche (RSS 2,90 Go) ;
  - phase 1 très faible (exactitude moyenne 0,29 après 30 cycles) ; routeur par
    identités 1,0 sur 3 tâches ; 2e phase sélective et régles de vote mesurées ;
    routeur « nouvelle tâche » ne détecte que 5,8 % des entrées inconnues au seuil 99,5.

Le sprint reprend donc l'idée de Timothée (clé symbole + chiffre, neurones marqués +
25 % de voisins, réseau voisin qui ajuste les probabilités d'envoi) à petite échelle,
sans refaire ces campagnes.

## 1. Prototype mesuré

`code/bench.py` : 6 tâches synthétiques à 4 classes, entrée 16 dim, 512 entraînement /
256 test : `sym4`, `sym4_shift` (paire proche : même tâche translatée), `parity4`,
`argmax4`, `cycle4` (suites cycliques), `sum4`. Une variante `shifted_variant` de
`sym4` sert à la gestion du chiffre de session.

`code/recon.py` :
- couche cachée de 64 neurones (`ReLU`), 24 sorties (6 tâches × 4 classes) ;
- entraînement séquentiel des 6 tâches, 8 neurones d'espace de travail par tâche +
  halo 25 % de cet espace ; les 8 neurones de travail reçoivent le symbole `T<k>` ;
- **clé de reconnaissance** : `symbole-chiffre` ;
- **couche de reconnaissance** : tête linéaire entraînée sur les activations cachées
  avec la clé comme cible (300 pas Adam) ;
- **routeur** : score par tâche = neurones marqués de la tâche (poids 1) + 25 % des
  voisins 2D les plus proches non marqués (poids 0,25), tous les autres bloqués ;
- **réseau voisin** : fenêtre de `w` × 64 neurones autour du premier neurone
  (premier = plus forte activation), poids `u[tâche, neurone]` ajustés après chaque
  requête avec retour de la bonne tâche (`+alpha` si juste, `-alpha` sur la tâche
  prédite et `+alpha` sur la vraie tâche sinon).

Trois améliorations légères testées :

1. **Règle de choix du premier neurone** : `id` (référence, premiers libres),
   `random`, `align_mean` (cosinus avec la moyenne d'entrée de la tâche),
   `align_act` (plus forte activation moyenne sur la tâche).
2. **Mise à jour des probabilités des voisins** : fenêtre 12,5 / 25 / 50 % (≈ 8, 16,
   32 neurones sur 64, soit l'échelle de « ~50 neurones » sur un réseau plus grand)
   × force `alpha` 0,05 / 0,2 / 0,5 contre `off` (aucune mise à jour), flux de 300
   requêtes test avec retour.
3. **Gestion du chiffre de session** : `session` (nombre de neurones modifiés dans
   la session, remis à zéro), `cumulative` (total des modifications depuis le début),
   `neuron` (compteur par neurone), après ré-entraînement de `T1` sur sa variante
   translatée (nouvelle session, mêmes neurones marqués).

Mesure appariée : mêmes données, même graine, même modèle de base; chaque graine
donne un écart. Les tests unitaires (`code/tests/test_recon.py`, 6 tests) passent.

## 2. Résultats

### 2.1 Choix du premier neurone (3 graines, `mesures/first_neuron.json`)

| règle | exactitude tâches (moy ± écart) | routeur global | paire proche 01 | pureté des marques | écart vs `id` | graines meilleures |
|---|---|---|---|---|---|---|
| `id` (référence) | **0,855 ± 0,065** | 0,322 | 0,408 | 0,401 | — | — |
| `random` | 0,799 ± 0,037 | 0,332 | 0,427 | 0,375 | -0,056 | 1/3 |
| `align_mean` | 0,803 ± 0,043 | 0,356 | 0,425 | 0,410 | -0,052 | 1/3 |
| `align_act` | 0,753 ± 0,032 | **0,371** | **0,450** | **0,424** | -0,102 | 0/3 |

- Aucune des nouvelles règles ne bat `id` sur l'exactitude des tâches (0/3 graines
  pour `align_act`, 1/3 pour les deux autres). L'écart de -0,05 à -0,10 est plus grand
  que l'écart entre graines.
- `align_act` améliore légèrement le routeur (0,371 contre 0,322) et la pureté
  (0,424 contre 0,401), mais l'effet est dans le bruit (3 graines).
- **Verdict : changement non retenu.** Le choix du premier neurone ne règle pas le
  problème principal.

### 2.2 Couche de reconnaissance contre routeur seul (3 graines, `mesures/routing_layer.json`)

Règle de choix fixée à `align_act` pour ce test (meilleur routeur au-dessus).

| bras | global (moy ± écart) | paire proche 01 | écart vs routeur seul |
|---|---|---|---|
| routeur seul (neurones marqués + 25 % voisins) | 0,371 ± 0,039 | 0,450 ± 0,062 | — |
| **couche de reconnaissance seule (clé)** | **0,821 ± 0,010** | **0,544 ± 0,021** | **+0,450** |
| routeur + reconnaissance (somme des logits) | 0,445 ± 0,039 | 0,470 ± 0,056 | +0,074 |

- La couche de reconnaissance entraînée sur la clé est **nettement meilleure** que le
  routeur par neurones marqués : +0,450 global (0,821 contre 0,371), stable sur les
  3 graines (écart 0,010). Exactitude de la clé elle-même : 0,821.
- La paire proche reste dure : 0,544 contre 0,450, gain +0,094 seulement, proche du
  hasard (0,50).
- **La somme naïve des deux logits dégrade la reconnaissance** (0,445 contre 0,821) :
  le score du routeur a une échelle et un bruit qui écrasent la tête de clé. Ne pas
  combiner sans calibration.
- **Vérification des marques** : la pureté (part des entrées test dont le neurone
  marqué le plus activé porte bien le symbole de la tâche) est de **0,40 à 0,42**
  (contre 1/6 = 0,167 au hasard). Les neurones marqués sont donc liés aux tâches
  **mais pas propres** : 8 neurones marqués par tâche sur 64 ne suffisent pas, et
  c'est cohérent avec le routeur faible (0,37).

### 2.3 Mise à jour des probabilités des voisins (3 graines, `mesures/neighbors.json`)

Flux de 300 requêtes test avec retour ; `all` = exactitude sur tout le flux,
`last` = dernier tiers (après adaptation).

| réglage | fenêtre | all (moy ± écart) | last | écart vs `off` | graines meilleures |
|---|---|---|---|---|---|
| `off` | 0 | 0,382 ± 0,039 | 0,413 | — | — |
| `w12_a0.05` | 8 | 0,382 ± 0,034 | 0,400 | 0,000 | 1/3 |
| `w12_a0.2` | 8 | 0,388 ± 0,037 | 0,390 | +0,006 | 1/3 |
| `w12_a0.5` | 8 | 0,382 ± 0,026 | 0,393 | 0,000 | 1/3 |
| `w25_a0.05` | 16 | 0,382 ± 0,034 | 0,393 | 0,000 | 1/3 |
| `w25_a0.2` | 16 | 0,382 ± 0,025 | 0,407 | 0,000 | 1/3 |
| `w25_a0.5` | 16 | 0,353 ± 0,032 | 0,360 | -0,029 | 0/3 |
| `w50_a0.05` | 32 | **0,398 ± 0,013** | **0,417** | +0,016 | 2/3 |
| `w50_a0.2` | 32 | 0,376 ± 0,063 | 0,413 | -0,007 | 1/3 |
| `w50_a0.5` | 32 | 0,362 ± 0,020 | 0,397 | -0,020 | 1/3 |

- **Aucun réglage n'apporte de gain robuste.** Le meilleur (`w50_a0.05`) fait +0,016
  en moyenne mais seulement sur 2 graines sur 3, avec un seul run promotionnel
  (graine 0 : 0,53 au dernier tiers contre 0,46 pour `off`). Les graines 1 et 2 ne
  suivent pas.
- Une force forte (`alpha = 0,5`) **dégrade** systématiquement (-0,020 à -0,029) :
  le retour en ligne renforce les erreurs et sur-apprend le flux.
- Fenêtre 12,5-25 % : effet nul (0,000 à +0,006).
- **Verdict : garder le réseau voisin désactivé (force 0) ou, au mieux, `alpha = 0,05`
  en fenêtre large, à revalider sur plus de graines.** Rien ne justifie 25 % × force
  moyenne ou forte.

### 2.4 Chiffre de session et reconnaissance de version (3 graines, `mesures/keys.json`)

Après la session 1 (6 tâches), la tâche `T1` est ré-entraînée sur sa variante
translatée dans une session 2. La couche de reconnaissance doit distinguer l'ancienne
et la nouvelle version par leur clé.

| règle de chiffre | collisions de clé | exactitude « ancienne vs nouvelle version » | cohérent avec les compteurs |
|---|---|---|---|
| `session` (compteur remis à zéro) | **3/3** (`T1-10` puis `T1-10`) | 0,500 ± 0,000 (hasard, une seule clé) | oui |
| `cumulative` | **0/3** (`T1-1500` → `T1-10500`) | 0,715 ± 0,010 | oui |
| `neuron` | **0/3** (`T1-150` → `T1-300`) | 0,712 ± 0,007 | oui |

- Le chiffre « nombre de neurones modifiés dans la session » **entre en collision**
  dès qu'un même symbole est ré-entraîné dans une session de même taille : la clé
  `T1-10` désigne alors deux versions différentes. La reconnaissance de version
  tombe au hasard (0,500) par construction.
- Un chiffre **cumulatif** ou **par neurone** rend la clé unique (0 collision sur 3
  graines) et la reconnaissance de version atteint 0,71. Le reste de l'erreur (0,29)
  vient de la dérive des poids cachés après ré-entraînement, pas de la clé.
- L'exactitude de la tâche `T1` reste correcte dans les deux cas (0,832 ancienne
  version, 0,858 nouvelle version) : la collision ne casse pas la tâche, elle casse
  la traçabilité de version.
- **Verdict : remplacer le chiffre de session par un chiffre croissant (cumulatif)
  ou par le compteur par neurone.**

## 3. Coût mesuré

| expérience | durée (3 graines) | mémoire |
|---|---|---|
| `first_neuron` (4 règles) | 81,8 s | non mesurée (0 Mo : `/proc/self/status` absent sous Windows) |
| `routing_layer` (3 bras) | 19,4 s | non mesurée |
| `neighbors` (10 réglages) | 70,2 s | non mesurée |
| `keys` (3 règles) | 29,5 s | non mesurée |
| **total** | **201,0 s** | — |

Chaque run est sous 5 min (le plus long : 81,8 s pour 3 graines × 4 règles), 1 thread,
1 processus. Le garde mémoire n'a pas pu être lu sous Windows (fichier
`/proc/self/status` absent) ; les tailles de tenseurs sont triviales (64 neurones).

## 4. Fiche d'intégration

| brique | réglage mesuré | effet | prix | décision |
|---|---|---|---|---|
| Couche de reconnaissance sur clé | tête linéaire sur activations cachées | +0,450 global contre routeur marqué (0,821 vs 0,371) | 1 entraînement supervisé léger | **retenu comme signal de routage** |
| Routeur marqués + 25 % voisins | tel quel | 0,371 global, 0,450 paire proche, pureté 0,42 | — | **insuffisant seul** |
| Combinaison naïve routeur + clé | somme des logits | 0,445 < 0,821 | — | **écarté** ; calibrer ou pondérer avant |
| Choix du premier neurone | `align_act` / `align_mean` | aucune règle ne bat `id` (-0,05 à -0,10 exactitude) | — | **garder `id`** |
| Réseau voisin probabiliste | `alpha=0`, fenêtre 25 % | aucun gain robuste ; `alpha=0.5` dégrade | — | **désactivé** (au mieux `alpha=0.05` fenêtre 50 % à revalider) |
| Chiffre de session | cumulatif ou par neurone | 0 collision contre 3/3 ; version 0,71 contre 0,50 | 1 entier par neurone | **retenu** |

## 5. Ce qui tient, ce qui casse, ce qui reste à faire

**Ce qui tient**
- La couche de reconnaissance entraînée sur la clé `symbole + chiffre` est un signal
  de routage très supérieur au routage par neurones marqués + voisins (+0,45 global,
  stable sur 3 graines).
- Un chiffre cumulatif (ou par neurone) évite la collision de clés lors d'une
  ré-modification d'un même symbole.

**Ce qui casse**
- Les neurones marqués ne correspondent pas proprement aux tâches (pureté 0,40-0,42
  sur 6 tâches) : le marquage actuel et le blocage des non-marqués perdent trop
  d'information.
- La paire proche (`sym4` / `sym4_shift`) reste à 0,54 : même la couche de
  reconnaissance ne sépare pas deux distributions translatées.
- Le chiffre « nombre de neurones modifiés dans la session » entre en collision.
- La mise à jour des probabilités des voisins n'apporte rien et nuit à force élevée.
- La combinaison routeur + reconnaissance sans calibration dégrade le signal.

**Ce qui reste à faire**
- Tester un marquage plus fin (top-K d'activation, ou neurone marqué seulement si son
  activation moyenne sur la tâche dépasse les autres tâches) — non mesuré ici.
- Calibrer la fusion routeur + clé (poids, température, seuil de confiance) et
  mesurer sur plus de graines (≥ 10) et plus de tâches.
- Porter le prototype dans le réseau P14 (350 couches × 350 dimensions) : ici un seul
  étage caché de 64 neurones ; l'effet d'échelle n'est pas mesuré.
- Mesurer la mémoire sous Windows (compteur absent) et avec le vrai P.U.L.S.E.

## 6. Reproduire

```bash
cd agents/sprint-reconnaissance/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest tests -q
python run_sprint.py --exp first_neuron --seeds 0 1 2
python run_sprint.py --exp routing_layer --seeds 0 1 2
python run_sprint.py --exp neighbors --seeds 0 1 2
python run_sprint.py --exp keys --seeds 0 1 2
python aggregate.py
```

Les JSON de mesures sont dans `mesures/` (`first_neuron.json`, `routing_layer.json`,
`neighbors.json`, `keys.json`, `synthese.json`). Aucun poids n'est versionné.

## 7. Suivi — marquage affiné, fusion apprise, chiffre cumulatif, banc dur

Code ajouté : `code/followup_lib.py`, `code/run_followup.py`,
`code/aggregate_followup.py`, banc dur dans `code/bench.py`. Mesures :
`mesures/marking.json`, `fusion.json`, `keys10.json`, `hard.json`,
`synthese_followup.json`. 5 graines (0 à 4) pour le marquage et la fusion,
3 graines (0 à 2) pour les 10 versions et le banc dur. Aucun temps machine n'est
rapporté : une tranche d'entraînement lourde tournait sur le PC en parallèle.
Tout reste 1 thread, 1 processus, sans entraînement lourd.

### 7.1 Marquage plus fin (5 graines, `mesures/marking.json`)

Formes testées : `all8` (référence, 8 neurones marqués), `top4` / `top2` (seuls les
k neurones les plus activés sur la tâche), `contrast4` (top 4 selon activation sur
la tâche moins activation moyenne sur les autres tâches), `weighted8` (8 marqués,
poids = activation moyenne normalisée), `contrast_weight8` (8 marqués, poids =
contraste tâche / autres tâches).

| stratégie | routeur global | paire 01 | vote marqué seul | pureté (argmax) | exactitude tâches | écart routeur vs `all8` | graines meilleures |
|---|---|---|---|---|---|---|---|
| `all8` | 0,361 ± 0,031 | 0,444 | 0,369 | 0,430 ± 0,034 | 0,768 | — | — |
| `top4` | 0,359 ± 0,042 | 0,445 | 0,356 | 0,406 ± 0,013 | 0,620 | -0,002 | 2/5 |
| `top2` | 0,340 ± 0,035 | 0,425 | 0,340 | 0,357 ± 0,051 | 0,429 | -0,021 | 3/5 |
| `contrast4` | 0,349 ± 0,058 | 0,429 | 0,339 | 0,380 ± 0,019 | 0,567 | -0,012 | 2/5 |
| `weighted8` | **0,381 ± 0,031** | 0,446 | **0,381** | 0,430 ± 0,034 | 0,735 | **+0,021** | **5/5** |
| `contrast_weight8` | **0,386 ± 0,063** | 0,452 | 0,387 | 0,430 ± 0,034 | 0,638 | +0,025 | 3/5 |

- **La pureté ne s'améliore pas** : elle baisse même en réduisant le nombre de
  marqués (`top2` 0,357, `contrast4` 0,380 contre 0,430 pour `all8`). Filtrer les
  neurones ou choisir les plus contrastés ne rend pas les marques propres.
- **Seul le marquage pondéré (`weighted8`) donne un petit gain régulier** sur le
  routeur : +0,021, sur 5 graines sur 5, sans changer la pureté (mêmes marques).
  Mais l'exactitude des tâches baisse (0,735 contre 0,768) et le gain reste petit
  devant l'écart clé seule (0,816). `contrast_weight8` gagne pareil en moyenne
  mais seulement 3/5 graines et avec un écart entre graines 2 fois plus grand.
- **Verdict : le marquage plus fin ne corrige pas la faiblesse (~0,43).** Accepter
  au mieux `weighted8` (poids d'activation) pour un gain de routage marginal.

### 7.2 Fusion apprise routeur + clé (5 graines, `mesures/fusion.json`)

Fusion calibrée sur le jeu d'entraînement des tâches (séparé du jeu de test),
évaluée sur le test : `learned_scalar` = `a × score routeur + b × score clé`
(scores standardisés, a et b appris par descente de gradient), `learned_linear`
= petite couche linéaire 12 → 6 sur les deux scores concaténés.

| bras | global | paire 01 |
|---|---|---|
| routeur seul | 0,361 ± 0,031 | 0,444 ± 0,049 |
| **clé seule** | **0,816 ± 0,012** | **0,536 ± 0,022** |
| somme naïve | 0,426 ± 0,041 | 0,461 ± 0,044 |
| fusion scalaire apprise | 0,760 ± 0,014 | 0,508 ± 0,011 |
| fusion linéaire apprise | 0,802 ± 0,009 | 0,527 ± 0,022 |

- **Aucune fusion apprise ne bat la clé seule** : -0,056 (scalaire) et -0,013
  (linéaire) en global, -0,028 et -0,009 sur la paire proche.
- La raison est visible dans les poids appris : `a = 0,099`, `b = 2,93` en moyenne
  (moyenne sur 5 graines). La calibration donne presque tout le poids à la clé et
  garde toujours un peu de routeur bruité, ce qui coûte quelques points. La fusion
  linéaire s'en approche (0,802) mais ne dépasse jamais la clé.
- **Verdict : écarter aussi la fusion apprise ; la clé seule reste le meilleur
  signal.** Un rejet ou une porte sur la confiance de la clé serait à tester.

### 7.3 Chiffre cumulatif sur 10 versions (3 graines, `mesures/keys10.json`)

La tâche `T1` est ré-entraînée 9 fois (versions v1 à v9, translations croissantes
0,25 à 2,25) après la version v0. Clé de la première version contre clé de la
version k : `session` = nombre de neurones modifiés dans la session, `cumulative`
= total des modifications, `neuron` = compteur du neurone.

| règle de chiffre | clés distinctes sur 10 | collisions | reconnaissance de version (snapshots) | sonde finale | tâche dernière version | tâche v0 |
|---|---|---|---|---|---|---|
| `session` | **1,0 / 10** | **9,0** | 0,100 ± 0,000 | 0,124 | 0,878 | 0,879 |
| `cumulative` | **10,0 / 10** | **0,0** | 0,332 ± 0,038 | 0,124 | 0,878 | 0,879 |
| `neuron` | **10,0 / 10** | **0,0** | 0,336 ± 0,037 | 0,124 | 0,878 | 0,879 |

Exemple de clés (graine 0, `T1`) : `session` = `T1-10` pour les 10 versions ;
`cumulative` = `T1-1500`, `T1-10200`, …, `T1-19800` ; `neuron` = `T1-150`,
`T1-270`, …, `T1-1230`.

- **Le chiffre cumulatif (et le compteur par neurone) valide la propriété
  attendue : 10 clés distinctes sur 10 versions, 0 collision**, contre 1 seule
  clé et 9 collisions pour le chiffre de session.
- **Mais la clé distincte ne suffit pas à reconnaître la version** : la tête de
  reconnaissance entraînée sur les activations cachées de chaque version
  n'identifie la bonne version qu'à 0,33 (10 versions, hasard = 0,10), et la
  sonde avec les poids finaux tombe à 0,12. Les versions translatées restent
  trop proches dans l'étage caché, et les poids dérivent à chaque session.
- L'exactitude de la tâche reste stable : 0,878 sur la dernière version, 0,879
  sur la version d'origine (peu d'oubli).
- **Verdict : garder le chiffre cumulatif pour l'unicité des clés ; ne pas
  compter sur la couche de reconnaissance pour distinguer 10 versions proches
  d'un même symbole.**

### 7.4 Banc dur et graines supplémentaires (3 graines, `mesures/hard.json`)

Banc dur (`build_hard_tasks`) : symboles plus proches (`h_sym4_close`), paire
proche à translation 0,35 (`h_sym4_shift`), parité sur 6 bits (`h_parity6`),
suites cycliques sur 8 symboles (`h_cycle8`), somme de deux symboles sur 8
(`h_sum8`), correspondance sur 8 symboles (`h_match8`).

| bras | global | paire 01 |
|---|---|---|
| routeur seul | 0,265 ± 0,051 | 0,402 |
| **clé seule** | **0,669 ± 0,001** | **0,656** |
| somme naïve | 0,317 ± 0,065 | 0,440 |

- Sur les tâches dures, la clé seule reste très supérieure au routeur
  (0,669 contre 0,265) et à la somme naïve (0,317). Les chiffres baissent par
  rapport au banc standard (0,816 → 0,669), comme attendu.
- Marquage sur le banc dur : `all8` routeur 0,265 / pureté 0,315 / tâches 0,692 ;
  `top4` 0,268 / 0,299 / 0,542 ; `contrast4` 0,298 / 0,259 / 0,506. Le marquage
  plus fin ne gagne pas non plus ici (pureté et exactitude des tâches en baisse).
- Les graines 3 et 4 confirment les conclusions du banc standard sur le marquage
  et la fusion.

### 7.5 Fiche de décision mise à jour

| brique | décision après suivi | preuve |
|---|---|---|
| Clé `symbole + chiffre` + tête de reconnaissance | **gardée, seul signal de routage retenu** | 0,816 global / 0,669 banc dur, bat routeur et toute fusion |
| Marquage plus fin (`top4`, `top2`, `contrast4`) | **écarté** | pureté 0,36-0,41 < 0,43 ; exactitude tâches en baisse |
| Marquage pondéré `weighted8` | **option mineure** | +0,021 routeur (5/5 graines), -0,033 exactitude tâches |
| Fusion apprise routeur + clé | **écartée** | -0,056 / -0,013 contre clé seule ; poids appris ≈ 97 % clé |
| Chiffre cumulatif | **retenu** | 10/10 clés distinctes, 0 collision contre 9/10 collisions |
| Reconnaissance fine de versions (>2) | **ne tient pas** | 0,33 sur 10 versions (hasard 0,10) |

### 7.6 Reproduire le suivi

```bash
cd agents/sprint-reconnaissance/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest tests -q
python run_followup.py --exp marking --seeds 0 1 2 3 4
python run_followup.py --exp fusion --seeds 0 1 2 3 4
python run_followup.py --exp keys10 --seeds 0 1 2
python run_followup.py --exp hard --seeds 0 1 2
python aggregate_followup.py
```

Limites du suivi : la calibration de la fusion utilise le jeu d'entraînement des
tâches (même jeu que l'entraînement du modèle, mais séparé du test) ; la
reconnaissance de version utilise des instantanés des activations cachées de
chaque version (pas un vrai flux en ligne) ; toujours aucun chiffre du vrai
P.U.L.S.E. et un seul étage caché de 64 neurones.
