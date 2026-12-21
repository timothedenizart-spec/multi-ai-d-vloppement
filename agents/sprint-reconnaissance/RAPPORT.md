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
| `cumulative` | **0/3** (`T1-1500` → `T1-10500`) | ~~0,715 ± 0,010~~ **0,684 ± 0,037** (corrigé, §10.1) | oui |
| `neuron` | **0/3** (`T1-150` → `T1-300`) | ~~0,712 ± 0,007~~ **0,680 ± 0,035** (corrigé, §10.1) | oui |

> **Correction d'intégrité (§10.1)** : les valeurs 0,715 et 0,712 de ce tableau
> venaient d'une fuite test → entraînement dans `exp_keys` (la tête voyait la moitié
> des exemples de test). Les valeurs corrigées, avec partage strict
> entraînement / test, sont 0,684 et 0,680. Voir §10.1 pour le détail.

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

## 8. Suivi 2 — reconnaître 10 versions proches et porte de confiance

Code : `code/versions_lib.py`, `code/run_followup2.py`,
`code/aggregate_followup2.py`. Mesures : `mesures/versions_normal.json`,
`versions_hard.json`, `gate_tasks.json`, `gate_versions_normal.json`,
`gate_versions_hard.json`, `synthese_followup2.json`. 3 graines (0 à 2), 10 versions
(translations 0 à 2,25), banc normal et banc dur. Aucun temps machine rapporté.

### 8.1 Têtes et représentations pour 10 versions (3 graines)

Même protocole que `keys10` : la tâche 0 est ré-entraînée séquentiellement sur 10
versions ; les activations cachées et les entrées sont capturées à chaque version
(instantané). Une tête est entraînée sur 128 exemples par version et testée sur 96
exemples par version. Hasard = 0,10.

| représentation / tête | banc normal | banc dur |
|---|---|---|
| `linear_hidden` (référence, linéaire sur caché) | 0,330 ± 0,050 | 0,264 ± 0,039 |
| **`mlp_hidden` (2 étages sur caché)** | **0,464 ± 0,027** | **0,332 ± 0,049** |
| `linear_input` (linéaire sur l'entrée brute) | 0,143 ± 0,009 | 0,139 ± 0,014 |
| `linear_input_hidden` (entrée + caché) | 0,326 ± 0,047 | 0,275 ± 0,026 |
| `knn_hidden` (plus proche empreinte de clé, caché) | 0,114 ± 0,018 | 0,140 ± 0,008 |
| `knn_input_hidden` (plus proche empreinte, entrée + caché) | 0,117 ± 0,018 | 0,142 ± 0,008 |

- **`mlp_hidden` (deux étages) est la seule amélioration nette** : 0,464 contre 0,330
  en normal (+0,134, 3 graines sur 3), 0,332 contre 0,264 en dur (+0,068).
- Les représentations avec l'entrée brute n'aident pas (0,143 seul, 0,326 avec le
  caché) : le décalage de version ne se lit pas directement dans l'entrée.
- Le plus proche voisin sur les empreintes de clé (moyennes par version) est au
  niveau du hasard (0,11-0,14) : les empreintes se recouvrent trop.
- **Même avec la meilleure tête, 10 versions ne sont reconnues qu'à 0,46 (normal)
  et 0,33 (dur).** La clé distincte ne rend pas les versions séparables dans
  l'étage caché.

### 8.2 Porte de confiance sur la clé (3 graines)

Seuil choisi sur un jeu séparé (entraînement pour les tâches, moitié entraînement
pour les versions), puis évalué sur le test. Si la confiance (probabilité softmax
maximale) est sous le seuil, on s'abstient et on tombe sur le routeur.

**Paires de tâches proches (tâche 0 / tâche 1, toutes les 6 tâches, 3 graines) :**

| bras | global | paire 01 |
|---|---|---|
| routeur seul | 0,371 | 0,450 |
| clé seule | 0,821 | 0,544 |
| porte de confiance (seuil 0,36) | 0,821 | 0,544 |

- Taux d'abstention : **0,3 %** seulement. La clé est quasi toujours très
  confiante, même quand elle se trompe : la porte ne change rien (0,821 et 0,544
  identiques). Le routeur ne rattrape donc aucune erreur de la paire proche.

**10 versions proches (meilleure tête `mlp_hidden`, seuil de précision visé sur
calibration) :**

| précision visée | banc | seuil moyen | abstention | exactitude acceptée |
|---|---|---|---|---|
| 0,50 | normal | — | 0,583 | 0,536 |
| 0,50 | dur | — | 0,975 | 0,134 |
| 0,80 | normal | 0,99 | **0,978** | 0,243 |
| 0,80 | dur | 1,00 | **1,000** | 0,000 |
| 0,95 | normal | 1,00 | 1,000 | — |
| 0,95 | dur | 1,00 | 1,000 | — |

- **La porte de confiance ne sauve pas la reconnaissance de version** : pour
  viser 80 % de précision sur les versions, elle s'abstient sur 97,8 % (normal) à
  100 % (dur) des entrées. À 50 % de précision visée, elle accepte 42 % des entrées
  en normal avec seulement 0,54 d'exactitude acceptée, et 2,5 % en dur avec 0,13.
  L'exactitude « porte » (abstention comptée comme erreur) tombe à 0,016 en normal.
- Sur les paires de versions adjacentes (les plus proches), même constat : à
  80 % de précision visée, abstention 97,8 % et exactitude acceptée 0,243.
- Le repli sur le routeur ne peut pas donner la version : le routeur ne connaît que
  la tâche (`T1` pour les 10 versions). Il peut au mieux confirmer la tâche, pas la
  version.
- Explication honnête : la tête est surconfiante (softmax) alors que son exactitude
  est basse ; le seuil appris sur calibration doit monter près de 1 pour atteindre
  la précision visée. Note : la tête de la porte est entraînée sur 64 exemples par
  version (au lieu de 128), d'où une base `mlp_hidden` de 0,389 (normal) et 0,264
  (dur) avant porte.

### 8.3 Fiche de décision après suivi 2

| brique | décision | preuve |
|---|---|---|
| Tête `mlp_hidden` (2 étages) pour versions | **retenue comme amélioration** | 0,464 contre 0,330 normal ; 0,332 contre 0,264 dur |
| Entrée brute, entrée + caché, kNN d'empreintes | **écartés** | ≤ 0,33 normal ; kNN ≈ hasard (0,11-0,14) |
| Reconnaissance fiable de 10 versions proches | **ne tient toujours pas** | 0,46 au mieux (normal), 0,33 en dur |
| Porte de confiance sur la clé (tâches) | **écartée** | abstention 0,3 %, aucun gain (0,821 / 0,544 inchangés) |
| Porte de confiance sur versions | **écartée** | abstention 97,8-100 % pour 80 % de précision ; exactitude acceptée 0,24 |

### 8.4 Reproduire le suivi 2

```bash
cd agents/sprint-reconnaissance/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest tests -q
python run_followup2.py --exp versions --bench normal --seeds 0 1 2
python run_followup2.py --exp versions --bench hard --seeds 0 1 2
python run_followup2.py --exp gate_tasks --seeds 0 1 2
python run_followup2.py --exp gate_versions --bench normal --seeds 0 1 2
python run_followup2.py --exp gate_versions --bench hard --seeds 0 1 2
python aggregate_followup2.py
```

Limites : 3 graines, reconnaissance de version évaluée sur des instantanés (pas un
flux en ligne), le repli de la porte sur les versions ne peut pas identifier la
version (le routeur est au niveau tâche), toujours un seul étage caché de 64
neurones et aucun chiffre du vrai P.U.L.S.E.

## 9. Suivi 3 — portes non-softmax, séparation dans la couche, capacité

Code : `code/layer_sep.py`, `code/run_followup3.py`,
`code/aggregate_followup3.py`. Mesures : `mesures/gates_normal.json`,
`gates_hard.json`, `sep_normal.json`, `sep_hard.json`, `capacity_normal.json`,
`capacity_hard.json`, `synthese_followup3.json`. 3 graines (0 à 2), 10 versions,
banc normal et banc dur, 1 thread, 1 processus, aucun temps machine rapporté.

### 9.1 Portes fondées sur un autre signal que le softmax (3 graines)

Tête MLP à deux étages entraînée sur 128 exemples par version, seuil appris sur
64 exemples de calibration séparés, mesuré sur 96 exemples de test par version.
Signaux testés : `softmax_max` (référence), `margin_prob` (p1 − p2),
`margin_logit` (l1 − l2), `max_logit` (énergie), `neg_entropy` (−entropie),
`ensemble_max_prob` et `ensemble_vote` (ensemble de 5 MLP sur sous-échantillons
aléatoires à 80 %). Exactitude simple de la tête MLP (sans porte) : **0,464** en
normal, **0,332** en dur (moyenne 3 graines, même protocole que le §8.1).

**Banc normal** — exactitude sur les entrées acceptées / taux d'abstention :

| signal | couverture 100 % | abstention 50 % | abstention 75 % | exactitude « porte » à 50 % (abstention = erreur) |
|---|---|---|---|---|
| `softmax_max` | 0,464 | 0,585 | 0,695 | 0,297 |
| `margin_prob` | 0,464 | 0,572 | 0,693 | 0,293 |
| `margin_logit` | 0,464 | 0,563 | 0,693 | 0,297 |
| `max_logit` | 0,464 | 0,568 | 0,666 | 0,291 |
| `neg_entropy` | 0,464 | 0,587 | 0,702 | 0,286 |
| **`ensemble_max_prob`** | **0,491** | **0,635** | **0,753** | **0,330** |
| `ensemble_vote` | 0,479 | 0,531 | 0,639 | 0,422 |

**Banc dur** :

| signal | couverture 100 % | abstention 50 % | abstention 75 % | exactitude « porte » à 50 % |
|---|---|---|---|---|
| `softmax_max` | 0,332 | 0,409 | 0,453 | 0,205 |
| `margin_prob` | 0,332 | 0,405 | 0,456 | 0,201 |
| `margin_logit` | 0,332 | 0,399 | 0,440 | 0,199 |
| `max_logit` | 0,332 | 0,411 | 0,489 | 0,200 |
| `neg_entropy` | 0,332 | 0,410 | 0,468 | 0,210 |
| **`ensemble_max_prob`** | **0,349** | **0,449** | **0,529** | **0,221** |
| `ensemble_vote` | 0,341 | 0,398 | 0,465 | 0,259 |

- **Les portes améliorent la précision sur le sous-ensemble accepté** : en normal,
  à 50 % d'abstention, toutes dépassent 0,46 (0,53 à 0,64) ; à 75 %, 0,64 à 0,75.
  En dur, aucune ne dépasse 0,46 à 50 % d'abstention (0,40-0,45), mais
  `ensemble_max_prob` la dépasse à 75 % (0,529).
- **Mais l'exactitude globale avec abstention comptée comme erreur baisse**
  toujours (0,29-0,42 normal, 0,20-0,26 dur à 50 % d'abstention) : la porte
  échange de la couverture contre de la précision, elle ne rend pas plus de bonnes
  réponses au total.
- **Le meilleur signal est `ensemble_max_prob`** : l'ensemble de 5 têtes dépasse
  déjà la tête simple à couverture 100 % (0,491 contre 0,464 en normal ; 0,349
  contre 0,332 en dur) et donne la meilleure précision acceptée aux deux bancs.
  Les marges et l'énergie font à peu près aussi bien que le softmax ; le vote dur
  (`ensemble_vote`) s'abstient moins et est moins précis.
- **Verdict : une porte dépasse 0,46 sur les entrées acceptées (et l'ensemble à
  couverture 100 %), mais aucune ne dépasse 0,46 en exactitude globale avec
  abstention.** L'ensemble de 5 têtes est la seule amélioration nette de cette
  partie.

### 9.2 Séparation des versions dans la couche (3 graines)

Modes : `base` (ré-entraînement normal), `aux_ce` (perte auxiliary CE de version,
poids 0,3, têtes et couche entraînées conjointement avec rejeu des versions
précédentes), `contrastive` (perte SuperCon entre versions, température 0,1,
poids 0,3). Testé aussi : normalisation des marques avant la tête (L2 ou z-score)
sur la couche de base.

| banc / mode | exactitude version | version, marques L2 | version, marques z-score | exactitude tâches (6) | routage clé global | écart version vs base | graines meilleures |
|---|---|---|---|---|---|---|---|
| normal `base` | 0,464 ± 0,027 | 0,397 | 0,398 | 0,760 ± 0,025 | 0,820 | — | — |
| normal `aux_ce` | **0,518 ± 0,052** | 0,433 | 0,471 | 0,746 ± 0,025 | 0,818 | +0,055 | 2/3 |
| normal `contrastive` | 0,436 ± 0,049 | 0,377 | 0,375 | 0,755 ± 0,025 | 0,816 | -0,028 | 0/3 |
| dur `base` | 0,332 ± 0,049 | 0,292 | 0,306 | 0,699 ± 0,013 | 0,672 | — | — |
| dur `aux_ce` | **0,344 ± 0,077** | 0,322 | 0,336 | 0,688 ± 0,015 | 0,681 | +0,012 | 1/3 |
| dur `contrastive` | 0,331 ± 0,024 | 0,292 | 0,310 | 0,694 ± 0,016 | 0,673 | -0,001 | 1/3 |

- **`aux_ce` (perte auxiliaire de version) améliore un peu la version en normal**
  (+0,055 en moyenne, 2 graines sur 3, mais graine 2 en baisse et écart entre
  graines 0,052) ; en dur le gain est quasi nul (+0,012, 1/3).
- **La perte contrastive n'aide pas** (-0,028 en normal, -0,001 en dur).
- **Normaliser les marques avant la tête dégrade** la reconnaissance de version
  (0,397 et 0,398 contre 0,464 en normal ; 0,292 et 0,306 contre 0,332 en dur).
- **Le global des tâches ne s'effondre pas** : exactitude des 6 tâches 0,746-0,760
  (normal) et 0,688-0,699 (dur), routage clé global 0,816-0,820 et 0,672-0,681,
  stables dans tous les modes (baisse ≤ 0,014 sur les tâches).
- **Verdict : la séparation dans la couche n'apporte qu'un gain faible et
  incertain (aux_ce).**

### 9.3 Capacité : 64 contre 256 neurones (3 graines)

Pour séparer la capacité totale de la taille de l'espace de travail par tâche :
`h64_ws8` (référence), `h256_ws8` (256 neurones, même espace de travail 8) et
`h256_ws32` (256 neurones, espace de travail 32, même proportion qu'en 64).

| banc / modèle | exactitude version | exactitude tâches (6) | routage clé global |
|---|---|---|---|
| normal `h64_ws8` | 0,464 ± 0,027 | 0,760 ± 0,025 | 0,820 |
| normal `h256_ws8` | 0,373 ± 0,030 | 0,746 ± 0,013 | 0,823 |
| normal `h256_ws32` | **0,545 ± 0,043** | **0,910 ± 0,024** | 0,822 |
| dur `h64_ws8` | 0,332 ± 0,049 | 0,699 ± 0,013 | 0,672 |
| dur `h256_ws8` | 0,291 ± 0,073 | 0,664 ± 0,007 | 0,709 |
| dur `h256_ws32` | **0,410 ± 0,047** | **0,801 ± 0,032** | 0,694 |

- **Augmenter la capacité seule (256 neurones, même espace de travail 8) ne
  marque pas, voire diminue** : version -0,091 en normal (0/3 graines) et -0,041
  en dur (1/3) ; tâches -0,014 et -0,035.
- **Avec un espace de travail plus large (32 neurones marqués par tâche), tout
  monte** : version +0,081 en normal et +0,078 en dur (3/3 graines), tâches
  +0,151 et +0,103. Le routage clé global reste stable (0,822 et 0,694).
- **Pourtant la version reste à 0,55 (normal) et 0,41 (dur)**, loin d'une
  reconnaissance fiable.
- **Verdict : le problème vient surtout de la représentation (nombre de neurones
  dédiés à la tâche/version), pas de la capacité brute ni seulement de la tête.**
  Plus de neurones marqués par tâche aide la version et la tâche ; la capacité
  totale seule non.

### 9.4 Fiche de décision après suivi 3

| brique | décision | preuve |
|---|---|---|
| Ensemble de 5 têtes MLP | **retenu comme amélioration** | 0,491 contre 0,464 normal ; 0,349 contre 0,332 dur |
| Porte par marge / énergie / entropie / vote | **à peu près équivalente au softmax** | précision acceptée à 50 % d'abstention : 0,53-0,59 normal, 0,40-0,41 dur |
| Porte quel que soit le signal | **ne dépasse pas 0,46 en exactitude globale** | abstention comptée erreur : 0,20-0,42 |
| `aux_ce` (perte auxiliaire de version) | **gain faible, incertain** | +0,055 normal (2/3), +0,012 dur (1/3) |
| Perte contrastive | **écartée** | -0,028 normal, -0,001 dur |
| Normalisation des marques (L2, z-score) | **écartée** | -0,05 à -0,07 points de version |
| Capacité 256 sans changer l'espace de travail | **écartée** | version -0,091 normal (0/3) |
| Espace de travail 32 neurones marqués par tâche | **retenu** | version +0,081 / +0,078 (3/3), tâches +0,151 / +0,103 |

### 9.5 Reproduire le suivi 3

```bash
cd agents/sprint-reconnaissance/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest tests -q
python run_followup3.py --exp gates --bench normal --seeds 0 1 2
python run_followup3.py --exp gates --bench hard --seeds 0 1 2
python run_followup3.py --exp sep --bench normal --seeds 0 1 2
python run_followup3.py --exp sep --bench hard --seeds 0 1 2
python run_followup3.py --exp capacity --bench normal --seeds 0 1 2
python run_followup3.py --exp capacity --bench hard --seeds 0 1 2
python aggregate_followup3.py
```

Limites : 3 graines, 10 versions synthétiques en translation le long d'une seule
direction, instantanés de l'étage caché, un seul étage caché ; l'effet de
l'espace de travail 32 est mesuré sur un seul jeu de tâches ; aucun chiffre du
vrai P.U.L.S.E.

## 10. Suivi 4 — correction de la fuite et grille d'espace de travail

Code modifié : `code/run_sprint.py` (`exp_keys`), `code/run_followup3.py`
(`exp_wsgrid`), `code/layer_sep.py` (`model_params`),
`code/aggregate_followup3.py`. Mesures : `mesures/keys.json` et `synthese.json`
(repassés), `mesures/keys10.json` (repassé), `mesures/wsgrid_normal.json`,
`wsgrid_hard.json`, `synthese_followup3.json`. 3 graines, 1 thread, 1 processus,
aucune mesure de temps machine.

### 10.1 Correction de la fuite dans `exp_keys` (2 versions)

**Défaut trouvé** : dans `run_sprint.py` `exp_keys`, la tête de reconnaissance était
entraînée sur `old_test_x[:128]` et `new_task.test_x[:128]`, puis évaluée sur
`old_test_x` et `new_task.test_x` entiers (256 exemples chacun). **50 % des exemples
de test servaient donc à l'entraînement.**

**Correction** : la tête est maintenant entraînée sur `tasks[0].train_x[:256]` et
`new_task.train_x[:256]`, et évaluée sur les 256 exemples de test de chaque
version. Les deux versions utilisent des tirages séparés pour l'entraînement et le
test (vérifié par le test `test_train_and_test_rows_are_disjoint`). Il n'y a pas de
seuil dans cette expérience (exactitude seulement).

| règle de chiffre | collisions | version avant (fuite) | version après (propre) | écart | tâche v0 / nouvelle |
|---|---|---|---|---|---|
| `session` | 3/3 | 0,500 ± 0,000 | 0,500 ± 0,000 | 0,000 | 0,832 / 0,858 |
| `cumulative` | 0/3 | 0,715 ± 0,010 | **0,684 ± 0,037** | **-0,031** | 0,832 / 0,858 |
| `neuron` | 0/3 | 0,712 ± 0,007 | **0,680 ± 0,035** | **-0,032** | 0,832 / 0,858 |

Détail par graine (cumulatif) : 0,717 → 0,703 ; 0,705 → 0,641 ; 0,725 → 0,707.

**Ce qui change** : la reconnaissance de version à 2 versions baisse d'environ 0,03
(0,715 → 0,684 ; 0,712 → 0,680). Elle reste nettement au-dessus du hasard (0,50)
mais l'écart entre graines augmente (0,037 contre 0,010).

**Ce qui ne bouge pas** :
- collisions : 3/3 pour `session`, 0/3 pour `cumulative` et `neuron` (inchangé) ;
- exactitude des tâches : 0,832 (ancienne) / 0,858 (nouvelle) (inchangée) ;
- **10 versions (`keys10`)** : repassé avec le même protocole, chiffres identiques
  (déterministes) — 10/10 clés distinctes, 0 collision, reconnaissance de version
  0,332 (cumulatif) / 0,336 (par neurone) / 0,100 (session, hasard), sonde finale
  0,124, tâche 0,878 / 0,879. `keys10` n'avait pas de fuite : sa tête était déjà
  entraînée sur `train_x` et testée sur `test_x`.
- **Audit des autres expériences** : toutes séparent `train_x` (et pour les portes,
  fit 128 + calibration 64 pris dans `train_x`) de `test_x` : `versions_normal/hard`,
  `gates_normal/hard`, `sep_normal/hard`, `capacity_normal/hard`, routage clé global
  (`global_metrics`). Aucun exemple de test n'est utilisé pour l'entraînement ou la
  calibration. Leurs chiffres ne changent pas.

### 10.2 Grille d'espace de travail par tâche (3 graines)

`ws` = neurones marqués par tâche ; `H = 8 × ws` (6 tâches × ws = 75 % de H, il
reste 25 % de neurones non marqués pour la règle des 25 % de voisins).
`params = 41·H + 24` (W_in, b_in, W_out, b_out). Pendant l'entraînement d'une tâche,
`ws + 25 %` neurones sont actifs (10, 20, 40, 80). Steps et lots identiques
(150 pas, lot 64) à tous les points.

**Banc normal**

| ws | H | params | neurones marqués (6 tâches) | version | tâches (6) | routage clé global |
|---|---|---|---|---|---|---|
| 8 | 64 | 2 648 | 48 | 0,464 ± 0,027 | 0,760 ± 0,025 | 0,820 |
| 16 | 128 | 5 272 | 96 | 0,447 ± 0,041 | 0,858 ± 0,024 | 0,826 |
| 32 | 256 | 10 520 | 192 | 0,545 ± 0,043 | 0,910 ± 0,024 | 0,822 |
| 64 | 512 | 21 016 | 384 | **0,664 ± 0,050** | **0,911 ± 0,030** | 0,817 |

**Banc dur**

| ws | H | params | neurones marqués (6 tâches) | version | tâches (6) | routage clé global |
|---|---|---|---|---|---|---|
| 8 | 64 | 2 648 | 48 | 0,332 ± 0,049 | 0,699 ± 0,013 | 0,672 |
| 16 | 128 | 5 272 | 96 | 0,345 ± 0,026 | 0,743 ± 0,012 | 0,693 |
| 32 | 256 | 10 520 | 192 | 0,410 ± 0,047 | 0,801 ± 0,032 | 0,694 |
| 64 | 512 | 21 016 | 384 | **0,444 ± 0,041** | **0,852 ± 0,020** | 0,697 |

- **La reconnaissance de version monte avec l'espace de travail**, surtout après 16 :
  en normal 0,447 → 0,545 → 0,664 entre ws 16, 32 et 64 (3 graines sur 3 à chaque
  palier) ; en dur 0,345 → 0,410 → 0,444.
- **L'exactitude des tâches sature vers ws 32 en normal** (0,910 → 0,911) ; en dur
  elle continue de monter jusqu'à 0,852 à ws 64. Aucune perte de tâche à ws 32.
- **Le routage par clé global reste stable** : 0,812-0,831 en normal, 0,672-0,706
  en dur sur toute la grille. Le gain de version n'est donc pas payé par une perte
  de tâche ni de routage.
- **Coût** : ×8 de paramètres (2 648 → 21 016), ×8 de neurones cachés (64 → 512),
  ×8 de neurones marqués (48 → 384). À pas et lots fixes, le calcul par pas croît
  proportionnellement à H (neurones 64 → 512). Sans changement de protocole, seule
  cette échelle est rapportée (aucun temps machine mesuré).
- **Même à ws 64, la version reste à 0,664 (normal) et 0,444 (dur)** : pas encore un
  niveau utilisable (l'écart avec 1,0 reste grand ; hasard 0,10).

### 10.3 Verdict après correction et grille

**Ce qui change après correction de la fuite**
- 2 versions : reconnaissance de version `cumulative` 0,715 → 0,684, `neuron`
  0,712 → 0,680 (-0,03, l'écart entre graines triple). Les chiffres cités dans
  §2.4 sont corrigés ; plus aucun chiffre de version à 2 versions ne repose sur des
  exemples de test vus à l'entraînement.
- Rien d'autre : 10 versions et toutes les autres expériences étaient propres.

**Où l'espace de travail sature**
- Exactitude des tâches : saturation vers ws 32 en normal (0,910), ws 64 continue
  en dur (0,852).
- Version : **pas de saturation franche** entre 8 et 64 ; le gain est fort entre 16
  et 64 en normal (+0,22), plus faible en dur (+0,10), et le coût double à chaque
  palier (×8 au total).
- Global et routage clé : stables sur toute la grille, aucun compromis mesuré.

**Ce qui reste non résolu**
- La reconnaissance de 10 versions proches : 0,664 au mieux en normal avec 512
  neurones, 0,444 en dur. Ça monte avec la représentation, ça ne suffit pas.
- Un seul étage caché, versions synthétiques translatées le long d'une seule
  direction, 3 graines ; aucun chiffre du vrai P.U.L.S.E.

### 10.4 Reproduire le suivi 4

```bash
cd agents/sprint-reconnaissance/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest tests -q
python run_sprint.py --exp keys --seeds 0 1 2
python run_followup.py --exp keys10 --seeds 0 1 2
python aggregate.py
python run_followup3.py --exp wsgrid --bench normal --seeds 0 1 2
python run_followup3.py --exp wsgrid --bench hard --seeds 0 1 2
python aggregate_followup3.py
```

## 11. Suivi 5 — matrice versions × espace de travail, multi-directions, tête à deux étages

Code : `code/run_followup5.py`, `code/aggregate_followup5.py`. Mesures :
`mesures/matrix_normal_ws{16,32,64}.json`, `matrix_hard_ws{16,32,64}.json`,
`variants_normal.json`, `variants_hard.json`, `head2_normal.json`,
`head2_hard.json`, `synthese_followup5.json`. 3 graines (0 à 2), 1 thread,
1 processus, aucun temps machine rapporté.

### 11.1 Matrice nombre de versions × espace de travail (3 graines)

`ws` = neurones marqués par tâche, `H = 8 × ws`. Exactitude de version de la tête
MLP à un étage caché (128 exemples d'entraînement par version, 96 de test).
Entre parenthèses : excédent au-dessus du hasard (`1/n`).

**Banc normal**

| ws | 3 versions (hasard 0,33) | 5 versions (hasard 0,20) | 10 versions (hasard 0,10) |
|---|---|---|---|
| 16 | 0,742 ± 0,025 (+0,41) | 0,610 ± 0,056 (+0,41) | 0,447 ± 0,041 (+0,35) |
| 32 | 0,713 ± 0,039 (+0,38) | 0,638 ± 0,008 (+0,44) | 0,545 ± 0,043 (+0,44) |
| 64 | 0,696 ± 0,218 (+0,36) | 0,705 ± 0,011 (+0,50) | 0,664 ± 0,050 (+0,56) |

**Banc dur**

| ws | 3 versions (hasard 0,33) | 5 versions (hasard 0,20) | 10 versions (hasard 0,10) |
|---|---|---|---|
| 16 | 0,509 ± 0,123 (+0,18) | 0,438 ± 0,034 (+0,24) | 0,345 ± 0,026 (+0,25) |
| 32 | 0,586 ± 0,094 (+0,25) | 0,486 ± 0,072 (+0,29) | 0,410 ± 0,047 (+0,31) |
| 64 | 0,620 ± 0,094 (+0,29) | 0,550 ± 0,038 (+0,35) | 0,444 ± 0,041 (+0,34) |

- **L'exactitude absolue baisse avec le nombre de versions** à espace de travail fixé
  (normal ws 32 : 0,713 → 0,638 → 0,545 ; dur ws 32 : 0,586 → 0,486 → 0,410).
  Mais **l'excédent au-dessus du hasard reste à peu près constant ou monte**
  (normal ws 32 : +0,38 → +0,44 → +0,44 ; ws 64 : +0,36 → +0,50 → +0,56 ; dur
  ws 64 : +0,29 → +0,35 → +0,34). La baisse vient donc surtout du plancher du
  hasard qui monte, pas d'une perte de signal.
- **L'espace de travail augmente le signal**, surtout en dur : à 10 versions,
  +0,25 (ws 16) → +0,31 (ws 32) → +0,34 (ws 64) ; en normal +0,35 → +0,44 → +0,56.
- **Tâches et routage clé stables** sur toute la matrice (à 10 versions : normal
  tâches 0,858 / 0,910 / 0,911, clé 0,826 / 0,822 / 0,817 ; dur tâches 0,743 /
  0,801 / 0,852, clé 0,693 / 0,694 / 0,697). Les valeurs à 3 et 5 versions sont
  dans les mêmes marges (tâches 0,82-0,89 normal, 0,73-0,78 dur à ws 16 ; 0,89-0,95
  et 0,77-0,88 aux ws plus larges).
- **Plafond** : même à 3 versions, l'exactitude ne dépasse pas 0,74 ; à 10 versions
  le plafond est 0,664 (normal) et 0,444 (dur). Ce n'est donc pas seulement le
  nombre de versions qui bloque.

### 11.2 Changer un bloc de poids différent / plusieurs directions (ws 32, 3 graines)

`single_shift` = traduction le long d'une seule direction (référence) ;
`multi_dir` = chaque version translate le long d'une direction distincte (banque de
16 directions unitaires de même norme 0,45) ; `block` = traduction simple mais
ré-entraînement d'un bloc tournant de neurones marqués différent à chaque version
(3 blocs).

| banc / variante | exactitude version | écart vs `single_shift` | graines meilleures | tâches (6) | routage clé |
|---|---|---|---|---|---|
| normal `single_shift` | 0,545 ± 0,043 | — | — | 0,910 | 0,822 |
| normal `multi_dir` | **0,631 ± 0,009** | **+0,086** | **3/3** | 0,909 | 0,820 |
| normal `block` | 0,576 ± 0,064 | +0,031 | 3/3 | 0,911 | 0,817 |
| dur `single_shift` | 0,410 ± 0,047 | — | — | 0,801 | 0,694 |
| dur `multi_dir` | **0,502 ± 0,044** | **+0,092** | **3/3** | 0,798 | 0,692 |
| dur `block` | 0,408 ± 0,081 | -0,001 | 2/3 | 0,806 | 0,692 |

- **Plusieurs directions de changement aident nettement** : +0,086 en normal et
  +0,092 en dur, sur 3 graines sur 3, sans perte de tâche ni de routage clé.
- **Changer un bloc de poids différent seul n'aide presque pas** : +0,031 en normal
  (3/3 mais faible), -0,001 en dur (2/3, forte variance).
- Même dans le meilleur cas (`multi_dir`, ws 32), la version reste à 0,63 / 0,50 :
  toujours loin d'être utilisable.

### 11.3 Tête à deux étages cachés à ws 32 (3 graines)

| banc | `mlp1_64` (référence) | `mlp2_128_64` (2 étages cachés) | écart | graines meilleures |
|---|---|---|---|---|
| normal | 0,545 ± 0,043 | 0,578 ± 0,029 | +0,033 | 2/3 |
| dur | 0,410 ± 0,047 | 0,381 ± 0,028 | -0,029 | 1/3 |

Gain léger en normal, perte en dur : **non retenu**. La tête n'est pas le facteur
limitant.

### 11.4 Verdict final du sprint

**Facteur limitant de la reconnaissance de version**
- **Ce n'est pas la tête** : deux étages cachés ne donnent pas de gain stable
  (+0,033 normal, -0,029 dur).
- **Ce n'est pas la capacité brute** : déjà mesuré au §9 (256 neurones sans plus
  d'espace de travail : -0,091).
- **Ce n'est pas d'abord le nombre de versions** : l'exactitude absolue baisse avec
  n, mais l'excédent au-dessus du hasard reste stable ou monte ; à 3 versions le
  plafond n'est déjà que 0,74.
- **C'est la représentation de la version dans la couche** : combien de neurones
  portent la tâche (ws : +0,13 d'excédent en dur de ws 16 à 64 à 10 versions) et
  surtout **si les changements vont dans des directions différentes**
  (`multi_dir` : +0,09 sur les deux bancs, 3/3 graines). Quand tout est une
  translation le long d'une seule direction, les versions se superposent dans
  l'étage caché.
- **Reste non résolu** : même au meilleur réglage testé séparément (ws 64 ou
  `multi_dir` ws 32), la reconnaissance de version atteint 0,66 (normal) / 0,50
  (dur) au maximum ; le croisement ws 64 × multi_dir n'a pas été mesuré.

**Ce que je recommande de tester ensuite sur le vrai socle v6**
1. Mesurer la reconnaissance de version sur v6 avec le partage strict
   entraînement / calibration / test, sur des modifications réelles du socle
   (plusieurs blocs/directions de changement, pas une seule translation) et avec
   la clé cumulée.
2. Tester une représentation dédiée à la version : canaux de version, empreintes
   par version pour une recherche du plus proche voisin (nos kNN sur empreintes
   moyennes étaient au hasard, mais sur v6 avec des changements multi-directions
   les empreintes seront plus séparées), ou normalisation par version.
3. Garder le chiffre cumulatif pour l'unicité des clés (propriété vérifiée) et
   **ne pas investir** dans : têtes plus profondes, portes softmax/marge/énergie,
   perte contrastive, normalisation L2/z-score, capacité brute seule, fusion
   apprise.
4. Mesurer le compromis coût/bénéfice de ws 32 et ws 64 sur le vrai P14 (×8 de
   paramètres entre 64 et 512 neurones) et refaire `aux_ce` (léger gain en normal)
   avec plus de 3 graines.

### 11.5 Reproduire le suivi 5

```bash
cd agents/sprint-reconnaissance/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest tests -q
python run_followup5.py --exp variants --bench normal --seeds 0 1 2
python run_followup5.py --exp variants --bench hard --seeds 0 1 2
python run_followup5.py --exp head2 --bench normal --seeds 0 1 2
python run_followup5.py --exp head2 --bench hard --seeds 0 1 2
# matrice : un appel par ws pour rester sous 5 min
python run_followup5.py --exp matrix --bench normal --ws 16 --seeds 0 1 2
python run_followup5.py --exp matrix --bench normal --ws 32 --seeds 0 1 2
python run_followup5.py --exp matrix --bench normal --ws 64 --seeds 0 1 2
python run_followup5.py --exp matrix --bench hard --ws 16 --seeds 0 1 2
python run_followup5.py --exp matrix --bench hard --ws 32 --seeds 0 1 2
python run_followup5.py --exp matrix --bench hard --ws 64 --seeds 0 1 2
python aggregate_followup5.py
```

Limites : 3 graines, versions synthétiques, un seul étage caché, la variante
`multi_dir` n'a été testée qu'à ws 32, le croisement ws 64 × `multi_dir` reste à
faire, aucun chiffre du vrai socle v6.

## 12. Suivi 6 — croisement ws 64 × multi_dir et canaux dédiés à la version

Code : `code/run_followup6.py`, `code/aggregate_followup6.py`. Mesures :
`mesures/cross_normal.json`, `cross_hard.json`, `rep_normal.json`, `rep_hard.json`,
`synthese_followup6.json`. 3 graines (0 à 2), 1 thread, 1 processus, aucun temps
machine rapporté.

### 12.1 Croisement ws 64 × `multi_dir` (3 graines)

`ws 64` = 64 neurones marqués par tâche, `H = 512`, `params = 21 016`
(×8 par rapport à ws 8 qui a 2 648 paramètres).

| banc / variante | exactitude version | écart vs `single_shift` | graines meilleures | tâches (6) | routage clé |
|---|---|---|---|---|---|
| normal `single_shift` | 0,664 ± 0,050 | — | — | 0,911 | 0,817 |
| normal `multi_dir` | **0,682 ± 0,016** | +0,017 | 2/3 | 0,913 | 0,816 |
| dur `single_shift` | 0,444 ± 0,041 | — | — | 0,852 | 0,697 |
| dur `multi_dir` | **0,565 ± 0,030** | **+0,121** | **3/3** | 0,848 | 0,699 |

- **La reconnaissance de version ne dépasse pas 0,70** : 0,682 en normal (moyenne
  3 graines, maximum par graine 0,699 ; une graine de `single_shift` atteint 0,717),
  0,565 en dur. Le croisement n'atteint pas le seuil de 0,70.
- En normal, le gain de `multi_dir` sur `single_shift` à ws 64 est faible (+0,017,
  2/3 graines) alors qu'il était de +0,086 à ws 32 : à ws 64 la traduction simple
  était déjà à 0,664. En dur, le croisement ajoute +0,121 (3/3).
- **Coût** : 21 016 paramètres (×8 contre ws 8, ×2 contre ws 32) et H = 512
  neurones cachés. Tâches et routage clé restent stables (0,91 / 0,82 normal,
  0,85 / 0,70 dur).
- **Verdict : le croisement n'atteint pas 0,70 et coûte 8× les paramètres du
  réglage ws 8 pour un gain partiel (surtout en dur).**

### 12.2 Représentation dédiée à la version à ws 32 (3 graines)

`ws 32` (`H = 256`, `params = 10 520`). Quatre variantes de la tête MLP (même
entraînement du modèle, même partage strict : entraînement sur `train_x`, test sur
`test_x`) :
- `baseline_mlp` : MLP sur les 256 activations cachées (référence 0,545 / 0,410) ;
- `version_channels_logits` : on ajoute 10 canaux = logits d'une sonde linéaire de
  version (entraînée sur le train uniquement) avant la tête MLP ;
- `version_channels_probs` : idem avec les probabilités softmax des 10 versions ;
- `fingerprint_sim` : on ajoute 10 canaux = similarité cosinus avec les empreintes
  moyennes de chaque version (calculées sur le train) ;
- `fingerprint_sim_only` : ces 10 canaux seuls, sans les activations cachées.

| banc / méthode | exactitude version | écart vs baseline | graines meilleures |
|---|---|---|---|
| normal `baseline_mlp` | 0,545 ± 0,043 | — | — |
| normal `version_channels_logits` | **0,649 ± 0,008** | **+0,104** | **3/3** |
| normal `version_channels_probs` | 0,626 ± 0,013 | +0,081 | 3/3 |
| normal `fingerprint_sim` | 0,563 ± 0,047 | +0,018 | 2/3 |
| normal `fingerprint_sim_only` | 0,097 ± 0,017 | -0,448 | 0/3 |
| dur `baseline_mlp` | 0,410 ± 0,047 | — | — |
| dur `version_channels_logits` | **0,503 ± 0,038** | **+0,094** | **3/3** |
| dur `version_channels_probs` | 0,445 ± 0,066 | +0,036 | 2/3 |
| dur `fingerprint_sim` | 0,406 ± 0,051 | -0,004 | 1/3 |
| dur `fingerprint_sim_only` | 0,117 ± 0,005 | -0,292 | 0/3 |

- **Les canaux de version (logits de la sonde) sont le meilleur levier de la
  partie** : +0,104 en normal et +0,094 en dur, sur 3 graines sur 3, avec un écart
  entre graines faible (0,008 normal). C'est cohérent avec le diagnostic : donner
  à la tête une représentation qui sépare les versions.
- Les probabilités softmax sont moins bonnes que les logits (+0,081 / +0,036).
  L'empreinte par similarité seule ne suffit pas (0,097 / 0,117 ≈ hasard) ;
  ajoutée aux activations elle n'apporte presque rien en dur (-0,004).
- **Tâches et routage clé inchangés** : 0,910 / 0,822 en normal, 0,801 / 0,694 en
  dur (même modèle, seuls les canaux de la tête changent).
- **Même avec les canaux de version, on reste à 0,649 (normal) / 0,503 (dur)** :
  pas un niveau utilisable.

### 12.3 Verdict final du sprint

**Prêt pour l'intégration**
- Clé `symbole + chiffre` avec chiffre **cumulatif** (10/10 clés distinctes, 0
  collision) et tête de reconnaissance sur la clé (le seul signal de routage
  retenu, 0,816 global sur le banc standard).
- Grille d'espace de travail : `ws` 32 suffit pour saturer l'exactitude des tâches
  (0,910 normal), le routage clé reste stable (0,82 / 0,69). ws 64 n'apporte que
  +0,12 de version en dur pour ×8 de paramètres.
- Canaux de version pour la tête (sonde de version entraînée sur le train) :
  +0,10 de reconnaissance de version sur les deux bancs, 3/3 graines, sans coût
  sur le modèle ni sur les tâches.
- Changements multi-directions : le cas réaliste (plusieurs directions de
  changement de poids) se reconnaît mieux que la translation simple (+0,09 à ws 32,
  +0,12 en dur à ws 64).

**Ce qui reste non résolu**
- La reconnaissance fiable de 10 versions proches : plafond mesuré **0,682** (normal,
  ws 64 × multi_dir) et **0,565** (dur) ; avec canaux de version à ws 32 : 0,649 /
  0,503. Le seuil de 0,70 n'est atteint en moyenne sur aucun réglage.
- Les leviers écartés : têtes plus profondes, portes (softmax, marge, énergie,
  entraînement, vote), fusion apprise, perte contrastive, normalisation des marques,
  capacité brute seule, kNN d'empreintes.
- Aucun chiffre du vrai socle v6 / P14 : tout est mesuré sur des tâches synthétiques
  à un seul étage caché, 3 graines.
- Prochaine étape recommandée sur v6 : combiner `multi_dir` réel (plusieurs blocs
  ou directions de changement) + canaux de version + ws 32, avec partage strict
  entraînement / calibration / test, et mesurer version, tâches et routage clé
  ensemble.

### 12.4 Reproduire le suivi 6

```bash
cd agents/sprint-reconnaissance/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest tests -q
python run_followup6.py --exp cross --bench normal --seeds 0 1 2
python run_followup6.py --exp cross --bench hard --seeds 0 1 2
python run_followup6.py --exp rep --bench normal --seeds 0 1 2
python run_followup6.py --exp rep --bench hard --seeds 0 1 2
python aggregate_followup6.py
```

## 14. Suivi 8 — consolidation à 10 graines et ordres de tâches

Code : `code/run_followup7.py` (option `--order`), `code/aggregate_followup8.py`.
Mesures : `mesures/cross_rep_normal_n10.json`, `cross_rep_hard_n10.json`,
`cross_rep_{normal,hard}_o_perm1.json`, `cross_rep_{normal,hard}_o_reverse.json`,
`synthese_followup8.json`. Réglage retenu : ws 32 (`H = 256`, 10 520 paramètres),
`multi_dir` + canaux de version logits. 1 thread, 1 processus, aucun temps machine.

### 14.1 Dix graines (seeds 0 à 9)

| banc / méthode | exactitude version | écart vs `multi_dir` seul | graines où le gain > 0 | min / max | tâches (6) | routage clé |
|---|---|---|---|---|---|---|
| normal `multi_dir` seul | 0,626 ± 0,023 | — | — | 0,589 / 0,659 | 0,902 | 0,822 |
| normal **`+ canaux (logits)`** | **0,705 ± 0,027** | **+0,079** | **10/10** | 0,649 / 0,736 | 0,903 | 0,822 |
| dur `multi_dir` seul | 0,490 ± 0,033 | — | — | 0,441 / 0,552 | 0,805 | 0,696 |
| dur **`+ canaux (logits)`** | **0,560 ± 0,035** | **+0,070** | **10/10** | 0,507 / 0,620 | 0,805 | 0,697 |

- **10 graines sur 10 montrent un gain positif** sur les deux bancs : +0,079 en
  normal, +0,070 en dur. C'est le résultat le plus solide du sprint pour le
  croisement.
- **En normal, la moyenne passe juste au-dessus de 0,70** : 0,705 ± 0,027
  (min 0,649, max 0,736). 7 graines sur 10 sont au-dessus de 0,70 (0,701, 0,710,
  0,711, 0,714, 0,721, 0,733, 0,736) ; 3 sont en dessous (0,698, 0,674, 0,649).
  Le seuil est donc franchi de peu, pas nettement.
- **En dur, le niveau reste 0,560 ± 0,035** : le gain est réel (10/10) mais la
  reconnaissance de version reste nettement non fiable (max 0,620).
- **Tâches et routage clé stables** : 0,903 / 0,822 en normal, 0,805 / 0,697 en dur
  (même modèle, seuls les canaux changent).

### 14.2 Ordres de tâches (3 graines, seeds 0 à 2)

Trois ordres d'entraînement des 6 tâches : `natural` (0,1,2,3,4,5),
`perm1` (2,0,4,1,5,3), `reverse` (5,4,3,2,1,0). Les versions restent celles de la
même tâche de référence.

| banc / ordre | `multi_dir` seul | `+ canaux (logits)` | écart | graines meilleures | tâches | routage clé |
|---|---|---|---|---|---|---|
| normal `natural` | 0,631 | 0,698 | +0,066 | 3/3 | 0,909 | 0,820 |
| normal `perm1` | 0,666 | **0,721** | +0,055 | 3/3 | 0,913 | 0,820 |
| normal `reverse` | 0,648 | **0,715** | +0,067 | 3/3 | 0,919 | 0,825 |
| dur `natural` | 0,502 | 0,569 | +0,067 | 3/3 | 0,798 | 0,692 |
| dur `perm1` | 0,516 | **0,585** | +0,068 | 3/3 | 0,787 | 0,702 |
| dur `reverse` | 0,459 | **0,546** | +0,087 | 3/3 | 0,798 | 0,708 |

- **Le résultat ne dépend pas de l'ordre** : le gain des canaux de version est
  positif sur 3/3 graines pour les 3 ordres et les 2 bancs (+0,055 à +0,087).
  En normal, les deux autres ordres sont à 0,721 et 0,715 (au-dessus de 0,70) ;
  en dur, 0,585 et 0,546.
- **Tâches et routage clé stables** sur les trois ordres : tâches 0,909-0,919
  normal, 0,787-0,798 dur ; clé 0,820-0,825 normal, 0,692-0,708 dur.
- La base `multi_dir` seule varie avec l'ordre (0,631-0,666 normal, 0,459-0,516
  dur), mais le classement canaux > base ne change jamais.

### 14.3 Mise à jour de la liste d'intégration

| brique | chiffre consolidé | statut |
|---|---|---|
| `multi_dir` + canaux de version logits, ws 32 | normal 0,705 ± 0,027 (10 graines, 10/10 > base, +0,079) ; dur 0,560 ± 0,035 (10/10, +0,070) ; ordres perm1/reverse : 0,721 / 0,715 normal, 0,585 / 0,546 dur | **retenu, robuste en signe ; tout juste au-dessus de 0,70 en normal, non fiable en dur** |
| Tâches et routage clé | 0,90-0,92 / 0,82 normal ; 0,79-0,81 / 0,69-0,71 dur | **stables partout** |
| ws 32, clé cumulée, tête MLP + canaux de version | inchangés | retenus |
| Reconnaissance fiable de 10 versions proches | plafond 0,705 normal (10 graines), 0,560 dur | **non résolue en dur ; à la limite en normal** |

Le reste de la liste (§13.3) ne change pas. Prochaine étape sur v6 : reproduire
ce réglage (ws 32, multi-directions réelles, canaux de version, partage strict)
et viser le banc dur (0,56), le vrai facteur limitant restant.

### 14.4 Reproduire le suivi 8

```bash
cd agents/sprint-reconnaissance/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest tests -q
python run_followup7.py --bench normal --seeds 0 1 2 3 4 5 6 7 8 9 --tag n10
python run_followup7.py --bench hard --seeds 0 1 2 3 4 5 6 7 8 9 --tag n10
python run_followup7.py --bench normal --seeds 0 1 2 --order perm1 --tag o_perm1
python run_followup7.py --bench normal --seeds 0 1 2 --order reverse --tag o_reverse
python run_followup7.py --bench hard --seeds 0 1 2 --order perm1 --tag o_perm1
python run_followup7.py --bench hard --seeds 0 1 2 --order reverse --tag o_reverse
python aggregate_followup8.py
```

Limites : 10 graines mais seeds 0-9 seulement ; ordres de tâches testés sur 3
graines ; toujours synthétique à un seul étage caché ; aucun chiffre du vrai
socle v6.


## 13. Suivi 7 — croisement multi-directions × canaux de version (ws 32)

Code : `code/run_followup7.py`, `code/aggregate_followup7.py`. Mesures :
`mesures/cross_rep_normal.json`, `cross_rep_hard.json`, `cross_rep_normal_s2.json`,
`cross_rep_hard_s2.json`, `synthese_followup7.json`. 3 graines, ws 32 (`H = 256`,
`params = 10 520`), 1 thread, 1 processus, aucun temps machine rapporté.

### 13.1 Croisement (3 graines, seeds 0-2)

`baseline_mlp` = `multi_dir` sans canaux de version (référence appariée) ;
`version_channels_logits` = mêmes versions `multi_dir` + 10 canaux = logits de la
sonde de version (entraînée sur le train seulement) avant la tête MLP ;
`version_channels_probs` = idem avec les probabilités softmax.

| banc / méthode | exactitude version | écart vs base `multi_dir` | graines meilleures | tâches (6) | routage clé |
|---|---|---|---|---|---|
| normal `baseline_mlp` | 0,631 ± 0,009 | — | — | 0,909 | 0,820 |
| normal `version_channels_logits` | **0,698 ± 0,023** | **+0,066** | **3/3** | 0,909 | 0,820 |
| normal `version_channels_probs` | 0,641 ± 0,020 | +0,009 | 2/3 | 0,909 | 0,820 |
| dur `baseline_mlp` | 0,502 ± 0,044 | — | — | 0,798 | 0,692 |
| dur `version_channels_logits` | **0,569 ± 0,039** | **+0,067** | **3/3** | 0,798 | 0,692 |
| dur `version_channels_probs` | 0,531 ± 0,048 | +0,029 | 3/3 | 0,798 | 0,692 |

- **Les gains ne s'additionnent pas complètement.** Attendu si additif :
  0,631 + 0,104 = **0,735** en normal ; obtenu : **0,698** (+0,066 seulement).
  En dur : attendu 0,502 + 0,094 = 0,596 ; obtenu **0,569** (+0,067). Les deux
  leviers agissent sur la même marge de séparation, donc partiellement redondants.
- **Le seuil de 0,70 n'est pas franchi en moyenne** (0,698 en normal, 0,699 sur le
  second tirage), même si deux graines dépassent 0,70 (0,721 et 0,703).
- **Tâches et routage clé restent stables** : 0,909 / 0,820 en normal, 0,798 /
  0,692 en dur (identiques à la base `multi_dir`, même modèle).

### 13.2 Seconde vérification : tirage différent (seeds 10-12)

| banc / méthode | exactitude version | écart vs base `multi_dir` | graines meilleures | tâches (6) | routage clé |
|---|---|---|---|---|---|
| normal `baseline_mlp` | 0,624 ± 0,026 | — | — | 0,927 | 0,823 |
| normal `version_channels_logits` | **0,699 ± 0,004** | **+0,075** | **3/3** | 0,927 | 0,823 |
| dur `baseline_mlp` | 0,479 ± 0,009 | — | — | 0,810 | 0,701 |
| dur `version_channels_logits` | **0,535 ± 0,031** | **+0,056** | **3/3** | 0,810 | 0,701 |

- Le croisement **se reproduit sur un second jeu de tâches** (autres graines de
données) : +0,075 normal et +0,056 dur, 3/3 graines, tâches et routage clé
  stables (0,927 / 0,823 normal, 0,810 / 0,701 dur).
- Le niveau reste le même : **0,699 en normal**, 0,535 en dur. Le gain est réel et
  reproductible, mais le plafond reste sous 0,70 en moyenne et à environ 0,55 en
  dur.

### 13.3 Liste finale — prêt pour l'intégration

**Branche** : `freebuff/sprint-reconnaissance`, poussée sur
`https://github.com/timothedenizart-spec/multi-ai-d-vloppement`, dossier
`agents/sprint-reconnaissance/`. Commits utiles :
- `134fe92` : prototype de la clé `symbole + chiffre`, tête de reconnaissance,
  3 premières améliorations mesurées ;
- `6dfa134` : marquage affiné, fusion apprise, chiffre cumulatif sur 10 versions,
  banc dur ;
- `ce9982f` : tête MLP à deux étages (0,46 contre 0,33), porte de confiance ;
- `6c61a1a` : portes non-softmax, `aux_ce`, matrice de capacité ;
- `32c9857` : correction de la fuite `exp_keys` (0,715 → 0,684) et grille
  d'espace de travail ;
- `5b9e1ef` : matrice versions × ws, multi-directions, tête 2 étages ;
- `04d2833` : croisement ws 64 × `multi_dir`, canaux de version ;
- commit de ce suivi 7 : croisement `multi_dir` × canaux de version, second
  tirage.

**Briques retenues**
| brique | réglage retenu | effet mesuré | preuve |
|---|---|---|---|
| Clé `symbole + chiffre` | chiffre cumulatif (ou compteur par neurone) | 10/10 clés distinctes, 0 collision sur 10 versions | §7.3, §10.1 |
| Tête de reconnaissance | MLP 1 étage caché 64 sur activations cachées + canaux de version | 0,816 global routage clé (6 tâches, banc standard) ; +0,10 de version avec canaux | §2.2, §8.1, §12.2 |
| Espace de travail par tâche | ws 32 (H = 256, 10 520 params) | tâches 0,910 normal / 0,801 dur ; routage clé 0,822 / 0,694 stables | §10.2, §13 |
| Canaux de version | 10 logits de sonde de version (sonde entraînée sur le train seulement) | +0,104 normal, +0,094 dur (3/3 graines) ; +0,066 / +0,067 en croisement | §12.2, §13.1 |
| Changements multi-directions | versions qui modifient plusieurs directions/blocs | +0,086 normal / +0,092 dur à ws 32 ; +0,121 en dur à ws 64 | §11.2, §12.1 |
| Découpage strict | entraînement / calibration / test séparés | testé ; fuite `exp_keys` corrigée | §10.1 |

**Ce qui est écarté** : portes softmax/marge/énergie/entropie/vote, fusion apprise,
perte contrastive, normalisation des marques (L2/z-score), capacité brute seule,
kNN d'empreintes seules, tête à deux étages cachés, réseau voisin probabiliste,
règles de choix du premier neurone.

**Reproduire l'ensemble** (chaque commande sous 5 min, 1 thread) :
```bash
cd agents/sprint-reconnaissance/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest tests -q
python run_sprint.py --exp keys --seeds 0 1 2
python run_followup.py --exp marking --seeds 0 1 2 3 4
python run_followup.py --exp fusion --seeds 0 1 2 3 4
python run_followup.py --exp keys10 --seeds 0 1 2
python run_followup.py --exp hard --seeds 0 1 2
python run_followup2.py --exp versions --bench normal --seeds 0 1 2
python run_followup3.py --exp wsgrid --bench normal --seeds 0 1 2
python run_followup5.py --exp variants --bench normal --seeds 0 1 2
python run_followup6.py --exp rep --bench normal --seeds 0 1 2
python run_followup7.py --bench normal --seeds 0 1 2
python aggregate.py && python aggregate_followup.py && python aggregate_followup2.py \
  && python aggregate_followup3.py && python aggregate_followup5.py \
  && python aggregate_followup6.py && python aggregate_followup7.py
```
(voir §6, §7.6, §8.4, §9.5, §10.4, §11.5, §12.4 pour les autres bancs et
paramètres).

### 13.4 Ce qui reste à faire sur le vrai socle v6

1. **Reporter le prototype sur v6** : clé cumulée + tête MLP + canaux de version
   + ws 32, avec partage strict entraînement / calibration / test, et mesurer
   ensemble version, tâches et routage clé (aucun chiffre du vrai socle ici).
2. **Tester les modifications réelles multi-directions** de v6 (plusieurs blocs ou
   directions de changement de poids) : c'est le levier le plus prometteur avec
   les canaux de version ; vérifier si les gains s'additionnent mieux sur de vrais
   poids.
3. **Franchir le plafond de version** : reste à 0,698 / 0,569 (ws 32) et 0,682 /
   0,565 (ws 64 × multi_dir). Pistes non testées : canaux de version entraînés
   conjointement au modèle, empreintes par version sur des changements
   multi-directions, plusieurs versions réelles de v6.
4. **Mesurer le coût réel** sur le réseau P14 (350 couches × 350 dimensions) :
   ws 32 et ses 10 520 paramètres par étage ne sont que l'échelle d'un seul étage
   caché synthétique.
5. **Plus de graines** (≥ 10) et plusieurs ordres de tâches avant toute décision
   d'intégration définitive.
