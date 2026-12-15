# Mémoire Titans + Test-Time Training — exécution par étapes et par paquets

Date : 15 décembre 2026. Machine : VM Linux partagée, 4 vCPU, 8 321 654 784 octets de RAM
(7,75 Gio), Python 3.12.3, numpy 2.5.5, torch 2.15.0+cpu. Tous les chiffres viennent
d'exécutions réelles faites pour ce rapport ; les JSON/CSV bruts sont dans `mesures/`.

## 1. Ce qui a été branché

Deux moteurs du dépôt commun sont repris tels quels (copies verbatim, seul le nom
`engine.py` → `engine_paquets.py` change pour éviter la collision) :

| Moteur | Source | Fichiers copiés |
|---|---|---|
| étapes | branche `freebuff/etapes`, commit `349932b4e9af4d0b4b66a18dfce8cf7533bdeef5` | `pulse_essaim/engine.py`, `ckpt.py`, `measure.py`, `__init__.py` |
| paquets | branche `freebuff/paquets-calcul`, commit `8bbc6231a3bbf639cb4d77fc270a4405b64404f8` | `moteur_paquets/engine_paquets.py`, `resources.py` |

Les trois opérations de la brique sont exécutées dans les deux moteurs :

- **Axe M — mémoire à long terme Titans** : contextes de 128 jetons pris dans le train,
  état `M,S` (32×32) transporté d'un contexte au suivant ; chaque contexte fait une
  écriture (`pulse/titans.py`, `TitansMemory`) et une lecture ; l'enregistrement écrit
  sur disque contient `M` (4 096 o), la lecture `y_last` (512 o) et l'énergie (8 o) =
  **4 616 o par contexte**. En mode étapes, `M,S` est checkpointé dans `state.pt` à chaque
  étape ; en mode paquets, chaque paquet met à jour `M,S` dans l'ordre exact et écrit
  un checkpoint `etat/state_<n>.pt`.
- **Axe R — rejeu** : la configuration finale `titans_rejeu10` de la pièce 3, soit
  A (langue, 250 pas) → B (rappel associatif, 250 pas) → C (comptage, 250 pas) avec
  10 % de rejeu (`pulse/remedies.py` : `ReplayBuffer` 48 fenêtres et `AssocBuffer`
  8 lots d'épisodes). Les tampons sont écrits sur disque (`shared/bufA.npy`,
  `shared/bufB.npz`) ; chaque étape checkpointé le modèle, l'état AdamW et l'état
  du générateur numpy ; chaque paquet fait de même.
- **Axe T — adaptation en test (TTT)** : flux de 32 blocs de 128 jetons de validation,
  état `h,V` transporté (`pulse/ttt.py`, `TTTAdapter`) ; V est adapté en ligne bloc
  après bloc. Étapes : checkpoint de l'état entre blocs ; paquets : même chose.

Fichiers ajoutés dans `etapes/` : `bootstrap.py`, `brique_etapes.py` (opérations
communes + exécution normale), `brique_stages.py` (fonctions d'étape), `run_normal.py`,
`run_stages.py`, `run_packets.py`, `tests_etapes.py`, `resume_tests.py`, `collecter.py`,
les deux moteurs copiés, `mesures/` et ce rapport. Le code de la brique (`pulse/`,
`bench/`) reste celui de `agents/memoire-titans-ttt/code` ; `bootstrap.py` le trouve
dans `../code` (dépôt) ou `..` (dossier de travail).

Réglage des threads : **1 thread** (`PULSE_THREADS=1`). La VM est partagée et chargée
par d'autres chantiers : à 4 threads, un pas d'entraînement a mis 14,6 s puis 7,0 s
(OpenMP tourne à vide), contre 0,208 s / 0,229 s à 1 thread. Tous les modes utilisent
le même réglage, donc la comparaison est valable.

## 2. Invariance : mêmes états, mêmes sorties

Comparaison de l'exécution **normale** (un processus, sans moteur) avec les moteurs.
`mesures/invariance.json` contient le détail ; `records_max_abs_diff = 0.0` et
`state_dict_identique = true` partout.

| Axe | Sortie comparée | Normal vs étapes | Normal vs paquets forcés | Normal vs paquets (gouverneur) |
|---|---|---|---|---|
| M (512 contextes) | 512 enregistrements (2 363 392 o, SHA `545e03b8…`) + `M,S` | identique au bit près | identique (paquets de 64, 8 paquets) | identique (1 paquet de 512) |
| R (750 pas, 250×3) | poids du modèle (SHA canonique `4c6ee642…`) + 9 métriques | identique (`diff = 0.0`) | identique (paquets de 16, 47 paquets) | identique (1 paquet de 750) |
| T (32 blocs) | 32 enregistrements (48 640 o, SHA `6797f9ca…`) + `V` | identique au bit près | identique (paquets de 4, 8 paquets) | identique (1 paquet de 32) |

Axe R : les métriques reproduites sont `a0=2.5852308`, `a1=2.7963343`, `a2=2.8619359`,
`b1=0.2109375`, `b2=0.109375`, `c=0.453125` — identiques aux chiffres publiés de la
pièce 3 (CSV `retention3.csv` : 2,5852 / 2,7963 / 2,8620 / 0,2109 / 0,1094 / 0,4531).
Deux métriques en bits diffèrent au 4e chiffre (`bit1 = 3,96874` contre 3,9688 publié,
`bit2 = 6,43956` contre 6,4393 publié) : écart d'arrondi entre 1 thread et les 4 threads
du run publié ; les états de modèle, eux, sont identiques au bit près entre nos modes.

Vérifications ciblées (`mesures/verifs.json`) :

- **fonctions d'étape = fonctions d'origine** de la brique (`train_A`, `phase_B`,
  `phase_C`) sur 8 pas de chaque phase : `identique = true`, `max_abs_diff = 0.0`
  partout ;
- **ordre exact des additions** : 1 025 termes `[1.0] + [1e-16]×1024`, paquets de 4
  (257 paquets) → direct `000000000000f03f` = ordonné `000000000000f03f`, groupé
  `fe0100000000f03f` (différent). Sur les données réelles de l'axe M avec paquets de 64 :
  somme directe `b288c9b868043240` = somme ordonnée, somme groupée
  `ad88c9b868043240` (différente) ;
- **gros paquets** : 5 000 unités tiennent en 1 paquet (1 seul fichier de partie) ;
  les runs au gouverneur mettent 512 contextes M, 750 pas de rejeu ou 32 blocs TTT
  dans 1 seul paquet.

## 3. Pic mémoire et temps, avant / après

« Avant » = exécution normale en un processus. « Après » = moteur par étapes (un
processus par étape, RAM rendue à l'OS) ou moteur par paquets. `mesures/synthese.csv` :

| Axe | Mode | Unités | Paquets / étapes | Pic RSS (Mo) | Temps (s) | Marge sous 5,80 Go (Mo) |
|---|---|---:|---:|---:|---:|---:|
| M | normal | 512 ctx | — | 378,33 | 4,876 | 5 421,7 |
| M | étapes | 512 ctx | 5 étapes | 341,32 | 23,253 | 5 458,7 |
| M | paquets forcés (64) | 512 ctx | 8 paquets | 339,15 | 5,560 | 5 460,9 |
| M | paquets (gouverneur) | 512 ctx | 1 paquet | 382,21 | 5,406 | 5 417,8 |
| M | paquets (gouverneur) | 4 096 ctx | 1 paquet | 730,96 | 58,252 | 5 069,0 |
| R | normal | 750 pas | — | 435,86 | 121,429 | 5 364,1 |
| R | étapes | 750 pas | 16 étapes | 404,64 | 153,339 | 5 395,4 |
| R | paquets forcés (16) | 750 pas | 47 paquets | 408,76 | 121,217 | 5 391,2 |
| R | paquets (gouverneur) | 750 pas | 1 paquet | 408,48 | 110,758 | 5 391,5 |
| T | normal | 32 blocs | — | 332,28 | 0,162 | 5 467,7 |
| T | étapes | 32 blocs | 5 étapes | 328,89 | 18,569 | 5 471,1 |
| T | paquets forcés (4) | 32 blocs | 8 paquets | 335,52 | 0,476 | 5 464,5 |
| T | paquets (gouverneur) | 32 blocs | 1 paquet | 335,45 | 0,195 | 5 464,5 |

Lecture :

- les pics sont dominés par le runtime torch (environ 320 Mo de base importée) ; le
  travail de la brique ajoute 10 à 400 Mo selon la taille du paquet ;
- le mode étapes est plus lent sur les petits axes (T : 0,16 s → 18,6 s ; M : 4,9 s →
  23,3 s) parce que chaque étape paie ~2,5 s d'import torch ; sur l'axe R (121 s →
  153 s) le surcoût est de 32 s pour 16 étapes ;
- le mode paquets a un surcoût faible (R : 110,8 s contre 121,4 s ; M : 5,4 s contre
  4,9 s) et le même pic ou presque (M 512 : 382 Mo contre 378 Mo).

### Temps et pic par étape — axe M (`mesures/etapes_M_stages.csv`)

| Étape | Contenu | Statut | Wall (s) | Calcul (s) | Pic RSS (Mo) | Sortie (Mo) |
|---|---|---|---:|---:|---:|---:|
| init_M | mémoire M,S zéros sur disque | ok | 3,563 | 2,566 | 318,39 | 0,010 |
| mem_00 | contextes 0..127 | ok | 4,678 | 3,641 | 341,30 | 0,601 |
| mem_01 | contextes 128..255 | ok | 4,814 | 3,811 | 341,32 | 0,601 |
| mem_02 | contextes 256..383 | ok | 5,029 | 3,937 | 341,11 | 0,601 |
| mem_03 | contextes 384..511 | ok | 5,077 | 3,993 | 341,00 | 0,601 |

### Temps et pic par étape — axe R (`mesures/etapes_R_stages.csv`)

| Étape | Contenu | Statut | Wall (s) | Calcul (s) | Pic RSS (Mo) | Sortie (Mo) |
|---|---|---|---:|---:|---:|---:|
| init_R | modèle + tampons A et B sur disque | ok | 3,412 | 2,467 | 320,28 | 0,660 |
| A_00 | phase A, 63 pas | ok | 10,649 | 9,647 | 399,47 | 1,982 |
| A_01 | phase A, 63 pas | ok | 10,550 | 9,530 | 400,03 | 1,982 |
| A_02 | phase A, 62 pas | ok | 10,556 | 9,491 | 399,61 | 1,982 |
| A_03 | phase A, 62 pas | ok | 10,522 | 9,450 | 401,27 | 1,982 |
| eval_A | évaluation après A | ok | 2,661 | 2,007 | 271,78 | 0,000 |
| B_00 | phase B, 63 pas (rejeu 10 %) | ok | 14,355 | 13,363 | 404,64 | 1,982 |
| B_01 | phase B, 63 pas | ok | 12,700 | 11,695 | 403,59 | 1,982 |
| B_02 | phase B, 62 pas | ok | 13,539 | 12,518 | 402,60 | 1,982 |
| B_03 | phase B, 62 pas | ok | 13,361 | 12,348 | 403,98 | 1,982 |
| eval_B | évaluation après B | ok | 2,671 | 1,978 | 271,86 | 0,000 |
| C_00 | phase C, 63 pas | ok | 11,336 | 10,296 | 366,10 | 1,982 |
| C_01 | phase C, 63 pas | ok | 10,451 | 9,404 | 364,98 | 1,982 |
| C_02 | phase C, 62 pas | ok | 11,702 | 10,738 | 365,02 | 1,982 |
| C_03 | phase C, 62 pas | ok | 11,746 | 10,463 | 365,24 | 1,982 |
| eval_C | évaluation après C | ok | 2,829 | 2,102 | 272,05 | 0,000 |

Chaque étape libère l'entrée consommée (`state.pt` précédent supprimé après succès :
1,98 Mo libérés par étape de train).

### Temps et pic par étape — axe T (`mesures/etapes_T_stages.csv`)

| Étape | Contenu | Statut | Wall (s) | Calcul (s) | Pic RSS (Mo) | Sortie (Mo) |
|---|---|---|---:|---:|---:|---:|
| init_T | état TTT initial (V=0) | ok | 3,521 | 2,550 | 318,16 | 0,001 |
| ttt_00 | blocs TTT 0..7 | ok | 3,677 | 2,668 | 328,67 | 0,023 |
| ttt_01 | blocs TTT 8..15 | ok | 3,756 | 2,701 | 328,81 | 0,023 |
| ttt_02 | blocs TTT 16..23 | ok | 3,581 | 2,563 | 328,89 | 0,023 |
| ttt_03 | blocs TTT 24..31 | ok | 3,948 | 2,735 | 328,86 | 0,023 |

## 4. Garde 5,80 Go et marge avant l'OOM

- Seuil des étapes : `guard_bytes = 5 800 000 000` dans tous les plans (le moteur tue
  le worker au-delà ; `measure.GUARD_BYTES` vaut le même seuil). Aucun stage tué, aucun
  `guard_tripped`.
- Seuil des paquets : `EngineConfig(measured_cap_bytes=5_800_000_000,
  safety_fraction=0.80)` → budget de travail **4,64 Go** (80 %), soit 1,16 Go de marge
  sous la garde. Aucun `oom_retry`, aucun `mem_throttle`.
- Plus haut pic mesuré : **730,96 Mo** (M, 4 096 contextes en un paquet) → marge de
  **5,07 Go** sous 5,80 Go et 5,31 Go sous l'OOM noyau observé à **6,04 Go**. Sur les
  runs de comparaison, les pics sont entre 328 et 436 Mo.
- Garde-fou disque : activé dans tous les runs par paquets (`disk_bytes_per_unit` =
  4 616 / 1 520 / 8 o) ; réserve de 512 Mo. Test de refus (`mesures/verifs.json`) :
  200 unités × 8 o = 1 600 o demandés, 1 000 o disponibles → `DiskLimitExceeded`
  levée avant tout calcul (`compute_appele = false`), 200 unités toujours en file,
  0 partie écrite, max annoncé 125 unités.

## 5. Combien de contextes mémoriser sous la garde 5,80 Go

Un **contexte** = une fenêtre de 128 jetons déjà vue par le modèle ; le mémoriser =
faire une écriture Titans (M 32×32) et une lecture dans l'état transporté.

- Coût disque d'un contexte : **4 616 o** (M 4 096 + lecture 512 + énergie 8).
- Coût mémoire mesuré pendant un paquet : déclaré **66 560 o/contexte** (états cachés
  GRU 128×128 f32 = 65 536 + jetons 512 + lecture 512) ; le moteur ajuste après mesure
  à **109 345 o/contexte** ; sur l'essai réel, le pic augmente de 407,2 Mo pour
  4 096 contextes, soit **99 411 o/contexte** (pic 730,96 Mo, base 323,77 Mo).
- **Capacité par paquet** : budget utile 4,182 Go (4,64 Go moins RSS de base et frais)
  → **38 246 contextes** avec le coût effectif mesuré (109 345 o), ou **62 830** avec
  le coût déclaré (66 560 o) ; le calcul direct du gouverneur sur l'état du test
  (`mesures/verifs.json`) donne **64 114 contextes** (fit). Donc environ **38 000 à
  64 000 contextes par paquet** tenus sous la garde.
- **Capacité de la mémoire à long terme sur disque** : disque disponible mesuré au
  démarrage du run (après réserve de 512 Mo) = 9,84 Go → **2 131 025 contextes** de
  4 616 o. L'essai réel a écrit 4 096 contextes = 18,91 Mo en 58,25 s (un seul paquet,
  pic 730,96 Mo).

## 6. Reprise après arrêt réel (`mesures/reprise.json`)

- **Étapes** : plan T en 8 étapes (`n_blocks=32`, 4 blocs par étape) ; le groupe du
  runner est tué par SIGKILL pendant `ttt_01` (avant : `init_T` et `ttt_00` ok). Relance
  avec reprise : `ttt_00` sauté (`resumed`), `init_T` recalculé (son checkpoint avait
  été libéré), `ttt_01`…`ttt_07` terminés ; 0 échec ; sortie finale identique à
  l'exécution normale (SHA `6797f9ca…`, diff 0,0, V identique).
- **Paquets** : axe M, 512 contextes, paquets de 64, commit SQLite par paquet ; le
  processus est tué par SIGKILL après 64 unités commitées (parties + file SQLite sur
  disque). Reprise dans un nouveau processus : l'état `etat/state_64.pt` est rechargé
  au nombre d'unités commitées, la file restante est vidée ; 8 paquets au total, 512
  unités, enregistrements identiques à l'exécution normale (SHA `545e03b8…`, diff 0,0).

## 7. Corrections connues respectées

- **Ordre exact des additions** : `ordered_reduce` du moteur, appliqué à chaque valeur
  dans l'ordre des parties ; test 1 025 termes et test sur données réelles M (voir §2).
  La somme naïve groupée par paquet diffère dès qu'il y a plusieurs paquets.
- **Gros paquets** : gouverneur sans limite de taille par défaut ; 1 000 / 512 / 750 /
  32 unités en un paquet et essai 4 096 contextes en un paquet ; les paquets forcés
  (64, 16, 4 unités) servent uniquement au test d'invariance.
- **Garde-fou disque** : préflight avant calcul, refus testé, réserve 512 Mo, budget
  par paquet vérifié à chaque paquet.
- **Marge avant l'OOM** : seuil 5,80 Go (0,24 Go sous l'OOM noyau observé à 6,04 Go,
  1,40 Go sous un plafond 6,21 Go trop proche) ; côté paquets, budget 80 % de 5,80 Go
  = 4,64 Go ; pics réels ≥ 5,07 Go sous la garde.
- **Checkpoints atomiques** : `.tmp` + fsync + rename (`ckpt.py`) ; entrées libérées
  après succès ; fichiers de parties regroupés par rotation de 64 Mio.

## 8. Limites

- La brique est petite (163 835 paramètres) : les pics mesurés (328–731 Mo) sont
  dominés par torch et n'approchent pas la garde. La capacité sous 5,80 Go est
  extrapolée du coût mémoire mesuré (99–109 Ko/contexte) et du calcul du gouverneur ;
  aucun run n'a réellement alloué 4 Go de contextes (il faudrait ~17 minutes pour
  38 000 contextes à 14 ms/contexte).
- Le mode étapes paie l'import torch par étape : sur les axes courts (T, M) il est
  beaucoup plus lent que l'exécution normale ; c'est le prix de la RAM rendue à l'OS.
- L'axe T utilise le modèle TTT initialisé (graine 1337) sans entraînement préalable :
  il vérifie l'adaptation en test et l'invariance du moteur, pas la qualité du bras TTT.
- Les chiffres publiés de la pièce 3 étaient produits à 4 threads ; ici tout tourne à
  1 thread (VM partagée chargée). Les bpc/exactitudes sont identiques à 4 décimales ;
  deux métriques en bits diffèrent au 4e chiffre. L'invariance testée est interne :
  même réglage pour le normal, les étapes et les paquets.
- Le disque mesuré (`/tmp`, système overlay) a 9,5 Go libres ; la capacité disque
  (2,13 M de contextes) est donc celle de ce volume, pas des 26 Go de `/workspace`.

## 9. Rejouer

Depuis `agents/memoire-titans-ttt/etapes/` (code de la brique dans `../code`, données
`data/proc/*.npy` à régénérer avec `python -m pulse.data` depuis `../code`, ou
`PULSE_DATA_ROOT=…`) :

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tests_etapes.py --out mesures/verifs.json
python run_normal.py --axe T --out /tmp/runs/normal_T
python run_stages.py --axe T --run-dir /tmp/runs/stages_T --out /tmp/runs/stages_T/resultats --fresh
python run_packets.py --axe T --out /tmp/runs/packets_T_p4 --workdir /tmp/runs/packets_T_p4/travail --max-packet-units 4 --fresh
# idem --axe M (512 contextes) et --axe R (250+250+250 pas)
python run_packets.py --axe M --n 4096 --out /tmp/runs/packets_M_scale --workdir /tmp/runs/packets_M_scale/travail --fresh
python resume_tests.py --normal-T /tmp/runs/normal_T --normal-M /tmp/runs/normal_M --out mesures/reprise.json
python collecter.py --runs /tmp/runs --out mesures
```

## 10. Contenu publié

- `etapes/pulse_essaim/` : moteur par étapes copié de `freebuff/etapes`.
- `etapes/moteur_paquets/` : moteur par paquets copié de `freebuff/paquets-calcul`.
- `etapes/*.py` : intégration de la brique (3 axes), scripts de run, tests, reprise,
  collecte.
- `etapes/mesures/` : métriques JSON par mode et par axe, tables par étape, traces
  JSONL, tables de parties et événements de paquets, invariance, reprise, vérifications,
  synthèse CSV, capacité. Pas de poids, pas de corpus brut, pas de `__pycache__`.
