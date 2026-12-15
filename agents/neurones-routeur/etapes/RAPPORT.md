# Neurones tagués + routeur — exécution par étapes et par paquets

Date : 15 décembre 2026. Machine : Linux x86_64, 4 CPU, 8 321 654 784 octets de RAM
(7,75 Gio), sans swap. Python 3.12.3, torch 2.15.0+cpu, numpy 2.5.5, pytest 9.2.0.
Tous les chiffres ci-dessous viennent de commandes exécutées dans ce dossier.
Le moteur d'étapes vient de `freebuff/etapes` (`pulse_essaim/engine.py`, `ckpt.py`,
`measure.py`) ; le moteur de paquets vient de `freebuff/paquets-calcul`
(`moteur_paquets/engine.py`, `resources.py`, seul l'import `resources` devient relatif).

## 1. Ce qui est branché

- **Étapes** (`pulse_essaim/`) : un processus worker par étape, checkpoints atomiques
  `.pt/.json/.npz` sur disque (`ckpt/`), trace JSONL par étape, garde dure à
  **5,80 Go** (`guard_bytes = 5 800 000 000`). 13 étapes par graine :
  `init`, `train_T1` … `train_T8` (entraînement + étiquetage + évaluation),
  `retention`, `router_train`, `router_eval`, `finalize`.
- **Paquets** (`moteur_paquets/`) : file SQLite sur disque, gouverneur à 80 % du
  plafond de 6,21 Go (= 4,968 Go de budget), gros paquets par défaut, écritures
  groupées dans une partie, réduction ordonnée (`ordered_reduce`), garde-fou
  disque en préflight, réessai sur `MemoryError`.
- **Calculs de la brique passés par le moteur de paquets** : pas d'entraînement
  (Adam, 150 pas), prédictions d'entraînement et de test, moyennes d'activation
  pour les étiquettes, descriptions du routeur (52 valeurs), prédictions du
  pipeline routé. Le code de la brique (`../code/pulse`) n'est pas modifié.
- **Hors paquets** : l'initialisation du modèle et le passage `forward` de la
  matrice de co-activation (petit tenseur h×h) restent directs ; tout le reste
  de la construction des neurones tagués, du routage et de l'évaluation passe
  par le moteur.
- **Reprise** : chaque étape relit l'état sur disque et écrit son état ; les
  sorties restent sur disque (`free_inputs=False`). Test réel : le groupe de
  processus est tué par `SIGKILL` après `init`, `train_T1`, `train_T2` ; la
  relance avec `--resume` saute ces 3 étapes, termine les 10 autres, et produit
  un résultat final identique (`mesures/reprise.json`, `ok: true`).

## 2. Invariance au bit près

Comparaison avec l'exécution normale du bras `full` v1 (8 tâches, 3 graines 0/1/2).
Le miroir direct (`pulse_etapes/direct.py`) est d'abord vérifié égal à
`pulse.harness.run_arm(ArmCfg("full"))` (étiquettes, apprentissage, rétention,
routage, exactitude routeur, H, paramètres : tout égal).

| graine | étiquettes | choix routeur | prédictions | poids | métriques | verdict |
|---:|---|---|---|---|---|---|
| 0 | égales (SHA `7079f57d…`) | égaux | égales (SHA `94e360dc…`, `c163ee00…`) | égaux | égales | **oui** |
| 1 | égales (SHA `7079f57d…`) | égaux | égales | égaux | égales | **oui** |
| 2 | égales | égaux | égales | égaux | égales | **oui** |

Les SHA couvrent les prédictions des 8 tâches au moment de leur apprentissage,
les prédictions de rétention finale et les prédictions du pipeline routé ; les
choix de routeur couvrent le vecteur de prédictions du routeur et la tâche
sélectionnée par tâche. `mesures/invariance.json` contient les 3 graines.

Découpage forcé en plusieurs paquets (`mesures/checks.json`) :

| calcul | paquets | résultat |
|---|---:|---|
| moyenne d'activation (64 neurones) | 8 × 8 | étiquettes identiques ; moyenne à 1 ULP (5,96e-8) |
| prédictions de test (256 exemples) | 4 × 64 | identiques au bit près |
| descriptions du routeur (192 exemples) | 28 paquets | identiques au bit près |
| pas d'entraînement (12 pas, RNG inclus) | 4 × 3 | poids et états RNG identiques au bit près |

Dans l'exécution normale, chaque opération tient en **1 paquet** (le gouverneur
choisit le plus grand paquet), donc la moyenne d'activation elle-même est
identique au bit près ; les 3 graines le confirment (poids égaux).

## 3. Coût mesuré : avant / après

| graine | direct : temps | direct : pic RSS | étapes + paquets : somme des temps | étapes + paquets : pic max par étape |
|---:|---:|---:|---:|---:|
| 0 | 5,195 s | 338,05 Mo | 40,607 s | 338,40 Mo |
| 1 | 7,033 s | 338,41 Mo | 41,996 s | 338,30 Mo |
| 2 | 7,925 s | 337,85 Mo | 38,145 s | 338,34 Mo |

Sur ce modèle minuscule (H final 96 à 224 selon la graine), le pic mémoire ne
change pas (≈ 338 Mo, dominé par l'import de torch) et le temps est multiplié
par 4,8 à 7,8 : chaque étape paie ~1,5–2 s de démarrage du worker et d'import.
Le tableau par étape (graine 0, `mesures/etapes.csv` pour les 3 graines) :

| étape | temps (s) | pic RSS (Mo) | paquets | sortie (o) |
|---|---:|---:|---|---:|
| `init` | 1,727 | 242,83 | — | 17 877 |
| `train_T1` | 3,042 | 336,65 | 1 par calcul (max 512 unités) | 24 341 |
| `train_T2` | 3,272 | 337,87 | 1 par calcul | 28 667 |
| `train_T3` | 3,350 | 337,88 | 1 par calcul | 32 233 |
| `train_T4` | 3,711 | 338,28 | 1 par calcul | 48 761 |
| `train_T5` | 3,577 | 338,28 | 1 par calcul | 58 813 |
| `train_T6` | 3,869 | 338,37 | 1 par calcul | 63 896 |
| `train_T7` | 3,961 | 338,40 | 1 par calcul | 71 146 |
| `train_T8` | 3,749 | 338,12 | 1 par calcul | 78 963 |
| `retention` | 2,176 | 254,34 | 8 × 1 | 17 521 |
| `router_train` | 3,835 | 335,39 | 1 | 15 056 |
| `router_eval` | 2,191 | 255,37 | 9 × 1 | 19 478 |
| `finalize` | 2,147 | 244,30 | — | 60 570 |

Toutes les étapes sont `ok` (13/13 par graine) et restent sous la garde de
5,80 Go. Le pic max d'un worker réel est 338,40 Mo.

## 4. Passage à l'échelle en nombre de neurones

Banc `pulse_etapes/echelle.py` : mêmes dimensions et formules de la brique
(16 entrées, 36 sorties, 512 exemples de calibration pour la moyenne
d'activation, 256 exemples d'évaluation pour les logits), poids pseudo-aléatoires
déterministes par neurone (splitmix64, donc indépendants du découpage), étiquettes
dures `T1-000000…`, cœur K=8. Un paquet matérialise réellement les tenseurs
`x @ W_in.T` (512 × N) puis `hidden_test @ W_out` (256 × 36), avec
`est_bpu = 2300` octets par neurone.

| neurones | paquets | plus gros paquet | pic RSS mesuré | temps du moteur | temps étape (wall) | sortie disque |
|---:|---:|---:|---:|---:|---:|---:|
| 65 536 | 1 | 65 536 | 421,18 Mo | 0,195 s | 1,680 s | 0,30 Mo |
| 262 144 | 1 | 262 144 | 839,76 Mo | 0,621 s | 2,162 s | 1,09 Mo |
| 1 048 576 | 1 | 1 048 576 | 2 623,42 Mo | 2,608 s | 4,417 s | 4,23 Mo |
| 2 097 152 | 2 | 1 998 587 | 4 777,79 Mo | 6,093 s | 8,368 s | 8,46 Mo |
| 4 194 304 | 3 | 1 998 539 | 4 778,03 Mo | 11,936 s | 15,375 s | 16,89 Mo |
| **8 388 608** | 5 | 1 998 517 | **4 777,83 Mo** | 21,440 s | 26,335 s | 33,74 Mo |

- Le pic est **plafonné à 4,778 Go** dès 2,10 M de neurones : il reste 1,022 Go
  sous la garde de 5,80 Go et 0,190 Go sous le plafond de sécurité de 4,968 Go
  (80 % de 6,21 Go). Aucun réessai OOM (`oom_retries = 0`), aucun dépassement de
  garde.
- Tailles de paquets à 8,39 M : `[1998517, 1984180, 1994566, 1994566, 416779]` :
  le gouverneur remplit le budget avec de gros paquets, sans micro-paquets.
- En direct sur le même banc, le pic suit ~2,27 Ko par neurone :
  262 144 → 839,18 Mo ; 1 048 576 → 2 623,03 Mo ; 2 097 152 → **4 999,48 Mo**.
  Par extrapolation linéaire de cette pente mesurée, le direct atteindrait la
  garde de 5,80 Go vers **2,45 M** de neurones (4,19 M ≈ 9,8 Go ; 8,39 M ≈ 19,3 Go,
  au-delà des 7,75 Gio de RAM). Nous n'avons pas lancé le direct à 4,19 M pour
  ne pas risquer l'OOM noyau ; les paquets ont exécuté **8 388 608 neurones**
  (3,4× plus loin que la limite estimée du direct) avec un pic constant.
- À 2 097 152 neurones, les deux chemins donnent les mêmes étiquettes
  (`labels_sha 315abc53…`), mêmes prédictions (`2719aa02…`) et même cœur de 8
  neurones. Le calcul ordonné des logits ajoute chaque valeur de chaque partie
  dans l'ordre exact des paquets.

## 5. Corrections connues vérifiées (`mesures/checks.json`)

- **Ordre exact des additions** : 1 025 termes `[1.0] + [1e-16] × 1024`, paquets
  de 4 (257 paquets). Direct et `ordered_reduce` : hex
  `000000000000f03f` (1,0) ; somme naïve groupée : `fe0100000000f03f`
  (différente). `ok: true`.
- **Gros paquets** : aucun plafond forcé dans le chemin normal ; le gouverneur
  choisit le plus grand paquet (1 paquet jusqu'à 1,05 M de neurones ; ~2,0 M par
  paquet au-delà). Les découpages forcés ne servent qu'aux tests d'invariance.
- **Garde-fou disque** : quota 544 000 o (2 000 lignes × 272 o) → 2 001 unités
  refusées **avant tout calcul** (`required 544 272`, `available 544 000`,
  `max_units 2000`, `pending_units 2001`, 0 appel de calcul, 0 partie écrite,
  file intacte). Même résultat sur la brique : 20 000 neurones × 5 o = 100 000 o
  requis pour 50 000 disponibles → refus avant calcul, `pending_after = 20000`.
- **Marge avant OOM** : garde d'étape **5,80 Go** (marge de 0,41 Go sous 6,21 Go,
  OOM noyau observé à 6,04 Go) ; pic maximal réel mesuré **4,778 Go** en échelle
  et **338 Mo** sur le modèle réel. Aucun processus tué par la garde, aucun OOM.

## 6. Limites

- Le modèle réel est minuscule : les étapes mesurent surtout le coût fixe des
  processus (4,8–7,8× plus lent qu'en direct). Le dispositif est conçu pour
  borner la mémoire quand la brique grossit, pas pour accélérer ce petit banc.
- En découpage forcé multi-paquets, la moyenne d'activation intermédiaire varie
  de 1 ULP (5,96e-8) à cause du noyau matriciel ; les étiquettes, le cœur, les
  prédictions, les descriptions et l'entraînement restent identiques au bit près.
  Dans le chemin normal (1 paquet), les poids finaux sont identiques au bit près.
- Le banc d'échelle mesure la mémoire et le temps avec des poids pseudo-aléatoires
  par neurone ; ce n'est pas un modèle entraîné, donc il ne mesure pas d'exactitude.
- La reprise est testée aux frontières d'étape (le stage interrompu est rejoué).
  La file SQLite du moteur de paquets persiste sur disque, mais nous n'avons pas
  testé une reprise fine à l'intérieur d'un même stage.
- Pas de GPU, autres OS, ni multi-nœuds. Le ralentissement CPU du moteur n'a pas
  été étudié au-delà de son mécanisme de pause proportionnelle.

## 7. Rejouer

Depuis `agents/neurones-routeur/etapes/` (le code de la brique est dans `../code/pulse`) :

```bash
python3 -m pytest tests -q
python3 -m pulse_etapes.run_compare --seeds 0 1 2 --out mesures/runs
python3 -m pulse_etapes.run_checks
python3 -m pulse_etapes.run_resume
python3 -m pulse_etapes.run_echelle --neurons 65536 262144 1048576 2097152 4194304 8388608 --out mesures/runs/echelle
python3 -m pulse_etapes.run_echelle --mode direct --neurons 262144 1048576 2097152 --out mesures/runs/echelle_direct
```

Sorties : 5 tests passent ; `mesures/{invariance,avant_apres,etapes,checks,reprise,echelle,echelle_direct}.{json,csv}`
sont écrits par ces commandes. Les répertoires `mesures/runs/` (checkpoints et
parties brutes) sont régénérables et ne sont pas versionnés.
