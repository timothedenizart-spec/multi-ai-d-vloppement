# Vérification indépendante SG-JEPA — rapport

Branche `freebuff/sg-jepa-verif`, dossier `agents/sg-jepa-verif/`.
Tous les chiffres ci-dessous sortent des scripts `src/verif_*.py` de ce dossier et des JSON
`mesures/verif_*.json` (aucune valeur saisie à la main). Aucun entraînement lourd n'a été
lancé ; seules des évaluations de checkpoints et des contrôles courts ont tourné (1 thread,
garde mémoire 5,80 Gio, pic observé 0,578 Gio). Aucun fichier des branches déjà poussées n'a
été modifié ; le run palier 2 n'a été que lu.

## 0. Verdict de vérification

**Ce qui tient** : le banc logique, les bancs propres, l'implémentation de la couche (porte 0,
paramètres, tests), le protocole de budget égal, la reproductibilité de `ctrl` et `d_mlp384`
(identiques aux checkpoints v7 et aux bpc v7), la fidélité des statistiques et de l'agrégation
aux JSON bruts.

**Ce qui casse** : le gain bpc annoncé de `sgjepa_gru` (`−0,0696` large / `−0,1330` externe)
est un **artefact de fuite non causale intra-mot**. Le pooling du mot (`s_w = moyenne des
h_pre de tous les tokens du mot`) inclut les tokens **postérieurs** à la position lue ; le
latent `z_w` est ensuite réinjecté sur **tous** les tokens du mot, y compris les premiers.
À l'évaluation, le modèle voit donc une partie du token futur à l'intérieur du même mot.
Avec un pooling causal (seuls les tokens ≤ position courante), le bpc `sgjepa_gru` passe de
`1,807` à `2,167` (large) et de `1,901` à `2,363` (externe) pour la graine 0 : **bien pire que
`ctrl`** (`1,868` / `2,016`), dans les 3 graines (delta causal − ctrl = `+0,2747 ± 0,0120`
large, `+0,3115 ± 0,0176` externe). La base seule du checkpoint SG-JEPA (injection coupée)
donne `2,180` / `2,357` : le socle a en plus été dégradé pendant la phase conjointe avec la
fuite.

**Le verdict « partiel » n'est pas justifié** : le critère bpc n'est pas valide (fuite), donc
les tâches logiques étant au niveau du hasard / sous `ctrl`, le verdict devrait être
**échoue** (ou « non concluant, bpc invalide »). L'agrégation a en outre codé une règle qui
n'est pas littéralement celle de PLAN §5.4 (§4 ci-dessous).

## 1. Banc logique et bancs propres — `python src/verif_bench.py`

Sortie : `mesures/verif_bench.json`.

- sha256 CSV = `61e0f5e7eb67bc958043e0ccf561f0a37a92318cb761ef005d32a1e48547581a` → **ok**.
- 524 lignes = 461 phrases + 63 mots isolés ; compteurs par tâche identiques au PLAN
  (analogie 178, transformation 182, temps 40, négation 16, ordre 45, catégorie 63) ;
  gravités identiques ; 0 mot hors dictionnaire (43 995 mots) ; 0 doublon de texte.
- Contrôle **indépendant** (hachage polynomial 64 bits propre, base différente des scripts
  audités) :
  - 8-grammes de tokens BPE du banc contre `train_ids` (4 603 786 tokens) : **0** ;
  - 8-grammes contre les 256 fenêtres `val_sub256` (129 tokens, `starts=int(i*nw/256)*129`) :
    **0** ;
  - diagnostic 4-grammes texte seul contre train : **363/461** (la conception écrivait 358/461
    ; l'exécution 351/461 texte seul / 363 avec cible — l'écart est un comptage, pas une
    fuite 8-gramme) ;
  - `train.txt` sha `1372c826…`, `val.txt` sha `84903d80…` → conformes.
- Bancs propres (non commités, `fresh/agents/assemblage-v6/work/clean/`) :
  - `test_large_v3_clean.csv` : 116 phrases / 4 207 jetons / sha `db247058…` → **ok** ;
  - `test_ext_v6_clean.csv` : 232 phrases / 10 818 jetons / sha `c56cb312…` → **ok** ;
  - 0 8-gramme contre train et `val_sub256` pour les deux (recalcul indépendant) ; 4-grammes
    contre train : 114/116 et 231/232.
- Recoupement banc logique ↔ bancs bpc : **0** phrase exacte commune, **0** 8-gramme de
  tokens commun avec les 116 + 232 phrases des bancs propres.
- Splits G1/G2/G3 recalculés : G1 238, G2 20, G3 30, train 236 ; **identiques à
  `splits_gravite.json`** ; disjoints ; train ne contient aucune gravité G1, aucune famille
  `nature`, aucune ligne `ordre`/`altere`.
- Sondes : `ordre` n'a que la classe `correct` dans train_ids (15 lignes ; le split interne
  `id%3` met 0 ligne en train → repli sur tout l'ensemble, accuracy 1,0 triviale) ;
  `negation` n'a qu'une classe `affirmative_negative` (16 lignes) ; `temps` a 2 classes
  (27/13, majorité 0,5185) ; `categorie` a 10 classes dans train_ids (majorité sur le split
  de sonde 5/37 = 0,1351 ; 2 classes présentes seulement dans G2). G3 = 30 lignes `altere`
  toutes hors train : la sonde G3 n'a qu'une classe connue côté train → non calculable, comme
  signalé par l'agent.

## 2. Implémentation et protocole — lecture du code + contrôles

- Socle : `vendor/socle_e1/pulse/` est **identique source à source** à
  `repo/agents/assemblage-v7/vendor/socle_e1/pulse/` (`diff -rq` : seuls les `__pycache__`
  diffèrent). `PulseSGJEPA.forward` recopie exactement `PULSE.forward` (même trunk, mêmes
  branches, même adapter, même logit), avec la seule injection en plus après `emb + memory`.
- Porte 0 : `src/verif_eval.py` reconstruit un `PulseSGJEPA` neuf sur `base_s0` et compare
  aux logits du socle → `max_abs_diff_logits_init_vs_base = 0.0`, `gate_norm = 0.0`
  (`mesures/verif_eval.json`). Paramètres : base 605 538 + mot 78 432 + action/gravité
  48 512 + GRU 395 392 + pont 12 384 = couche **534 720**, total **1 140 258** → conforme au
  chiffrage.
- Tests de l'agent d'exécution (`agents/sg-jepa-exec/mesures/tests.json`) : 10/10 `passed`
  (porte 0 bit-exacte, paramètres, déterminisme, reprise, socle inchangé à porte 0,
  SIGReg/composition, gradients couche, anti-fuite, sha, eval smoke). Le test `gate_zero` et
  les paramètres ont été **refaits indépendamment** ici (résultats identiques).
- Boucle d'entraînement (`train_sgjepa.py`) :
  - `token_batch` tire un générateur dédié à partir de `(seed, batch_step)` → mêmes lots
    3601..4200 (joint 600 pas) et 2801..3600 (gelé 800 pas) pour tous les bras ; `ctrl` n'a
    pas de phase gelée (conforme PLAN §5.1) ;
  - lr socle 1,5e-3 / couche 3e-3, AdamW wd 0,01, clip 1,0, graine identique ; phase gelée :
    `requires_grad=False` sur le socle et optimiseur ne contenant que la couche →
    pas de modification du socle en phase B (vérifié par lecture du code) ;
  - aucune normalisation calculée sur le test (LayerNorm par couche, statistiques apprises) ;
  - banc logique pendant l'entraînement : `sample_bank_ids` filtre strictement
    `splits["train_ids"]` → aucune ligne G1/G2/G3 utilisée. Le signal supplémentaire du banc
    n'est donc pas une fuite de test vers le bpc ; ce n'est **pas** lui qui explique le gain
    (voir §3).
- Reproductibilité : les `state_dict` des checkpoints `ctrl_s0..2` et `d_mlp384_s0..2`
  (work/checkpoints, non commités) sont **bit-identiques** aux checkpoints v7
  (`repo/agents/assemblage-v7/work/full/v7_{ctrl,d_mlp384}_s{0,1,2}.pt`), et les 9
  `state_hash` recalculés depuis les checkpoints égalent ceux des JSON d'entraînement.
  Évaluation refaite de zéro : `ctrl s0` = `1,8684383992469735 / 2,0164653483553967`,
  `d_mlp384 s0` = `1,8559307835777286 / 2,006688217808564`, `sgjepa_gru s0` =
  `1,807217502707696 / 1,9009594121182214` → **écart 0,0** avec les JSON publiés et (pour
  ctrl/d_mlp) avec les JSON `clean_eval` v7-propre `0b6a833` (`src/verif_stats.py`).
- Pourquoi les métriques logiques `ctrl` et `d_mlp384` sont identiques : leurs poids de base
  diffèrent bien (hash distincts), mais l'écart des latents du banc est très faible
  (`max_abs = 5,6e-3`, norme relative `1,17e-3`), assez petit pour laisser les décisions
  discrètes (argmin / sonde) inchangées. Ce n'est pas une copie de JSON.

## 3. Le point suspect : le gain bpc est une fuite intra-mot

### 3.1 Mécanisme dans le code

`PulseSGJEPA.forward` : `s_w, valid, cnt = pool_word_tensor(h_pre, word_index, n_words)`.
`pool_word_tensor` fait la moyenne de `h_pre` sur **tous** les tokens du mot, sans borne de
causalité. Or `h_pre = emb(x) + memory(h_pre)` est causal par position, mais la position `t`
d'un mot voit dans `s_w` les `h_pre` des tokens du même mot **situés après `t`** (dont
`emb(x[t+1])`). `z_w = word_encoder(s_w)` puis `r_w = injector(z_w)` sont ajoutés à **chaque**
token du mot. Le modèle est donc non causal à l'intérieur d'un mot. C'est vrai à
l'entraînement (la couche apprend à exploiter la cible) et à l'évaluation (le bpc publié en
profite).

### 3.2 Mesures (`mesures/verif_eval.json`, `mesures/verif_leak.json`, `mesures/verif_causal_deltas.json`)

- Part des positions prédites dont la cible `x[t+1]` est dans le **même mot** que `x[t]` :
  **45,5 %** (large), **47,8 %** (externe), **47,4 %** (`val_sub256`).
- Effet direct (test de perturbation : on remplace `x[t+1]` par un autre token, même mot, et
  on lit `max|logits[t] − logits'[t]|`) :
  - `ctrl` : `0.0 / 0.0 / 0.0` (strictement causal) ;
  - `d_mlp384` : `0.0 / 0.0 / 0.0` ;
  - `sgjepa_gru` : `5,305 / 4,972 / 6,043` → un token futur modifie fortement le logit passé.
- Ré-évaluation depuis les checkpoints (protocole bpc identique à `common.py`) :

| bras / variante | large | externe | val_sub256 |
|---|---:|---:|---:|
| `sgjepa_gru s0` publié / standard (refait) | 1,807218 | 1,900959 | 1,696092 |
| `sgjepa_gru s0` **pooling causal** | **2,166997** | **2,362825** | **2,222547** |
| `sgjepa_gru s0` socle seul (injection coupée) | 2,180324 | 2,357202 | 2,226319 |
| `ctrl s0` (refait, = v7) | 1,868438 | 2,016465 | — |
| `d_mlp384 s0` (refait, = v7) | 1,855931 | 2,006688 | — |

- Les 3 graines, pooling causal vs publié :
  - s0 : large 2,166997 vs 1,807218 ; ext 2,362825 vs 1,900959
  - s1 : large 2,138914 vs 1,801750 ; ext 2,333560 vs 1,893077
  - s2 : large 2,126938 vs 1,791227 ; ext 2,306514 vs 1,875451
- Effet de la correction causale : `+0,3442 ± 0,0078` large, `+0,4445 ± 0,0091` externe
  (moyenne sur 3 graines) par rapport au bpc standard.
- Après correction causale, `sgjepa_gru − ctrl` = **`+0,2747 ± 0,0120` large** et
  **`+0,3115 ± 0,0176` externe** (dégradation très significative, 3/3 graines). Le socle
  sous-jacent du checkpoint SG-JEPA est lui-même dégradé (`base_only` ≈ 2,18 / 2,36 contre
  `ctrl` 1,87 / 2,02).
- Conclusion sur la cause : ni le budget de pas, ni une différence de lots/lr, ni
  l'entraînement sur les paires du banc logique n'expliquent le gain. La couche lit et
  réinjecte des informations futures dans le mot ; le gain `−0,0696 / −0,1330` (et
  `val_full` `−0,2027`) est produit par cette fuite, pas par une meilleure modélisation du
  langage.

## 4. Critère logique et verdict (§5.4)

- Sondes : `probe_ordre` et `probe_negation` sont dégénérées (une seule classe dans le
  train), comme l'agent l'écrit ; `probe_categorie` (0,111) est sous la majorité (0,135) et
  sous `ctrl` (0,204) ; `probe_temps` (0,974 vs hasard 0,519) est au-dessus du hasard mais
  **pas** au-dessus de `ctrl` (1,000). Aucune tâche logique n'atteint hasard + 2 SE **et**
  ≥ `ctrl` + 2 SE. Retrieval : `sgjepa_gru` est sous `ctrl` sur analogie (0,016 vs 0,239),
  négation (0,333 vs 0,958), G2 (0,133 vs 0,817), global train (0,004 vs 0,074) ; G1 +0,015
  non significatif (p = 0,257).
- G3 : non calculable (une seule gravité dans le train) — confirmé par recalcul des splits.
  Composition/inverse/non-commutativité : pas de référence `ctrl` (couche absente) ni de
  hasard, donc inexploitables comme critère de succès en l'état.
- Recalcul indépendant des statistiques depuis `mesures/runs/*.json` :
  `mesures/verif_stats.json` → écart **0,0** avec `resume_sgjepa.json` pour moyennes, écarts
  appariés, SE, t, p (`scipy.stats.ttest_rel`), gagnantes. Les chiffres bpc publiés sont donc
  conformes aux JSON. Mais ces JSON mesurent le bpc **avec la fuite**.
- Application de PLAN §5.4 : la règle littérale est
  `réussi = bpc significatif ET ≥1 tâche logique > hasard+2SE et ≥ ctrl+2SE`,
  `échoue = bpc dégradé >1SE OU tâches au niveau du hasard`. Ici, avec les chiffres publiés,
  le bpc est significatif mais toutes les tâches logiques sont au hasard/sous ctrl : aucune
  des trois cases ne colle exactement ; le script `aggregate_sgjepa.py` a ajouté une branche
  `elif ... or crit_bpc: partiel`, ce qui donne « partiel » en priorisant le bpc. C'est un
  **écart favorable** par rapport à la lettre du PLAN (« échoue » si tâches au hasard). Et
  surtout, une fois la fuite établie, le critère bpc ne passe plus : `sgjepa_gru` est
  dégradé de +0,27/+0,31 bpc → **échoue**.
- Autres écarts de méthode dans l'agrégation : le hasard n'est pas défini dans le JSON pour
  le retrieval (`above_chance_2se = null`) donc ces métriques ne peuvent jamais satisfaire
  §5.4 ; le seuil de hasard des sondes utilise l'écart-type entre graines au lieu d'une SE
  d'accuracy (non bloquant ici) ; le hasard tiré aléatoirement demandé par le PLAN n'est pas
  calculé.

## 5. État du run long « palier 2 par 2 » (lecture seule)

Constat au moment de la vérification (aucune action sur le run) :

- **Aucun processus Python actif** ; le PID superviseur enregistré (`work/logs/supervisor.pid`
  = 7540) est **absent** de la table des processus Windows.
- `work/logs/supervisor_status.json` : `state="run_returned"`, `rc=1073807364`,
  `run_seconds=16989.7`, `done_stages=14`, `total_stages=69`, `updated=2026-12-17T22:59:40`.
- Dernier pas écrit : `work/run_palier2/ckpt/socle_r2_s0_joint/steps.jsonl`,
  ligne 353 (`phase="joint"`, `step_in_phase=353`, `global_step=753`, `loss=3.4778`),
  fichier daté **2026-12-17 22:59:37 (+0100)** ; `state_internal.pt` daté 22:59:26.
- `mesures/progress_palier2.json` est plus ancien (`updated=2026-12-17T18:23:03`) et ne
  reflète pas les 14 étapes terminées.
- Écart de rapport : `agents/sg-jepa-runs/RAPPORT.md` affirme qu'aucun fichier palier 2 n'a
  été modifié après le 17/12 22:00 et que les dossiers sont « absents ou vides ». Or
  `work10/agents/etape10-palier2/work/run_palier2/` contient bien 14 étapes et des fichiers
  jusqu'à 22:59:37 (dont 3 évaluations et 2 stages `socle_r2_s0`). L'agent n'a pas touché au
  run (aucune trace d'écriture après l'arrêt), mais son constat sur son état est inexact.

## 6. Ce qui n'a pas pu être testé (et pourquoi)

- **Ré-entraînement complet** d'un bras (600+800 pas × 3 graines) : interdit/coûteux par
  consigne ; vérifié par lecture du code, par les journaux/JSON, par l'égalité bit à bit des
  checkpoints `ctrl`/`d_mlp384` avec v7, et par la reproductibilité exacte de l'évaluation.
- **Rejeu pas à pas des 1 400 pas** de `sgjepa_gru` pour prouver que seuls les lots
  `train.txt` et `train_ids` du banc ont été tirés : vérifié dans le code (`token_batch`
  lit `train_ids`, `sample_bank_ids` filtre `train_ids`), pas par ré-exécution complète.
- **`val_full`** : le bpc standard publié `val_full` n'a pas été re-évalué (environ 52 s
  par graine, non nécessaire une fois la fuite démontrée) ; seul `val_sub256` a été refait
  (graine 0 : 1,6960915182444594, identique au publié à 0,0 près), et sa variante causale
  montre le même basculement (1,696 → 2,223).
- **Runs `sgjepa_nosig`, `sgjepa_nocomp`, `sgjepa_ssm/tf`** : non exécutés par l'agent
  (absents de la branche), donc non vérifiables.
- **Accélérateur bit-exact** sur les runs longs : non revérifié ici (les JSON montrent
  `--accel` et les checkpoints `ctrl`/`d_mlp` égalent exactement v7 sans accélérateur, ce qui
  est cohérent avec la reproductibilité annoncée ; le test 10 pas de `bench_50pas.json`
  indique `bit_exact=true`).

## 7. Recommandations avant de conclure sur SG-JEPA

1. **Corriger le pooling en causal** : pour chaque position `t`, ne moyenner que les `h_pre`
   du mot courant jusqu'à `t` (ou n'injecter qu'à la frontière de mot avec information
   strictement passée ; ou injecter `z_w` seulement dans le mot suivant). Interdire toute
   moyenne incluant des tokens futurs du même mot. Ajouter un test de causalité obligatoire
   (perturbation de `x[t+1]` ⇒ variation nulle des logits à `t`) comme test de non-régression.
2. **Ré-entraîner les 3 bras × 3 graines avec le pooling corrigé** (mêmes lots, lr, budget),
   puis ré-évaluer les checkpoints. Les références `ctrl` et `d_mlp384` actuelles sont
   valides (bit-identiques à v7) et peuvent être conservées. Ne pas publier les bpc
   `sgjepa_gru` actuels (`−0,0696 / −0,1330`) : ils sont invalides.
3. **Traitement de la base** : le socle du checkpoint SG-JEPA est dégradé par la phase
   conjointe avec la fuite (base seule 2,180 / 2,357 contre ctrl 1,868 / 2,016). Après
   correction, vérifier que le socle ne se dégrade pas et que le bpc revient au niveau de
   `ctrl`/`d_mlp384`.
4. **Refaire le verdict** avec la règle §5.4 corrigée : en l'état, **échoue** (pas seulement
   partiel) ; compléter l'agrégation pour calculer un hasard explicite pour le retrieval, une
   SE d'accuracy pour les sondes (pas l'écart-type entre graines), et traiter G3/composition
   comme « non évaluable » plutôt que comme succès possible.
5. Ne relancer le run palier 2 qu'après décision explicite : il est arrêté (rc
   1073807364) à 14/69 étapes, dernier pas global 753 (joint 353/600) daté du 17/12 22:59:37 ;
   son fichier `progress_palier2.json` est obsolète.

## 8. Fichiers livrés dans `agents/sg-jepa-verif/`

- `src/verif_bench.py` → `mesures/verif_bench.json` (banc logique, bancs propres, splits,
  sondes, recoupements).
- `src/verif_stats.py` → `mesures/verif_stats.json` (recalcul des stats depuis
  `agents/sg-jepa-runs/mesures/runs/*.json`, comparaison à `resume_sgjepa.json`, verdict,
  référence v7 propre).
- `src/verif_eval.py` → `mesures/verif_eval.json` (ré-évaluation standard depuis
  checkpoints, variante causale, socle seul, porte 0, positions à fuite).
- `src/verif_leak.py` → `mesures/verif_leak.json` (preuve de perturbation token futur).
- `mesures/verif_causal_deltas.json` (deltas dérivés de `verif_eval.json` et des JSON
  `eval_ctrl_*`).
- Commande unique pour tout rejouer (1 thread, sans entraînement) :

```bash
cd sg-jepa-verif/agents/sg-jepa-verif
python src/verif_bench.py && python src/verif_stats.py \
  && python src/verif_eval.py && python src/verif_leak.py
```
