# Module JEPA — exécution par étapes et par paquets

Date : 15 décembre 2026. Machine : Linux x86_64, 4 cœurs, 8 321 646 592 octets de RAM
(7,75 Gio), sans swap. Python 3.12.3, torch 2.15.0+cpu, numpy 2.5.5, pytest 9.2.0.
Tous les chiffres ci-dessous viennent de commandes exécutées sur cette VM ; les traces
individuelles sont dans `mesures/`.

## 1. Ce qui a été branché

La brique JEPA du bras `aux_sh` (module latent + coopération avec le réseau principal)
est découpée en **14 étapes** exécutées par `pulse_essaim.engine` (un processus par
étape, état sur disque, reprise possible), et les calculs lourds de chaque étape passent
par le moteur de paquets (`paquets/engine.py` : file SQLite, gouverneur RAM/CPU, parties
regroupées, réduction ordonnée, garde-fou disque).

Fichiers moteur repris **tels quels** des branches du dépôt commun :

- branche `freebuff/etapes` → `pulse_essaim/engine.py` (`01a497f4…`), `ckpt.py`
  (`68d5269f…`), `measure.py` (`25056fee…`), `__init__.py` (`9c149776…`) ;
- branche `freebuff/paquets-calcul` → `paquets/engine.py` (`09844b65…`),
  `resources.py` (`cc23cc6e…`), avec les corrections déjà appliquées (ordre exact des
  additions, gros paquets, garde-fou disque).

Code de la brique (`brick.py`, `jepa_stages.py`, `run_etapes.py`, `run_direct.py`,
`compare.py`, `run_resume_test.py`, `controles.py`, `tests_etapes.py`, `stages_test.py`) :

| Étape | Calcul de la brique | Paquets (unités) | Sortie disque |
|---|---|---|---|
| `prepare_data` | lots fixes (256 lots d'éval, 6 lots d'entraînement, 256 fenêtres de blanchiment), mêmes générateurs que `pulse.train` | — | 3 `.npy` + `meta.json` |
| `init` | LM (182 336 params) + JEPA (`d_in=88`, 114 912 params) + AdamW, graine 0 | — | `state.pt` |
| `whiten_init` | blanchiment initial (`update_whitening` refait à partir des latents cibles) | 1 paquet de 16 unités | `state.pt`, `whitening.npy` |
| `encode_targets` | **encodage cible** : LM → états cachés → encodeur cible → latents cibles (3 horizons) sur 256 lots | 2 paquets (244 + 12) | `targets.npy` (2,36 Mo) |
| `predict_latents` | **prédiction latente** : encodeur de contexte + prédicteur → `z_hats`, `z_pool` ; perte latente sur les tenseurs réassemblés dans l'ordre exact | 2 paquets (244 + 12) | `z_hats.npy`, `z_pool.npy`, `latent_loss.json` |
| `coop_step_00` … `05` | **coopération avec le réseau** : un pas `aux_sh` (LM + JEPA, deux passes backward, équilibrage des gradients λ=0,1, ratio 0,5, AdamW, EMA) ; latents cibles du pas par paquets (4 unités de 4 rangées) | 1 paquet de 4 unités par pas | `state.pt` (3,41 Mo) |
| `coop_whiten_03`, `coop_whiten_06` | blanchiment périodique après les pas 3 et 6 | 1 paquet de 16 unités | `state.pt` |
| `coop_eval` | évaluation conjointe sur 256 lots : somme `float64` ajoutée lot par lot dans l'ordre exact (identique à `metrics.eval_loss`) | 1 paquet de 256 unités | `eval.json` |

Chaque étape travaille dans son processus : elle charge ses entrées depuis les
checkpoints disque, écrit ses sorties de façon atomique (`.tmp` + `fsync` + `rename`),
puis meurt. L'état consommé par l'étape suivante est libéré après son succès (colonne
`freed` de `mesures/stages.csv`). Les paquets sont regroupés dans un seul fichier de
parties par étape (`part_files = 1` partout).

## 2. Invariance : identique au bit près

Comparaison `run_direct.py` (un processus, chemin normal : `JepaModule(h=...)`,
`JepaModule.update_whitening`, `metrics.eval_loss`, boucle `train_step` avec `jepa(h=h)`)
contre `run_etapes.py` (14 étapes + paquets). Résultat dans
`mesures/comparaison.json` : **`tout_identique: true`**.

| Sortie | Bits identiques | Écart max | SHA-256 (direct = étapes) |
|---|---|---|---|
| `targets.npy` (256×3×16×48) | oui | 0,0 | `aec56510f8f3…` |
| `z_hats.npy` (256×3×16×48) | oui | 0,0 | `d1dc30d79a6c…` |
| `z_pool.npy` (256×16×48) | oui | 0,0 | `246e9a2079e5…` |
| `whitening.npy` (μ + W) | oui | 0,0 | `0f53dd4c85b3…` |
| perte latente | exacte | 0,0 | total 17,500621795654297 (cos 0,9802212715148926, var 1,6517753601074219, cov 0,00661623477935791) |
| évaluation finale | exacte | 0,0 | 6,053880371153355 nats/jeton, bpc 5,532069192026166, 524 288 jetons |
| 6 pas d'entraînement (`loss_lm`, `loss_aux`, `grad_scale`, normes) | exacts | 0,0 | — |
| poids finaux LM + JEPA + buffers | oui | 0,0 | 74 tenseurs, 344 656 valeurs (poids liés comptés deux fois), 0 tenseur différent |

Les 256 lots d'évaluation forment 2 paquets (244 + 12) : la fusion des parties dans
l'ordre exact et la perte calculée sur les tenseurs réassemblés donnent exactement les
mêmes flottants que la boucle directe. Les sorties scalaires sont comparées par égalité
exacte en float64. Remarque : découper un lot d'évaluation en sous-lots change les
derniers bits du prédicteur (écart mesuré 3,6e-7 avant conception) ; c'est pourquoi les
unités sont les lots fixes de 16 fenêtres, les mêmes que l'exécution normale.

## 3. Temps et mémoire avant / après

- **Avant (direct, un processus)** : mur **21,88 s** (calcul 19,65 s, import torch
  compris), pic RSS **649,7 Mo** (649 674 752 o).
- **Après (14 étapes, paquets)** : mur **101,78 s** (somme des étapes 101,43 s, calcul
  utile 77,57 s), pic d'un processus enfant **486,2 Mo** (486 199 296 o, étape
  `coop_step_05`), pic du parent **43,0 Mo** (43 028 480 o).
- Le pic par processus baisse de 25 % (649,7 → 486,2 Mo) parce que les latents restent
  sur disque ; le temps mural augmente ×4,7 à cause du démarrage d'un processus Python +
  torch par étape (≈ 3 à 4 s par étape). Les deux restent très loin de la garde.

Détail par étape (`mesures/stages.csv`, machine partagée : les temps varient de ±50 %
d'un run à l'autre, le run publié est celui des mesures) :

| Étape | Mur (s) | Calcul (s) | Pic RSS (Mo) | Paquets | Unités max/min | Sortie (Mo) | Entrée libérée (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|
| prepare_data | 3,92 | 3,05 | 315,3 | — | — | 4,59 | 0 |
| init | 6,73 | 4,18 | 392,6 | — | — | 1,22 | 0 |
| whiten_init | 7,25 | 5,33 | 451,4 | 1 | 16 / 16 | 1,23 | 0 |
| encode_targets | 8,26 | 6,73 | 445,3 | 2 | 244 / 12 | 2,36 | 0 |
| predict_latents | 8,34 | 6,62 | 464,9 | 2 | 244 / 12 | 3,15 | 0 |
| coop_step_00 | 6,26 | 4,64 | 483,5 | 1 | 4 / 4 | 3,41 | 1,22 |
| coop_step_01 | 5,31 | 3,84 | 485,0 | 1 | 4 / 4 | 3,41 | 3,41 |
| coop_step_02 | 4,95 | 3,42 | 485,1 | 1 | 4 / 4 | 3,41 | 3,41 |
| coop_whiten_03 | 5,56 | 3,86 | 451,8 | 1 | 16 / 16 | 3,42 | 3,41 |
| coop_step_03 | 7,29 | 5,99 | 486,0 | 1 | 4 / 4 | 3,41 | 3,41 |
| coop_step_04 | 9,09 | 7,35 | 485,4 | 1 | 4 / 4 | 3,41 | 3,41 |
| coop_step_05 | 10,48 | 8,64 | 486,2 | 1 | 4 / 4 | 3,41 | 3,41 |
| coop_whiten_06 | 7,31 | 4,95 | 451,5 | 1 | 16 / 16 | 3,42 | 3,41 |
| coop_eval | 10,67 | 8,97 | 452,6 | 1 | 256 / 256 | 0,00 | 0 |

Garde des étapes : **5 800 000 000 o** (5,80 Go). Marge du pic mesuré sous la garde :
5,314 Go ; marge sous l'OOM noyau observé (6,04 Go) : 5,554 Go.
Plafond du gouverneur de paquets : 80 % de 5,80 Go = 4,64 Go (marge de 1,40 Go sous
l'OOM observé). Aucun réessai OOM, aucune saturation mémoire, garde-fou disque actif sur
toutes les étapes à paquets.

## 4. Corrections connues respectées

- **Ordre exact des additions** (`mesures/controles.json` → `ordre_reduction`) :
  1 025 termes `[1.0] + [1e-16] × 1024`, paquets de 4 forcés (257 paquets, 1 seul
  fichier de parties). Direct : `3ff0000000000000` ; réduction ordonnée :
  `3ff0000000000000` (identique) ; somme naïve groupée par paquet :
  `3ff00000000001fe` (différente). Dans la brique, `iter_parts()` relit les parties
  `ORDER BY id` et chaque scalaire est ajouté dans l'ordre ; `coop_eval` ajoute les
  pertes de lots en float64 dans l'ordre exact de `metrics.eval_loss`.
- **Gros paquets** : 2 000 unités de 272 o tiennent en **1 paquet** (2 000 unités,
  1 fichier, 544 000 o, SHA identique au direct). Dans la brique, 16 à 256 unités
  tiennent en 1 paquet naturel, sauf `encode_targets` et `predict_latents` (256 unités,
  estimation haute 16 Mio/unité) que le gouverneur découpe en **2 paquets (244 + 12)**.
  Invariance sous paquets forcés : encodage cible forcé en 4 paquets (max 2) contre
  1 paquet naturel → identique au bit près (écart 0,0) ; prédiction forcée en 3 paquets
  (max 3) → `z_hats` et `z_pool` identiques au bit près (écart 0,0). 2 000 micro-paquets
  ne sont jamais le régime normal.
- **Garde-fou disque** : quota 544 000 o = 2 000 lignes × 272 o.
  2 000 unités acceptées (1 paquet, 1 fichier, 544 000 o, 0,004 s de préflight) ;
  2 001 unités refusées **avant tout calcul** : `DiskLimitExceeded`, requis 544 272 o,
  disponible 544 000 o, max 2 000 unités, 2 001 unités toujours dans la file, 0 partie
  écrite. Dans la brique, chaque étape à paquets déclare ses octets de sortie par unité
  (9 216 / 12 288 / 2 304 / 16 o) : préflight et contrôle par paquet actifs, 0 refus,
  pic disque mesuré 3,2 Mo.
- **Marge avant l'OOM** : garde 5,80 Go contre OOM noyau observé à 6,04 Go (marge
  0,24 Go) et plafond des paquets 4,64 Go (marge 1,40 Go). Test de la garde à seuil
  réduit (120 Mo) : un worker qui alloue 300 Mo est tué (`guard_killed`, étape en
  échec, sortie absente, pic 301,8 Mo). Limite honnête : une allocation unique très
  rapide peut dépasser le seuil entre deux lectures (ici +180 Mo d'écart) ; la marge de
  0,24 Go sous l'OOM ne couvre pas une rafale plus grosse. Sur cette brique, les pics
  mesurés (≤ 486 Mo) laissent 5,3 Go sous la garde.

## 5. Reprise réelle après arrêt brutal

`run_resume_test.py` tue le groupe de processus du runner (`SIGKILL`) après 10 étapes
réussies (pendant `coop_step_04`), puis relance avec reprise (`mesures/resume_test.json`) :

- étapes sautées car sorties présentes : `prepare_data`, `init`, `encode_targets`,
  `predict_latents`, `coop_step_03` ;
- étapes recalculées : `whiten_init` et `coop_step_00` … `02` (leurs états avaient été
  libérés par les étapes suivantes, cas prévu par le moteur), puis `coop_step_04`,
  `coop_step_05`, `coop_whiten_06`, `coop_eval` ;
- aucun échec, reprise en 47,7 s ; évaluation finale **identique** (écart 0,0) et état
  final **identique au bit près** au run complet ininterrompu (`reprise_ok: true`).
- Un test générique de reprise (3 étapes sans torch) confirme aussi la reprise
  (`etapes_sautees: emit_a, emit_b`).

## 6. Tests

- `pytest tests_etapes.py -q` : 1 test, 5,75 s, passe (couvre les contrôles ci-dessus :
  ordre, gros paquets, garde-fou disque, garde mémoire, reprise générique, invariance
  sous paquets forcés).
- Les 15 tests d'origine du module JEPA passent toujours (code `src/pulse` inchangé).

## 7. Limites

- Validation du **moteur** sur la brique, pas nouvelle expérience scientifique : le run
  publié fait 6 pas d'entraînement (le passage 2 complet reste dans
  `agents/module-jepa/mesures/`). Les chiffres de perte/bpc de ce run ne servent qu'à
  l'invariance.
- Le gain mémoire par processus (649,7 → 486,2 Mo) est réel mais modeste à cette
  échelle ; le coût est le temps mural (×4,7), dominé par l'import de torch dans chaque
  étape.
- Les temps varient fortement sur la machine partagée (jusqu'à ×2 sur un même pas).
- La garde ne protège pas d'une allocation unique plus grosse que la marge restante
  (5,80 Go vs OOM à 6,04 Go) ; les paquets sont dimensionnés à 4,64 Go au plus.
- `data/prepared` et les checkpoints `runs/` ne sont pas versionnés (règle du dépôt :
  ni corpus brut, ni poids, ni `__pycache__`).

## 8. Rejouer

```bash
cd agents/module-jepa/etapes
python3 -m venv .venv && .venv/bin/pip install numpy pytest
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
# données : data/prepared (train/val/test + tokenizer) via agents/module-jepa/code/scripts/prepare.py
export PULSE_SRC=../code/src            # code pulse (si absent du chemin)
.venv/bin/python controles.py           # contrôles moteur -> mesures/controles.json
.venv/bin/python run_direct.py          # exécution normale -> runs/direct
.venv/bin/python run_etapes.py --force  # 14 étapes -> runs/etapes_brique + mesures/
.venv/bin/python compare.py             # invariance -> mesures/comparaison.json
.venv/bin/python run_resume_test.py     # reprise réelle -> mesures/resume_test.json
.venv/bin/python -m pytest tests_etapes.py -q
```

## 9. Contenu publié (`agents/module-jepa/etapes/`)

- `pulse_essaim/` et `paquets/` : moteurs repris tels quels.
- `brick.py`, `jepa_stages.py`, `run_etapes.py`, `run_direct.py`, `compare.py`,
  `run_resume_test.py`, `controles.py`, `stages_test.py`, `tests_etapes.py`.
- `mesures/` : `etapes_summary.json`, `stages.csv`, `trace_etapes.jsonl`,
  `etapes_index.json`, `etapes_resultats.json`, `comparaison.json`, `direct.json`,
  `controles.json`, `resume_test.json`.
- `RAPPORT.md`, `.gitignore` (ignore `runs/`).
