# R4 — moteur par étapes et par paquets appliqué à la distillation

Date : 15 décembre 2026. Agent R4, campagne pulse-essaim.
Branche : `freebuff/r4-distillation`, dossier `agents/r4-distillation/etapes/`.
Mesures : `results/mesures.json`, `results/stages.csv`, `results/trace_*.jsonl`.
Machine : Linux, 4 CPU, 8 321 654 784 octets de RAM (7,75 Gio, sans swap),
Python 3.12.3, torch 2.15.0+cpu, numpy 2.5.5, 1 fil d'exécution.

## 1. Ce qui est branché

Le moteur `pulse_essaim` de la branche `freebuff/etapes` (copié dans `pulse_essaim/` :
`engine.py`, `ckpt.py`, `measure.py`) lance chaque étape dans un **processus séparé** ;
le parent ne garde aucun tenseur, mesure le temps et le pic RSS, applique la garde et
supprime les entrées consommées. Le moteur de paquets de `freebuff/paquets-calcul`
(copié dans `paquets/` : `engine.py`, `resources.py`, import relatif corrigé) exécute
le cache, la réduction d'évaluation et l'export : gros paquets, réductions ordonnées,
garde-fou disque, gouverneur mémoire.

Le plan R4 complet (`run_r4.py`) enchaîne 12 étapes :

| # | étape | module / fonction | rôle |
|---|---|---|---|
| 1 | `teacher_init` | `r4_stages.teacher_init` | initialise le professeur (2 467 136 params, d224 L4 h4 ctx128) |
| 2-3 | `teacher_train_00..01` | `r4_stages.teacher_train` | 8 pas de professeur en 2 blocs de 4, état + optimiseur + RNG sur disque |
| 4-5 | `cache_00..01` | `r4_stages.cache_build` | 8 192 lignes de logits fp16, 2 morceaux, par paquets `PacketEngine` |
| 6 | `cache_merge` | `r4_stages.cache_merge` | fusionne les morceaux en `.npy` fp16 (8 192 × 80) |
| 7 | `student_init` | `r4_stages.student_init` | initialise l'élève (109 312 params, d64 L2 h4 ctx64) |
| 8-10 | `student_train_00..02` | `r4_stages.student_train` | 120 pas de distillation (T=1, λ=1) en 3 blocs de 40, cache en mmap |
| 11 | `student_eval` | `r4_stages.student_eval` | bpc sur `val.txt` par paquets avec `ordered_reduce` |
| 12 | `student_export` | `r4_stages.student_export` | export des 28 tenseurs en `model.bin` + `index.json` par paquets |

Chaque étape écrit ses sorties de façon atomique (`.tmp`, `fsync`, `rename`) et libère
ses entrées après succès (le cache et l'état final du professeur sont gardés par
`free_inputs: false` / `keep_inputs`). Reprise : `run_r4.py --run-dir <dir> --resume`
saute une étape déjà `ok` dont les sorties existent, relance l'étape interrompue et
recalcule un amont déjà libéré.

Code ajouté : `r4lib.py` (modèle, boucle d'entraînement copiée de `lab3.py`, cache,
évaluation, export), `r4_stages.py` (les étapes), `run_r4.py` (plans + runner),
`run_direct.py` (exécution normale de référence, un seul processus), `verify.py`
(tous les tests et la production des mesures). Les moteurs sont repris tels quels
des branches citées.

## 2. Invariance — bit à bit, écart 0,0

| sortie | comparaison | résultat |
|---|---|---|
| état professeur (52 tenseurs) | direct contre étapes | **égal au bit près**, écart max **0,0** ; SHA état `de820eac…` identique ; état optimiseur identique ; RNG identique ; pas 8 |
| cache fp16 (8 192 × 80, 1 310 848 o) | direct contre étapes | **SHA identique** `e6ed0365…`, tableaux égaux, écart max **0,0** ; SHA brut `6e979fda…` |
| état élève (28 tenseurs) | direct contre étapes | **égal au bit près**, écart max **0,0** ; SHA modèle `7ad3ecbb…` identique ; optimiseur et RNG identiques ; pas 120 |
| état élève contre `lab3.py` historique (120 pas, même cache, graine 0) | référence tour 3 | **égal au bit près**, 28/28 tenseurs, écart max **0,0**, même SHA `7ad3ecbb…` |
| bpc élève | direct / étapes / `lab3.py` | **4,9745936786732425** dans les trois cas, écart **0,0** |
| export `model.bin` (437 248 o, 28 tenseurs) + `index.json` | direct contre étapes | **SHA identique** `7ad3ecbb…`, index identique octet pour octet |
| cache avec 1 unité par paquet (16 paquets) contre gros paquets (1 paquet de 8 unités) | découpage forcé | **SHA identique** `6e979fda…`, octets identiques |
| export avec 2 tenseurs par paquet (14 paquets) contre 1 paquet de 28 | découpage forcé | **SHA identique** `7ad3ecbb…` |
| reprise après SIGKILL réel | arrêt après 2 étapes ok pendant `teacher_train_01` ; relance `--resume` | `teacher_init` recalculé, `teacher_train_00` sauté (`resumed: true`), 0 échec ; état élève, cache et export **identiques** au run sans arrêt |

Le bpc de 4,9746 n'est **pas** un résultat de qualité : le professeur n'a que 8 pas et le
cache 8 192 lignes ; c'est uniquement le témoin d'invariance.

## 3. Temps et pic mémoire par étape

Mesures de `results/stages.csv` (1 fil, machine partagée ; `wall` inclut le démarrage du
worker et l'import de torch, ~2,5–3 s par étape ; `compute` est le temps mesuré dans le
worker ; le pic RSS vient de `wait4` + lecture live `/proc`).

| étape | wall (s) | compute (s) | pic RSS (Mo) | sortie / note |
|---|---:|---:|---:|---|
| teacher_init | 3,60 | 2,60 | 328,9 | état 9,9 Mo |
| teacher_train_00 | 7,78 | 6,83 | 699,4 | 4 pas |
| teacher_train_01 | 6,88 | 5,76 | **713,3** | 4 pas ; pic maximal |
| cache_00 | 3,36 | 2,59 | 386,5 | 1 paquet de 8 unités ; calcul paquet 0,457 s |
| cache_01 | 3,38 | 2,60 | 389,7 | 1 paquet de 8 unités ; calcul paquet 0,487 s |
| cache_merge | 1,72 | 1,15 | 237,6 | 1,31 Mo |
| student_init | 2,90 | 2,07 | 319,4 | état 0,45 Mo |
| student_train_00 | 3,80 | 3,06 | 377,3 | 40 pas |
| student_train_01 | 3,93 | 3,17 | 376,8 | 40 pas |
| student_train_02 | 3,76 | 3,07 | 376,0 | 40 pas |
| student_eval | 3,85 | 2,86 | 352,2 | 1 paquet de 25 lots ; calcul paquet 0,691 s |
| student_export | 4,61 | 3,32 | 322,4 | 1 paquet de 28 tenseurs ; calcul paquet 0,029 s |
| **total** | **49,58** | **39,08** | **713,3 max** | 12 étapes, 12 ok |

**Avant / après** (même pipeline, mêmes réglages) :

| | direct (1 processus, sans moteur) | par étapes et paquets |
|---|---:|---:|
| durée totale | **16,87 s** | **50,01 s** (somme des étapes 49,58 s ; calcul 39,08 s) |
| pic RSS | **695,9 Mo** | **713,3 Mo** (par worker ; max VmHWM 713,2 Mo) |

Le découpage en étapes coûte ici **+33 s** sur ce petit run parce que les 12 processus
repayent l'import de torch (~2,5–3 s chacun), alors que l'exécution directe ne le paie
qu'une fois. Le pic mémoire par étape est du même ordre que le direct (+17 Mo, dû à
l'outillage paquets) et très loin de la garde. Le temps de calcul utile des paquets est
petit (cache 0,46/0,49 s, éval 0,69 s, export 0,03 s) : c'est le prix de la reprise et
de la libération de RAM entre étapes.

## 4. Garde mémoire à 5,80 Go et marge avant l'OOM

- Seuil par défaut : **5 800 000 000 o** (5,80 Go), plafond annoncé 6,21 Go, marge
  410 Mo. L'OOM noyau de référence a été observé vers **6,04 Go**.
- Test à seuil bas (300 Mo, cible 800 Mo) : `status: guard_killed`, `exitcode: -9`,
  pic enfant **302,4 Mo**, 2,54 s. Le mécanisme parent + thread de garde fonctionne.
- Test réel à **5,80 Go** (cible 6,40 Go, blocs de 16 Mo) : `status: guard_killed`,
  `exitcode: -9`, `killed_by_guard: true`, pic live **5 801 783 296 o** (5,802 Go),
  pic `wait4` **5 804 089 344 o** (5,804 Go), 29,78 s. Marge sous 6,04 Go :
  **236 Mo**. Aucun OOM noyau, le processus est tué proprement avant.
- Run nominal : pic maximal par étape **713,3 Mo**, soit 5,1 Go sous le seuil ; aucune
  étape n'approche la garde.

## 5. Corrections connues appliquées

1. **Ordre exact des additions** : `PacketEngine.ordered_reduce` relit les parties
   `ORDER BY id` et ajoute chaque valeur séquentiellement. Test dédié : 1 025 termes
   `[1.0] + [1e-16] × 1024`, paquets de 4 (257 paquets, 1 fichier de partie) :
   direct `000000000000f03f`, ordonné `000000000000f03f` (**identique**), naïf groupé
   `fe0100000000f03f` (différent). L'évaluation de l'élève passe par cette réduction
   ordonnée (25 lots, bpc identique au direct au bit près).
2. **Gros paquets** : le gouverneur regroupe les unités tant que la RAM allouée tient
   sous 80 % du plafond (4,968 Go) ; cache = 1 paquet de 8 unités par morceau, export =
   1 paquet de 28 tenseurs, éval = 1 paquet de 25 lots. Les tests à 1 unité/paquet
   (16 paquets) et 2 tenseurs/paquet (14 paquets) donnent exactement les mêmes SHA.
3. **Garde-fou disque** : chaque unité déclare ses octets de sortie (`disk_bytes_per_unit`
   = 81 920 o par groupe de cache ; max tenseur pour l'export) et le moteur fait un
   préflight avant calcul. Test : 16 unités = 1 310 720 o requis, quota 300 000 o →
   `DiskLimitExceeded` **avant écriture** (« 1310720 octets de résultats requis, 300000
   disponibles (81920 octets/unité, max 3 unités) »), 16 unités conservées dans la
   file, 0 fichier de partie écrit, base de file présente. À quota exact 1 310 720 o
   le calcul passe (1 paquet, 1 310 720 o produits, file vidée).
4. **Marge avant l'OOM** : garde à 5,80 Go testée en vrai (tuée à 5,804 Go, 236 Mo
   sous 6,04 Go), pas seulement à seuil bas.
5. **Checkpoints atomiques et reprise** : `save_state` passe par `ckpt.save_json` /
   `ckpt.save_torch` (`.tmp` + `fsync` + `rename`) ; reprise validée par un SIGKILL
   réel du groupe de processus (voir §2).

## 6. Limites

- Portée de démonstration : professeur 8 pas sur `data/train.txt`, cache 8 192 lignes
  (sur 1 000 001 disponibles), élève 120 pas, 1 graine, 1 fil. Les temps et pics mémoire
  sont ceux de ce run ; ils ne sont pas extrapolés au cache complet de 1 M de lignes
  (160 Mo fp16).
- Le bpc 4,9746 n'est pas comparable aux résultats des tours 1–3 (professeur quasi
  non entraîné, sous-échantillon de cache) ; seule l'invariance est revendiquée ici.
- Les temps varient avec la charge de la machine partagée ; le coût de démarrage
  (~2,5–3 s par étape, import torch) domine ce petit plan ; avec un plan plus long le
  surcoût relatif baisse, mais ce n'est pas mesuré ici.
- Garde testée sur cette VM (8,32 Go de RAM) ; à recalibrer sur une autre cible.
- Pas de GPU, pas de multi-nœuds ; la copie de `pulse_essaim` et `paquets` est celle
  des branches `freebuff/etapes` et `freebuff/paquets-calcul` de ce dépôt au
  15 décembre 2026.
- Aucun poids, cache, corpus brut ni `__pycache__` n'est versionné ici ; les runs
  complets restent dans `/tmp/r4_etapes_runs` (non poussé). `results/` ne contient que
  les mesures, traces JSONL et résumés texte/JSON.

## 7. Rejouer

Depuis `agents/r4-distillation/etapes/`, avec un venv contenant torch 2.15.0+cpu et
numpy 2.5.5, et `data/` (train.txt, val.txt, vocab.json) :

```bash
# exécution normale de référence (1 processus)
python run_direct.py --out-dir /tmp/r4_etapes_runs/direct --data-dir ../../../data \
  --rows 8192 --teacher-steps 8 --student-steps 120 --threads 1
# plan complet par étapes et paquets
python run_r4.py --plan full --run-dir /tmp/r4_etapes_runs/staged \
  --data-dir ../../../data --rows 8192 --teacher-steps 8 --teacher-blocks 2 \
  --student-steps 120 --student-blocks 3 --cache-chunks 2 --threads 1 --fresh
# reprise (même commande sans --fresh)
python run_r4.py --plan full --run-dir /tmp/r4_etapes_runs/staged \
  --data-dir ../../../data --rows 8192 --teacher-steps 8 --teacher-blocks 2 \
  --student-steps 120 --student-blocks 3 --cache-chunks 2 --threads 1 --resume
# tous les tests d'invariance, reprise, gardes, disque, ordre + results/mesures.json (~3 min)
OMP_NUM_THREADS=1 python verify.py --runs-dir /tmp/r4_etapes_runs --results-dir results
```
