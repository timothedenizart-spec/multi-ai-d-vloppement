# R2 — architecture du cœur : exécution par étapes et par paquets

Date : 15 décembre 2026. Machine : VM Linux 4 cœurs, 7,75 Gio de RAM (8 321 654 784 o), sans swap,
Python 3.12, numpy 2.5.5, torch 2.15.0+cpu, 1 thread par worker.
Moteur repris de la branche `freebuff/etapes` (commit `349932b4e9af4d0b4b66a18dfce8cf7533bdeef5`).
La branche `freebuff/paquets-calcul` n'était pas visible sur le dépôt distant au moment du travail
(`git ls-remote` ne l'a pas montrée) ; l'accumulation de gradients par paquets a donc été écrite
ici avec le moteur `pulse_essaim` de `freebuff/etapes` (le module `b8_stages.py` de cette branche
fait déjà la même chose pour son modèle).

## 1. Ce qui est branché

- `pulse_essaim/engine.py`, `ckpt.py`, `measure.py` : copie du moteur d'étapes (un processus par
  étape, checkpoints atomiques `.tmp` + `fsync` + `rename`, garde RSS 5,80 Go, reprise par
  `trace.jsonl`). Ajouts faits ici :
  - **garde-fou disque** : réserve libre minimale `DISK_GUARD_BYTES = 1 Go` (réglable par plan) ;
    refus de lancer une étape (`status = disk_guard`) si `statvfs` passe sous la réserve, contrôle
    avant et après chaque écriture atomique, suppression du `.tmp` en cas d'échec et des `.tmp`
    orphelins avant reprise ;
  - `disk_free_after` dans chaque ligne de trace.
- `r2_stages.py` : étapes pour la brique R2 (conv d=76, 131 480 paramètres ; GRU d=85 accepté par
  `--model gru`). Le barème d'apprentissage est fixé par pas (cosinus sur `total_steps`) au lieu du
  temps de mur de `train3.py`, sinon aucune reprise n'est reproductible.
  - `init_model` : modèle + SGD(momentum 0,9, Nesterov) + EMA + état du générateur de lots sur disque ;
  - `train_part` : un paquet = lot effectif découpé en micro-lots ; les indices sont tirés **une fois**
    avec le même appel `torch.randint` que la référence, puis découpés dans l'ordre exact 0..k-1 ;
    gradients additionnés en **float64** dans cet ordre, pondérés par `micro / lot_effectif` ;
    `clip_grad_norm_(1.0)`, pas SGD et EMA seulement au dernier morceau du paquet ; l'état
    (poids, optimiseur, EMA, gradients accumulés, générateur) est checkpointé entre morceaux ;
  - `eval_chunk` / `eval_final` : validation en 4 morceaux, chaque morceau écrit une somme partielle
    `partial.json`, la somme finale est faite en float64 dans l'ordre 0..n-1 ;
  - `probe` : logits sur 8 × 32 jetons fixes (graine 4242) pour comparer les prédictions ;
  - `export` : pertes par pas + SHA256 des poids et de l'EMA (sans poids dans le dépôt) ;
  - `naive_step` : un pas naïf sur un gros lot (mesure du pic RSS « avant ») ;
  - `alloc_chunks` : allocation de blocs de 64 Mo pour tester la garde mémoire.
- `run_r2.py` : construction des plans et exécution. `ref_train.py` : entraînement normal en un
  processus (témoin). `verify_invariance.py` : comparaison. `test_resume.py` : SIGKILL réel du
  groupe du runner puis reprise. `measure_baseline.py` : pic RSS « avant ». `summarize.py` :
  agrégation des traces en `runs/mesures.json`.

Données utilisées : `stream3m_bpe.bin` (préfixe 3 M du corpus R2, SHA256
`eb8cf94bdb339720e854e6115db62f0b7988458fd446f9dae199660340f75f65`) et `val_t3_bpe.bin`
(41 499 jetons, SHA256 `c8b8084eae276957f93ed21be9c17f09de901ee7eb46678c5defde12c86e3579`).
Elles ne sont pas dans le dépôt (corpus brut exclu) ; `code/corpus15m.py` les reconstruit.

## 2. Invariance (graine 0, conv d=76, 2 pas, lot 64)

Fichier : `runs/invariance.json`. Lot 64 entier = 1 paquet ; accumulation = 4 micro-lots de 16.

| Comparaison | Écart max pertes | Écart max logits (probe) | SHA poids / EMA égaux | Verdict |
|---|---:|---:|---|---|
| fp32, étapes lot entier vs référence lot entier | 0,0 | 0,0 | oui / oui | identique au bit près |
| fp32, étapes 4 micro-lots vs référence 4 micro-lots | 0,0 | 0,0 | oui / oui | identique au bit près |
| fp32, étapes 4 micro-lots vs référence lot entier | 0,0 | 1,91e-6 | non | écart d'ordre des additions fp32 (< 2e-6) |
| fp64, étapes lot entier vs référence lot entier | 0,0 | 0,0 | oui / oui | identique au bit près |
| fp64, étapes 4 micro-lots vs référence 4 micro-lots | 0,0 | 0,0 | oui / oui | identique au bit près |
| fp64, étapes 4 micro-lots vs référence lot entier | 1,78e-15 | 3,55e-15 | non | <= 1e-12 (oui) |

Pertes fp32 des deux façons (identiques) : 8,8693637848 puis 8,0865516663.
**Verdict invariance : oui.** Le moteur par étapes rend exactement le même résultat que
l'entraînement normal (au bit près) ; l'accumulation par paquets est exacte au bit près à ordre
d'addition égal, et à 3,6e-15 près du lot entier en float64. En float32, changer l'ordre des
additions donne 1,9e-6 sur les logits après 2 pas (ce n'est pas une erreur de logique).

Évaluation (`runs/eval_invariance.json`) : validation en 4 morceaux contre évaluation monolithique
de `train3.py`, même poids final : bpc 4,4909428281934884 des deux côtés, somme NLL identique
(307 302,45703125), 40 960 jetons, écart 0,0 (<= 1e-12 : oui). Ce bpc est celui d'un modèle après
3 pas seulement ; il n'est pas comparable au 2,329 du tour 3.

Reprise (`runs/resume_report.json`) : plan de 3 pas, groupe du runner tué par SIGKILL après
`init_model` et `train_s000_p00`. Relance : `train_s000_p00` sauté (`resumed: true`),
`init_model` recalculé (son checkpoint avait été libéré), pas suivants, probe et export terminés,
0 échec. Poids, EMA et pertes identiques au bit près au run sans arrêt (`losses_max_abs_diff` 0,0).
Remarque : après un arrêt, la trace contient les lignes de l'essai interrompu et les lignes
rejouées, d'où des compteurs d'étapes plus grands dans `runs/mesures.json` pour `inv_full_fp64`
(essai coupé par le plafond de 5 min) et `resume_killed`.

## 3. Temps et mémoire par étape

Fichiers : `runs/mesures.json`, `runs/*/trace.jsonl`, `runs/baseline.json`.
`compute_s` = temps du worker (import torch inclus) ; `wall_s` = lancement + attente par le parent
(environ 1 s de plus par étape). Pic = `ru_maxrss` / RSS live du processus worker.

Avant (un seul processus, `runs/baseline.json`, 3 pas, lot 64) : pic RSS **849 Mo** (lot entier)
et **492 Mo** (4 micro-lots), wall 5,6 s / 4,4 s import compris.

Paquets accumulés (1 pas, micro-lots de 16 ; `runs/accum_bs*`) :

| Lot effectif | Étapes de training | Wall/étape | Calcul/étape | Pic RSS max | Wall total du run |
|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 4,11 s | 3,10 s | 478 Mo | 10,4 s |
| 256 | 4 | 3,85 s | 2,93 s | 474 Mo | 21,0 s |
| 1024 | 8 | 4,57 s | 3,60 s | 487 Mo | 42,1 s |

Le pic mémoire ne bouge pas (474–487 Mo) quand le lot effectif passe de 64 à 1024.

Lots naïfs en un seul processus gardé (`runs/naive_bs*`) :

| Lot | Statut | Wall | Calcul | Pic RSS |
|---:|---|---:|---:|---:|
| 64 | ok | 6,8 s | 5,6 s | 793 Mo |
| 256 | ok | 9,4 s | 8,2 s | 2 139 Mo |
| 512 | ok | 25,2 s | 23,9 s | 3 580 Mo |
| 1024 | arrêté par la garde | 37,2 s | — | 5 802 Mo |

Autres étapes mesurées : entraînement réel 3 pas lot 64 (`real_train`, 6 étapes) : pic 799 Mo,
wall 26,2 s ; évaluation en 4 morceaux + final (`real_eval`, 5 étapes) : pic max 499 Mo,
wall 16,5 s ; init/probe/export : 240–350 Mo.

## 4. Gardes et corrections connues

- **Garde mémoire 5,80 Go** : seuil inchangé (`GUARD_BYTES = 5_800_000_000`), surveillance par le
  parent (4 ms) et par un thread du worker (5 ms). Test `runs/guard_mem` : allocation par blocs de
  64 Mo, tuée à **5 800 140 800 o (5,800 Go)**, statut `guard_killed`. Test naïf lot 1024 :
  tué à **5 801 517 056 o (5,802 Go)**. Marge : 0,24 Go sous l'OOM noyau observé à 6,04 Go,
  0,41 Go sous le plafond 6,21 Go.
- **Garde-fou disque** : réserve par défaut 1 Go. Test `runs/guard_disk` avec réserve
  28,68 Go > libre 27,68 Go : étape `init_model` refusée avant tout lancement, statut
  `disk_guard`, message `DiskGuardError: disque libre 27677130752 < reserve 28677138944`,
  wall 0,015 s. Un `.tmp` laissé par une écriture échouée est supprimé, et les `.tmp` orphelins
  sont nettoyés avant de relancer une étape.
- **Ordre exact des additions** : un seul tirage d'indices par paquet (même appel que la
  référence), micro-lots traités dans l'ordre 0..k-1, accumulation en float64, poids
  `micro / lot_effectif`, clip et pas d'optimiseur seulement après le dernier micro-lot.
  Vérifié par `runs/invariance.json` (voir section 2).
- **Gros paquets** : lot effectif 64 à 1024 par micro-lots de 16, découpé en étapes sur disque ;
  gradients accumulés checkpointés entre les étapes ; reprise possible à chaque frontière d'étape.
- **Reprise** : `trace.jsonl` + présence des sorties ; une étape amont déjà libérée est recalculée,
  une étape faite avec sorties présentes est sautée. Validé par SIGKILL réel (`runs/resume_report.json`).

## 5. Rejouer

```bash
python3 -m venv /tmp/r2venv && /tmp/r2venv/bin/pip install numpy
/tmp/r2venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
cd agents/r2-architecture/etapes
TRAIN=../build/stream3m_bpe.bin   # reconstruire avec ../code/corpus15m.py
VAL=../build/val_t3_bpe.bin
/tmp/r2venv/bin/python run_r2.py all --train-bin "$TRAIN" --val-bin "$VAL" --runs-dir runs
/tmp/r2venv/bin/python verify_invariance.py --train-bin "$TRAIN" --runs-dir runs --steps 2
/tmp/r2venv/bin/python test_resume.py --train-bin "$TRAIN" --runs-dir runs --steps 3
/tmp/r2venv/bin/python measure_baseline.py --train-bin "$TRAIN" --runs-dir runs --steps 3
/tmp/r2venv/bin/python summarize.py --runs-dir runs
```

## 6. Contenu publié

- `pulse_essaim/` : moteur, mesure, checkpoints (avec garde-fou disque).
- `architecture.py`, `r2_stages.py`, `run_r2.py`, `ref_train.py`, `verify_invariance.py`,
  `test_resume.py`, `measure_baseline.py`, `summarize.py`.
- `runs/` : traces JSONL, résumés, `mesures.json`, `invariance.json`, `eval_invariance.json`,
  `resume_report.json`, `baseline.json`, `metrics.json` (pertes + SHA256), `bpc.json`.
- Pas de poids `.pt`, pas de logits `.npy`, pas de corpus brut, pas de `__pycache__`.
