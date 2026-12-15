# Essaim S1 — données longues exécutées par étapes et par paquets

Date : 15 décembre 2026. Brique S1 (angle DONNÉES) : corpus long français,
tokenisation BPE 1024, GRULM 318 400 paramètres, entraînement 2 800 pas,
évaluations, grille B et test 4-gram.

Machine de mesure : Linux, 4 CPU, 8 321 654 784 octets de RAM (7,75 Gio), sans
swap, Python 3.12.3, numpy 2.5.5, torch 2.15.0+cpu, tokenizers 0.23.3.
Garde : **5,80 Go** (5 800 000 000 octets), l'OOM noyau ayant été observé vers
6,04 Go.

## 1. Ce qui a été branché

- **Moteur d'étapes** repris de `freebuff/etapes` :
  `pulse_essaim/engine.py`, `ckpt.py`, `measure.py` (copie conforme,
  `GUARD_BYTES = 5_800_000_000`). Une étape = un processus séparé qui charge
  ses entrées du disque, calcule, écrit ses sorties puis meurt. Checkpoints
  atomiques (`.tmp` + `fsync` + `rename`). L'entrée consommée est supprimée
  après le succès de l'étape. Trace JSONL par étape (`wall_s`, `compute_s`,
  `child_peak_rss`, `vmhwm`, `alloc_bytes`, tailles, `freed_bytes`).
  Reprise `--resume` par les lignes `ok` de la trace et la présence des
  sorties.
- **Moteur de paquets** repris de `freebuff/paquets-calcul` :
  `pulse_essaim/packet_engine.py` et `resources.py` (seule adaptation :
  import relatif `from . import resources as res`). Les corrections sont
  conservées telles quelles :
  - **ordre exact des additions** : `ordered_reduce()` relit les parties
    `ORDER BY id` et applique `step()` à chaque enregistrement dans l'ordre ;
    aucune somme par paquet n'est regroupée ;
  - **gros paquets** : le gouverneur choisit le plus grand paquet qui tient
    sous le plafond ; le plafond du moteur paquets est 80 % de 6,21 Go =
    4,968 Go, donc encore sous la garde 5,80 Go ;
  - **écritures et validations groupées** : parties ajoutées séquentiellement
    dans un fichier unique (rotation à 64 Mio), commits SQLite groupés
    (256 paquets ou 8 Mio) ;
  - **garde-fou disque** : préflight avant tout calcul et contrôle du coût
    juste avant chaque paquet ; réserve de 512 Mio sur le disque réel.
- **Code S1 adapté** :
  - `pulse_essaim/s1_corpus.py` : construction du corpus sans dépendance à
    torch (copie conforme de `code/build_corpus_long_fr.py`, chemins
    paramétrés) ;
  - `pulse_essaim/s1_token.py` : tokenizer BPE et encodage direct ;
  - `pulse_essaim/s1_core.py` : GRULM, AdamW, scheduler, RNG, évaluation,
    échantillonnage et grille B (mêmes fonctions numériques que
    `code/train_lm.py`) ;
  - `pulse_essaim/s1_packets.py` : encodage par paquets et évaluation par
    paquets avec réduction ordonnée ;
  - `pulse_essaim/s1_stages.py` : les fonctions d'étapes (workers) ;
  - `run_corpus.py`, `run_s1.py`, `run_baseline.py` (exécution normale),
    `run_checks.py`, `run_resume_test.py`, `run_seq_probe.py`,
    `compare_runs.py`.
- **Chaîne corpus** : 27 étapes — une étape par livre Gutenberg (nettoyage et
  découpage en phrases, 26 livres) puis `merge_corpus` (dédoublonnage dans
  l'ordre exact des livres, corpus long, corpus témoin court, statistiques).
  Sorties : 8 fichiers, identiques octet pour octet au script d'origine.
- **Chaîne S1** : 23 étapes —
  1. `encode_train`, `encode_val`, `encode_test` par **paquets** : unité =
     une ligne, résultats int64 little-endian ajoutés dans l'ordre exact des
     lignes, garde-fou disque actif (borne haute par ligne) ;
  2. `init_model` : poids + AdamW + scheduler + RNG numpy + RNG torch sur
     disque ;
  3. `train_00` … `train_13` : 14 blocs de 200 pas = 2 800 pas ; chaque bloc
     est un processus séparé qui recharge l'état complet, fait 200 mises à
     jour réelles, sauvegarde le nouvel état et libère l'ancien ;
  4. `eval_val`, `eval_test` par **paquets** : unité = un lot de blocs ;
     chaque paquet écrit les statistiques de **chaque** lot, puis
     `ordered_reduce` additionne les pertes lot par lot dans l'ordre exact ;
  5. `grid_b`, `fourgram`, `export_model`.
- **Reprise testée réellement** (`mesures/resume.json`) : plan court 4 blocs
  × 5 pas (20 pas). Groupe de processus tué par `SIGKILL` juste après
  `train_00` (pendant `train_01`). Relance `--resume` : `init_model` est
  recalculé (son checkpoint avait été libéré), `train_00` est sauté
  (`resumed=true`), `train_01` … `train_03` et `export_model` sont refaits.
  État final (poids, AdamW, scheduler, RNG, pas) identique au bit près à la
  référence sans arrêt : `max_abs_diff = 0,0`, 0 échec.

## 2. Invariance avec l'exécution normale

| Objet | Direct (normal) | Étapes / paquets | Identique |
|---|---|---|---|
| Corpus long/court + stats (8 fichiers) | sha256 `bb2e7423…` (train) | même sha256, 8/8 fichiers | **oui** |
| Tokens train / val / test | 4 671 905 / 67 901 / 97 042 ; sha256 `fb81bd46…` / `ea2aff5c…` / `781c80e2…` | mêmes nombres et mêmes sha256 | **oui** |
| Éval val | bpc 5,01208 ; loss_sum hex `000000e91bc50c41` | mêmes valeurs et même hex | **oui** |
| Éval test | bpc 4,60932 ; top1 0,32977 ; top5 0,54505 ; exact4 0,009562 ; hex `000000f286eb1241` | mêmes valeurs et même hex | **oui** |
| État final (2 800 pas) | sha256 des poids `b413df16…` | même sha256 ; `max_abs_diff = 0,0` sur 5 tenseurs ; AdamW, scheduler, RNG et pas identiques | **oui** |
| Modèle exporté | égal | égal (`max_abs_diff = 0,0`) | **oui** |
| Grille B | 5/30 corrects ; 0,9052 ; 306 mots générés | mêmes valeurs et mêmes 30 textes | **oui** |
| 4-gram sur 30 phrases | 6 échantillons avec suite de 4 ; 0 début4 | mêmes détails | **oui** |
| `final_train_loss` | 3,0602 | 3,0602 | **oui** |

**Verdict : invariance exacte au bit près = OUI** (`max_abs_diff = 0,0`,
sommes flottantes d'évaluation comparées en hexadécimal, SHA des tenseurs
égaux). Détails complets dans `mesures/mesures.json`.

Note : le run direct de cette session donne bpc test 4,60932 contre 4,60966
dans l'ancien `results/s1_run_s1_long_s1234.json` (val 5,01208 contre 5,01235,
écart ~3e-4 dû à l'environnement d'exécution). Les deux modes comparés ici,
exécutés dans la même session, sont eux identiques au bit près.

## 3. Chiffres mesurés

### 3.1 Avant / après

| Mode | Processus | Pic mémoire | Temps total | Détail |
|---|---:|---:|---:|---|
| Direct normal | 2 | **954,5 Mo** (grille B 954,8 ; entraînement 827,3 ; corpus 492,5) | **870,8 s** | corpus 13,3 s + train 857,5 s (boucle d'entraînement 845,8 s = 0,302 s/pas) |
| Étapes + paquets | 50 (27 corpus + 23 train) | **721,9 Mo** (train_13 ; éval 485,0 ; grille B 680,7 ; corpus 232,6) | **709,1 s** | corpus 24,2 s + train 684,9 s (boucle d'entraînement cumulée 600,8 s = 0,215 s/pas ; 14 blocs) |

- **Pic mémoire : -232,6 Mo (-24,4 %)** entre les deux modes.
- **Temps** : le total mesuré est plus bas de 161,7 s, mais la VM est
  partagée : `train_01` (89,3 s) et `train_13` (74,3 s) subissent des pics de
  charge alors que les blocs identiques voisins prennent ~40 s. À charge
  égale, le découpage **ajoute** ~3,8–4,9 s par bloc d'entraînement (import
  torch + chargement/sauvegarde de l'état, soit ~70 s sur 14 blocs) et ~10,8 s
  pour le corpus (27 processus + fusion). **Aucun gain de vitesse n'est
  revendiqué.**

### 3.2 Par étape

Le tableau complet des 50 étapes (corpus + train) est dans
`mesures/etapes.csv`. Pic = `child_peak_rss` du worker (ru_maxrss noyau /
surveillance live). « calcul » = temps interne de la fonction d'étape
(`metrics.compute_s`) ; pour les blocs d'entraînement c'est la boucle de
200 pas.

**Corpus** (total 24,16 s, pic 232,6 Mo) :

| Étape | Temps (s) | Pic (Mo) | Remarque |
|---|---:|---:|---|
| 26 étapes `book_00`…`book_25` | 0,44–0,91 chacune (16,16 au total) | 42,2–55,0 | 1 livre par processus, sans torch |
| `merge_corpus` | 7,53 (calcul 7,17) | 232,6 | 24,35 Mo écrits, 12,78 Mo d'entrées libérées |

**S1** (total 684,9 s, pic 721,9 Mo) :

| Étape | Wall (s) | Calcul (s) | Pic (Mo) | Sortie | Entrée libérée |
|---|---:|---:|---:|---:|---:|
| `encode_train` | 5,93 | 5,54 | 158,1 | 37,38 Mo | 0 |
| `encode_val` | 0,58 | 0,19 | 51,7 | 0,54 Mo | 0 |
| `encode_test` | 0,55 | 0,21 | 53,7 | 0,78 Mo | 0 |
| `init_model` | 3,74 | 1,21 | 390,8 | 1,28 Mo | 0 |
| `train_00` | 38,00 | 34,23 | 712,8 | 3,83 Mo | 1,28 Mo |
| `train_01` | 89,30 | 85,46 | 710,7 | 3,83 Mo | 3,83 Mo |
| `train_02` | 39,81 | 36,07 | 713,4 | 3,83 Mo | 3,83 Mo |
| `train_03` | 40,15 | 36,47 | 720,6 | 3,83 Mo | 3,83 Mo |
| `train_04` | 40,17 | 36,09 | 712,4 | 3,83 Mo | 3,83 Mo |
| `train_05` | 40,26 | 36,44 | 712,9 | 3,83 Mo | 3,83 Mo |
| `train_06` | 41,91 | 37,75 | 715,9 | 3,83 Mo | 3,83 Mo |
| `train_07` | 53,67 | 49,50 | 719,6 | 3,83 Mo | 3,83 Mo |
| `train_08` | 39,37 | 35,16 | 714,6 | 3,83 Mo | 3,83 Mo |
| `train_09` | 41,67 | 36,77 | 717,9 | 3,83 Mo | 3,83 Mo |
| `train_10` | 39,88 | 35,59 | 720,8 | 3,83 Mo | 3,83 Mo |
| `train_11` | 39,69 | 35,51 | 715,6 | 3,83 Mo | 3,83 Mo |
| `train_12` | 39,20 | 35,33 | 720,4 | 3,83 Mo | 3,83 Mo |
| `train_13` | 74,30 | 70,38 | 721,9 | 3,83 Mo | 3,83 Mo |
| `eval_val` | 3,01 | 0,84 | 484,5 | < 0,01 Mo | 0 |
| `eval_test` | 3,42 | 1,19 | 485,0 | < 0,01 Mo | 0 |
| `grid_b` | 5,46 | 3,36 | 680,7 | 0,01 Mo | 0 |
| `fourgram` | 2,25 | 0,16 | 348,9 | < 0,01 Mo | 0 |
| `export_model` | 2,15 | — | 316,5 | 1,28 Mo | 0 |

Les sorties `eval_*.json`, `grid_b.json` et `fourgram.json` sont de quelques
Ko (affichées « < 0,01 Mo » ou 0,01 Mo).

### 3.3 Paquets et corrections connues

- **Gros paquets** : `encode_train` traite **103 809 lignes en 1 paquet**
  (103 809 unités, 1 fichier de partie, 37 375 240 octets, borne disque
  3 480 o/ligne) ; `encode_val` 1 306 lignes en 1 paquet (543 208 octets,
  3 328 o/ligne) ; `encode_test` 2 549 lignes en 1 paquet (776 336 octets,
  3 160 o/ligne). 0 réessai OOM, 0 unité en attente à la fin.
- **Évaluations par paquets** : val = 9 lots en 1 paquet (432 o), test =
  12 lots en 1 paquet (576 o) ; chaque lot est écrit séparément (48 o par
  lot) puis additionné dans l'ordre exact → sommes hexadécimales identiques
  au direct (`000000e91bc50c41` / `000000f286eb1241`).
- **Ordre exact des additions** (`mesures/corrections.json`) : 1 025 termes
  `[1,0] + 1024 × 1e-16` en 257 paquets forcés (4 unités/paquet) :
  direct = ordonné = `000000000000f03f` ; somme naïve groupée =
  `fe0100000000f03f` (différente). L'ordonné reproduit exactement le direct.
- **Garde-fou disque** (sur le split val réel) : quota 2 173 184 o pour
  4 346 368 o requis → `DiskLimitExceeded` **avant calcul** (1 306 unités
  conservées dans la file, 0 partie écrite) ; quota 4 346 368 o → accepté en
  1 paquet, sha256 `ea2aff5c…` identique à l'encodage direct.
- **Garde 5,80 Go** : aucun OOM noyau. En entraînement, pics 710,7–721,9 Mo ;
  en corpus 232,6 Mo ; en encodage ≤158,1 Mo. La sonde de séquence montre la
  garde couper proprement à 5,801 Go et 5,809 Go, soit ~0,23 Go sous l'OOM
  noyau observé à 6,04 Go.

### 3.4 Plus longue séquence traitée sous la garde 5,80 Go

Sonde réelle : un pas d'entraînement (forward + backward + AdamW + scheduler)
avec la configuration S1 (lot 64, d = 160, vocab 1024), processus séparé par
essai, garde 5,80 Go (`mesures/seq_probe.json`).

| Séquence (jetons) | Jetons / pas | Pic RSS (Mo) | Wall 1 pas (s) | Statut |
|---:|---:|---:|---:|---|
| 128 (réf. S1) | 8 192 | 626,8 | 4,73 | ok |
| 256 | 16 384 | 810,5 | 4,05 | ok |
| 512 | 32 768 | 1 178,0 | 4,62 | ok |
| 1 024 | 65 536 | 1 912,8 | 7,05 | ok |
| 2 048 | 131 072 | 3 379,4 | 25,02 | ok |
| 3 072 | 196 608 | 4 745,6 | 13,56 | ok |
| 3 584 | 229 376 | 5 481,1 | 17,48 | ok |
| **3 712** | **237 568** | **5 662,8** | **18,26 (boucle 14,00)** | **ok — maximum** |
| 3 840 | 245 760 | 5 801,0 | 15,12 | arrêté par la garde (`guard_killed`, -9) |
| 4 096 | 262 144 | 5 808,6 | 42,23 | arrêté par la garde (`guard_killed`, -9) |

**Plus longue séquence : 3 712 jetons** (lot 64), soit **237 568 jetons par
pas**, 29× la séquence 128 de S1, pic 5,663 Go et 14,0 s de calcul pour un
pas. La séquence 3 840 est arrêtée proprement par la garde à 5,801 Go, sans
OOM noyau. Définition : fenêtre BPTT d'un pas d'entraînement S1 ; avec un lot
plus petit, la limite serait plus haute (non mesurée).

## 4. Reste à faire / limites

1. **Temps volatils** : la VM est partagée ; les temps wall varient fortement
   entre blocs identiques (38–89 s) et entre runs complets. Comparer les
   temps de calcul et les pics RSS ; aucun gain de vitesse n'est affirmé.
2. **Référence d'origine** : l'ancien run enregistré (`bpc test 4,60966`)
   n'est pas reproduit exactement par le run direct de cette session
   (`4,60932`) ; l'écart est environnemental. L'invariance testée est celle
   entre exécution normale et étapes/paquets dans la même session.
3. **Données non versionnées** : le corpus brut Gutenberg et le tokenizer BPE
   restent hors dépôt (règle du projet). Rejouer exige `data/raw/pg*.txt` et
   `data/tok/bpe1024_s1_long.json` ; le plan corpus lit les fichiers locaux
   (pas de téléchargement dans les étapes).
4. **Plafond du moteur paquets** : 4,968 Go (80 % de 6,21 Go), plus strict que
   la garde d'étapes 5,80 Go. Le garde-fou disque repose sur la borne déclarée
   par unité (ici ≥ 3 160–3 480 o/ligne) ; il faut la maintenir si le format
   de sortie grossit.
5. **Séquence maximale** : mesurée pour un pas d'entraînement avec lot 64 ;
   non sondée pour l'évaluation, la génération ou un autre lot.
6. **Déterminisme** : vérifié sur ce CPU Linux avec torch 2.15.0+cpu et
   4 threads ; non testé sur GPU ni sur une autre version de torch.
7. **Temps par étape** : `mesures/etapes.csv` distingue le wall du worker, le
   temps de calcul interne et le pic RSS ; les étapes de corpus ne chargent
   pas torch (pic ≤ 55 Mo par livre), seule la fusion monte à 232,6 Mo.

## 5. Rejouer

```bash
python3 -m venv .venv
.venv/bin/pip install numpy tokenizers
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
# placer les fichiers bruts dans data/raw/pg*.txt et le tokenizer dans
# data/tok/bpe1024_s1_long.json (ou passer --data-root / --tok-path)

.venv/bin/python run_corpus.py --run-dir runs/corpus
.venv/bin/python run_baseline.py --mode corpus --run-dir runs/baseline
.venv/bin/python run_baseline.py --mode train  --run-dir runs/baseline
.venv/bin/python run_s1.py --run-dir runs/train \
    --corpus-dir runs/corpus/ckpt/merge_corpus/s1_long \
    --steps 2800 --blocks 14 --batch 64 --seq 128
.venv/bin/python run_checks.py
.venv/bin/python run_resume_test.py --train-ids runs/train/ckpt/encode_train/train_ids.bin
.venv/bin/python run_seq_probe.py  --train-ids runs/train/ckpt/encode_train/train_ids.bin
.venv/bin/python compare_runs.py --run-root runs
```

## 6. Contenu publié

- `pulse_essaim/` : moteur d'étapes (`engine.py`, `ckpt.py`, `measure.py`),
  moteur de paquets (`packet_engine.py`, `resources.py`), code S1
  (`s1_corpus.py`, `s1_token.py`, `s1_core.py`, `s1_packets.py`,
  `s1_stages.py`).
- `run_corpus.py`, `run_s1.py`, `run_baseline.py`, `run_checks.py`,
  `run_resume_test.py`, `run_seq_probe.py`, `compare_runs.py`.
- `mesures/` : `mesures.json` (invariance + avant/après + tables),
  `etapes.csv` (50 étapes), `corrections.json`, `resume.json`,
  `seq_probe.json`, `trace_corpus.jsonl`, `trace_train.jsonl`,
  `summary_corpus.json`, `summary_train.json`, `baseline_metrics.json`,
  `baseline_corpus_metrics.json`.
- Pas de poids, pas de corpus brut, pas de checkpoints, pas de `runs/`,
  pas de `__pycache__`.
