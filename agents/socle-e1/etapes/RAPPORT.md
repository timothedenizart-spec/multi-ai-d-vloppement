# Rapport — exécution par étapes et par paquets du socle E1

## 1. Ce qui a été branché

- Moteur copié/adapté depuis la branche `freebuff/etapes` :
  - `pulse_essaim/engine.py` : un processus worker par étape, orchestration par le
    parent sans tenseur en RAM, trace JSONL, reprise, garde mémoire parent + worker,
    garde-fou disque avant/après chaque étape, `PYTHONPATH` et répertoire de travail
    réglés sur `agents/socle-e1`, 1 thread CPU pour le déterminisme.
  - `pulse_essaim/ckpt.py` : écritures atomiques (`tmp` + `fsync` + `os.replace` +
    `fsync` du dossier) et **garde-fou disque** (`ensure_disk_space`,
    `DiskGuardError`, réserve de 256 Mo vérifiée avant et après écriture).
  - `pulse_essaim/measure.py` : mesure RSS (`/proc`), `disk_free_bytes`,
    constantes de garde : `GUARD_BYTES = 5,80 Go`, `OOM_OBSERVED_BYTES = 6,04 Go`,
    `CEILING_BYTES = 6,21 Go`, marge `GUARD_MARGIN_BYTES = 240 Mo`.
- Étapes du socle (`socle_stages.py`, plan dans `run_socle.py`, 24 étapes) :
  1. **Normalisation** (`clean_text`, `split_text`, déduplication, ordre exact du
     manifeste) : 4 paquets de livres (8/8/8/9 livres) + assemblage.
  2. **BPE 1024 + repli caractère** : troncature BPE 4000 → 1024, vocabulaire connu
     (55 739 mots), encodage train en **4 gros paquets** (~3,3 M caractères chacun),
     validation, phrases test, assemblage, mesures E10 (OOV, trigrammes).
  3. **Préparation des signaux** : 100 pas d'entraînement (batch 8, seq 128, seed 0)
     en **5 blocs de 20 pas**, 64 fenêtres de validation, 40 phrases test, stockés
     sur disque (`signals_*.pt`).
  4. **Modèle PULSE 605 538 paramètres** (d48, BPE 1024, adapter 4842) :
     initialisation, 5 blocs d'entraînement (pas 1–20, 21–40, 41–60, 61–80,
     81–100), évaluation val + test, export des poids.
- Référence normale monolithique : `reference_normale.py` (même normalisation,
  même BPE, mêmes signaux, même boucle d'entraînement `e17`/`e11_ablation`).
- Vérificateur : `verifier.py` (comparaisons bit-à-bit, production de
  `mesures/invariance.json`, `mesures/mesures.json`, `mesures/etapes.csv`,
  `mesures/trace.jsonl`).

### Corrections connues appliquées

- **Ordre exact des additions** : livres traités dans l'ordre du manifeste et
  concaténés dans l'ordre des paquets 0→3 ; paquets BPE train concaténés 0→3 ;
  pas d'entraînement exécutés strictement dans l'ordre 1→100 ; poids et état
  AdamW du bloc précédent rechargés avant chaque bloc.
- **Gros paquets, pas de milliers de petits fichiers** : 4 paquets de
  normalisation, 4 paquets d'encodage BPE, 5 blocs d'entraînement (24 étapes au
  total, un fichier de checkpoint par étape).
- **Garde-fou disque** : réserve de 256 Mo contrôlée avant et après chaque
  écriture atomique ; contrôle du disque libre avant/après chaque étape ; test
  `ensure_disk_space(..., 10^18)` → `DiskGuardError` vérifié dans
  `invariance.json` (`disk_guard_ok: true`).
- **Marge avant l'OOM** : garde à 5,80 Go, soit 240 Mo sous l'OOM noyau observé
  (6,04 Go) et 410 Mo sous le plafond 6,21 Go ; surveillance parent (RSS live
  `/proc` toutes les 4 ms, `SIGKILL`) et worker (`GuardThread`, `os._exit(42)`).
- **Reprise** : trace `trace.jsonl` + existence des sorties ; `free_inputs=False`
  dans le plan pour conserver les 24 checkpoints sur disque (220,75 MB) et
  permettre une reprise directe sans recalcul (le moteur garde aussi l'option
  `free_inputs=True`). Test réel dans `mesures/reprise.json` : sorties de
  `export_model` supprimées sur une copie du run, reprise → **23 étapes sautées**,
  seul `export_model` ré-exécuté (1,85 s), hash modèle identique.

> Note : la branche `freebuff/paquets-calcul` n'était pas présente sur le dépôt
> distant au moment du travail (`ls-remote` et API GitHub) ; les corrections
> connues ci-dessus ont été implémentées directement dans le moteur copié.

## 2. Invariance

Résultat global : **invariance OK (`invariance_ok: true`)**, écart maximal sur
les flottants : **0,0** (≤ 1e-12).

| Vérification | Résultat |
|---|---|
| `train.txt`, `val.txt`, `corpus.txt` normalisés vs fichiers suivis | identiques octet pour octet |
| `meta.json` du corpus normalisé | égal à `data/corpus2/meta.json` |
| SHA corpus normalisé vs référence monolithique | égaux |
| `bpe1024.json` / `fallback.json` vs fichiers suivis | identiques octet pour octet |
| Payload E10 (`e10_data.json`) | égal à `results/e10_data.json` et à la référence |
| Tokens BPE (train + val) | SHA256 identique ; 4 603 786 train / 527 089 val jetons |
| Signaux (5 blocs train, 64 fenêtres val, 40 phrases test) | méta et digests identiques |
| Modèle — nombre de paramètres | **605 538** (attendu 605 538) |
| Modèle — poids initiaux et finaux | tenseurs identiques au bit près (dtype et octets inclus) |
| SHA256 `state_dict` final | `a8421eca65430b754af42e260070b75b17ab8887a3fd3f83ba0cea23daf178c6` |
| Éval val / test | diff max `0.0` (val_loss 5,087010063230991 ; val_bpc 2,65552660486354 ; test_bpc 2,737885686791243) |
| Tests du socle | **218 passed** en 18,83 s |

Commande tests : `cd agents/socle-e1 && PYTHONPATH=. TORCH_NUM_THREADS=1
PYTHONDONTWRITEBYTECODE=1 python -m pytest tests -o addopts='' -q`.

## 3. Mesures mémoire et temps

Environnement mesuré : 4 cœurs, RAM totale 8,32 Go ; garde 5,80 Go ; OOM noyau
observé 6,04 Go ; plafond 6,21 Go. Bench : 100 pas seed 0, batch 8, seq 128,
1 thread, normalisation depuis les 33 livres bruts locaux, modèle 605 538 params.

### Avant / après

| Indicateur | Avant (monolithique) | Après (par étapes) | Écart |
|---|---:|---:|---:|
| Pic RSS | **1 051,10 MB** | **622,42 MB** (`bpe_payload`) | **−428,67 MB (−40,8 %)** |
| Temps total | **35,60 s** | **104,69 s** | +69,09 s (×2,94) |
| Somme temps étapes | — | 102,00 s | lancements workers inclus dans 104,69 s |
| Étapes OK | — | 24 / 24 | 0 échec |

Le pic après est le *maximum des pics par étape* (chaque worker meurt et rend sa
RAM avant l'étape suivante). Le temps augmente à cause des 24 processus séparés
(imports torch/pulse et lancement ~1,5–2 s par étape ; entraînement découpé en
5 processus : 44,0 s cumulés contre 19,9 s en monolithique).

Détail des temps de la référence monolithique : normalisation 5,74 s, BPE +
payload 7,16 s, signaux 0,02 s, init modèle 1,37 s, entraînement 19,94 s,
évaluation 1,37 s, export 0,01 s.

### Pic mémoire et temps par étape

Fichier complet : `mesures/etapes.csv` (et `mesures/mesures.json`).

| # | Étape | Temps (s) | Pic RSS (MB) |
|---:|---|---:|---:|
| 0 | norm_packet_00 | 2,77 | 247,7 |
| 1 | norm_packet_01 | 3,70 | 270,0 |
| 2 | norm_packet_02 | 3,30 | 271,4 |
| 3 | norm_packet_03 | 2,84 | 263,1 |
| 4 | norm_assemble | 4,15 | 475,5 |
| 5 | bpe_prepare | 2,29 | 235,9 |
| 6 | bpe_known | 2,50 | 394,4 |
| 7 | bpe_encode_train_00 | 3,19 | 336,1 |
| 8 | bpe_encode_train_01 | 3,40 | 328,9 |
| 9 | bpe_encode_train_02 | 3,33 | 328,1 |
| 10 | bpe_encode_train_03 | 3,35 | 327,6 |
| 11 | bpe_encode_val | 2,48 | 271,5 |
| 12 | bpe_encode_test | 1,91 | 244,4 |
| 13 | bpe_assemble | 2,37 | 408,4 |
| 14 | bpe_payload | 4,53 | **622,4** |
| 15 | prep_signals | 2,21 | 324,6 |
| 16 | init_model | 4,11 | 326,3 |
| 17 | train_00 | 9,47 | 539,4 |
| 18 | train_01 | 9,31 | 536,0 |
| 19 | train_02 | 9,33 | 525,4 |
| 20 | train_03 | 7,95 | 536,9 |
| 21 | train_04 | 7,97 | 536,3 |
| 22 | eval_val | 3,29 | 283,6 |
| 23 | export_model | 2,28 | 254,8 |

Toutes les étapes sont restées très loin de la garde 5,80 Go (au plus 0,62 Go,
soit ~10,7 % du seuil). Disque : 220 751 421 octets conservés dans le run
(24 checkpoints), disque libre mesuré ≈ 9,79 Go en fin de run, réserve de
256 Mo jamais approchée.

## 4. Reprise et reproductibilité

- `mesures/reprise.json` : reprise testée en supprimant les sorties de la
  dernière étape sur une copie du run ; 23 étapes retrouvées par trace + sorties
  et sautées, `export_model` ré-exécuté en 1,85 s, pic 254,6 MB, même SHA256
  modèle.
- Pour relancer :
  ```bash
  cd agents/socle-e1
  PYTHONPATH=.:etapes python etapes/reference_normale.py --out /tmp/socle_ref
  PYTHONPATH=.:etapes python etapes/run_socle.py --run-dir /tmp/socle_etapes_run
  PYTHONPATH=.:etapes python etapes/verifier.py \
      --run-dir /tmp/socle_etapes_run --ref-dir /tmp/socle_ref \
      --mesures-dir etapes/mesures
  PYTHONPATH=. python -m pytest tests -o addopts='' -q
  ```
- Les livres bruts ne sont pas versionnés (`data/**/raw/` ignoré) ; il faut
  peupler `data/corpus2/raw/` depuis `data/corpus2/sources.csv` (domaine public)
  avant de lancer `run_socle.py` ou `reference_normale.py`. Les 218 tests
  n'exigent pas ces fichiers bruts.
- Limite du bench : 100 pas d'entraînement (5 × 20) pour vérifier l'invariance
  et chiffrer le découpage ; `run_socle.py --steps ... --blocks ...` permet de
  mener un run complet avec les mêmes étapes.
