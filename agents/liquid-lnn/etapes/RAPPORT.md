# Liquid Neural Network — exécution par étapes et par paquets

Date : 15 décembre 2026. Machine : VM Linux 4 cœurs, 8 321 654 784 o de RAM
(7,75 Gio, sans swap), Python 3.12.3, torch 2.15.0+cpu, numpy 2.5.5.
Tous les chiffres viennent des fichiers de `mesures/` produits par les scripts
de `moteur/` et `run_paquets.py`. Aucun poids de modèle, aucun corpus brut,
aucun `.pt`, aucun `__pycache__` n'est versionné.

## 1. Ce que j'ai branché

- **Moteur par étapes** copié tel quel de `freebuff/etapes` :
  `moteur/pulse_essaim/{engine.py, ckpt.py, measure.py}` (aucune modification).
  Une étape = un processus séparé qui recharge son état du disque, calcule,
  écrit son état, meurt ; le parent mesure RSS/temps, applique la garde à
  **5,80 Go** (marge 0,41 Go sous le plafond mesuré 6,21 Go), libère les
  entrées consommées et journalise dans `trace.jsonl`.
- **Étapes du module liquide** (`moteur/liq_stages.py`) pour le bras `read4`
  (module liquide + porte de lecture, 139 996 paramètres, d_emb 64, d_hidden 96) :
  `prepare_data` (encodage BPE → `.npy`), `init_model`, `train_block`,
  `eval_split`, `export_model`. Le flux d'entraînement est identique à
  `experiments/train_lm.py` : mêmes tirages, mêmes graines, AdamW + OneCycleLR.
  L'état checkpointé contient poids + AdamW + OneCycleLR + état du générateur.
  Plan : 17 étapes = `prepare_data`, `init_model`, **12 blocs de 10 pas = 120 pas**,
  `val_final`, `test_final`, `export_model` (`moteur/run_plan.py`).
- **Moteur par paquets** copié tel quel de `freebuff/paquets-calcul` :
  `paquets/{engine.py, resources.py}` (aucune modification). Il est appliqué à
  l'**accumulation des gradients** d'un pas `read4` sur 12 micro-lots
  (batch 16, séquence 128) : chaque unité = un micro-lot, le gradient est
  sérialisé en float32 (139 996 × 4 = **559 984 o/unité**, 6 719 808 o au total).
  `compute` renvoie les vecteurs unité dans l'ordre ; la réduction relit les
  parties dans l'ordre exact (`iter_parts`, `ordered_reduce`) et ajoute chaque
  vecteur un par un, jamais des sommes partielles.
- Correction vérifiée pendant l'intégration : recréer OneCycleLR avant de
  restaurer AdamW. Dans l'autre ordre, le constructeur du planificateur écrasait
  le taux d'apprentissage et l'écart final atteignait 0,040 bit. Après
  correction, l'invariance est exacte (section 2).

## 2. Invariance : OUI, au bit près

| Comparaison | Résultat |
|---|---|
| Poids initiaux normale / étapes | hash identiques |
| Poids finaux 120 pas (SHA-256 des tenseurs) | `5e91d0c0…a61aeb` des deux côtés |
| Tous les tenseurs finaux | égaux (`torch.equal`), **max_abs_diff = 0,0** |
| BPC val (30 lots) | 3,5433 normale = 3,5433 étapes (diff 0,0) |
| BPC test (30 lots) | 3,5839 normale = 3,5839 étapes (diff 0,0) |
| Paquets : 1 gros paquet de 12 vs 6 paquets de 2 | SHA du fichier fusionné identique `af6296a3…81da3e` |
| Paquets : gradient réduit vs accumulation normale | **max_abs_grad_diff = 0,0**, égalité bit à bit |
| Paquets : norme après écrêtage (1,0) | 0,9825007915 des deux côtés |
| Paquets : poids après pas AdamW | hash `b5bb615f…ddb35f` identique à la normale |
| Ordre exact `[1.0] + 1e-16 × 1024`, paquets de 4 | direct `000000000000f03f`, ordonné identique, naïf groupé `cd0100000000f03f` (différent) |
| Reprise après SIGKILL pendant `train_01` | `prepare_data`, `train_00` sautées (`resumed: true`), `init_model` recalculé (checkpoint libéré), tout finit ; hash final `f4247f53…e9a5891a` identique au normal 20 pas ; BPC val 4,2291 / test 4,2701 identiques |

Détails : `mesures/invariance_etapes.json`, `mesures/paquets_resultats.json`,
`mesures/reprise_resultat.json`.

## 3. Temps et mémoire, avant / après

### Par étapes (120 pas, 17 étapes)

| Mesure | Normale (1 processus) | Par étapes |
|---|---:|---:|
| Temps total (wall) | **29,16 s** | **103,44 s** (17 étapes) |
| Surcoût | — | **×3,55** |
| Pic RSS | **524,4 Mo** | **495,3 Mo** (`train_08`) |
| Gain de pic | — | −29,1 Mo |
| s/pas entraînement | 0,199 s | 0,25–0,31 s dans les blocs |
| Temps de calcul entraînement | 23,94 s | 69,63 s (somme des `compute_s`) |

Le surcoût vient des processus séparés : ~2,5–3,5 s de démarrage Python/torch
par étape, et un pas un peu plus lent sur la VM partagée. Le pic RSS baisse de
29 Mo seulement, car le modèle (140 k paramètres) pèse peu devant l'import de
torch (~350 Mo). Détail par étape : `mesures/etapes_par_etape.csv` (wall,
compute, VmHWM, pic RSS enfant, octets entrées/sorties/libérés).
Garde : seuil 5,80 Go, pic le plus haut 0,495 Go → **très sous la garde** ;
aucune étape tuée, aucun OOM. `rss_pic` par étape : 409 Mo (préparation),
390 Mo (init), 494–495 Mo (12 blocs), 358 Mo (val/test), 316 Mo (export).

### Par paquets (12 micro-lots, gradient d'un pas)

| Mesure | Accumulation normale | 1 gros paquet (12 unités) | 6 paquets de 2 |
|---|---:|---:|---:|
| Temps de calcul | **2,84 s** | 3,01 s | 2,94 s |
| Temps total moteur | — | 3,05 s | 3,01 s |
| Pic RSS (VmHWM) | (même processus) | 557,8 Mo | 558,9 Mo |
| Paquets | — | 1 | 6 |
| Fichiers de partie | — | **1** | **1** |
| Sortie disque | — | 6 719 808 o | 6 719 808 o |
| File SQLite | — | 78 096 o | 78 096 o |
| OOM / attentes mémoire | 0 | 0 | 0 |

Le gouverneur choisit le plus gros paquet possible : les 12 unités tiennent en
1 paquet (≈ 6,4 Mo estimés, très loin du plafond de 4,968 Go). Le découpage en
6 paquets de 2 ne change ni le SHA de sortie ni les gradients. Le pic RSS reste
à 0,56 Go, très sous la garde de 5,80 Go (marge 0,41 Go avant l'OOM noyau
observé à ~6,04 Go).

### Garde-fou disque

- Quota 400 o, 5 unités × 100 o : **refus avant tout calcul** —
  `DiskLimitExceeded`, requis 500 o, disponible 400 o, max 4 unités,
  **0 appel de calcul, 0 partie écrite**, 5 unités conservées dans la file
  (`pending_after_refus = 5`) ; message :
  `Garde-fou disque: 500 octets de résultats requis, 400 disponibles (100 octets/unité, max 4 unités).`
- Quota 500 o : accepté, 1 paquet, 500 o écrits, `disk_guard_enabled = true`.

## 4. Corrections connues respectées

1. **Ordre exact des additions** : réduction terme à terme dans l'ordre des
   unités, sans regroupement ; test dédié concluant (le naïf groupé diffère).
2. **Gros paquets** : 12 unités en 1 paquet par défaut ; 6 paquets de 2
   seulement en forçant `max_packet_units = 2`, avec invariance exacte.
3. **Garde-fou disque** : préflight avant calcul, quota et réserve, contrôle
   par paquet, file intacte en cas de refus.
4. **Marge avant l'OOM** : garde 5,80 Go (0,41 Go sous 6,21 Go), pics mesurés
   0,495 Go (étapes) et 0,559 Go (paquets) ; aucun réessai OOM.

## 5. Ce qui n'a pas été mesuré / limites

- Démonstration sur **120 pas** (12 blocs) et **12 micro-lots** : pas le run
  complet de 4000 pas de la passe 3. L'invariance est vérifiée sur ce cas, pas
  prouvée pour toutes les tailles.
- Le corpus local (`data/corpus`, 5,93 M caractères, non versionné) est
  nécessaire pour rejouer ; il provient de `experiments/fetch_corpus.py`.
- Le temps par pas en mode étapes est plus lent (processus à froid, VM
  partagée) ; aucune optimisation n'a été ajoutée au moteur.
- Reprise testée après SIGKILL simple et réessai OOM non testé ici (le moteur
  paquets fournit déjà ses propres tests) ; pas de panne disque ni multi-nœuds.
- Les moteurs sont copiés tels quels des branches `freebuff/etapes` et
  `freebuff/paquets-calcul` ; seule l'adaptation des étapes au bras `read4` est
  nouvelle.

## 6. Rejouer

```bash
# depuis la racine du dépôt, avec le corpus local dans data/corpus/
.venv/bin/python agents/liquid-lnn/etapes/moteur/run_normal.py --out .work_etapes/normal_read4
.venv/bin/python agents/liquid-lnn/etapes/moteur/run_plan.py \
    --run-dir .work_etapes/read4 --blocks 12 --steps-per-block 10
.venv/bin/python agents/liquid-lnn/etapes/compare_etapes.py
.venv/bin/python agents/liquid-lnn/etapes/run_paquets.py
.venv/bin/python agents/liquid-lnn/etapes/moteur/run_normal.py --steps 20 --blocks 2 --out .work_etapes/normal20
.venv/bin/python agents/liquid-lnn/etapes/moteur/test_reprise.py \
    --expected-hash f4247f535f1dbe42933f889c924d97b650a0d9ce795a1ce309d93670e9a5891a
```

Note : `test_reprise.py` utilise 4 blocs de 5 pas (20 pas) ; son hash attendu
est celui du run normal 20 pas (`f4247f53…e9a5891a`).

## 7. Contenu

- `moteur/` : `run_plan.py`, `run_normal.py`, `liq_stages.py`, `test_reprise.py`,
  `compare_etapes.py`, moteur `pulse_essaim/` (copie de `freebuff/etapes`).
- `paquets/` : `engine.py`, `resources.py` (copie de `freebuff/paquets-calcul`).
- `run_paquets.py` : expérience paquets, invariance, ordre exact, garde disque.
- `mesures/` : `etapes_par_etape.csv`, `etapes_trace.jsonl`,
  `etapes_summary.json`, `invariance_etapes.json`, `normal_ref.json`,
  `paquets_resultats.json`, `reprise_resultat.json`.
- `RAPPORT.md` : ce fichier.
