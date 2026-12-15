# pulse-essaim — exécution par étapes : moteur, briques, mesures

Date : 15 décembre 2026. Tout ce qui suit a été exécuté et mesuré sur une VM Linux
(4 cœurs, 8 321 658 880 octets de RAM = 7,75 Gio, sans swap), avec Python 3.12.3,
numpy 2.5.5 et torch 2.15.0+cpu. Le plafond cible annoncé est 6,21 Go (10⁹ octets).
Les chiffres de ce rapport viennent des traces JSONL `runs/*/trace.jsonl` de l'exécution
originale ; seul le résumé agrégé `runs/summary.json` est publié ici, avec le code.

## 1. Ce que fait le moteur (`pulse_essaim/engine.py`, `measure.py`, `ckpt.py`)

- Une étape = un processus séparé. Le worker charge ses entrées depuis des
  checkpoints disque, calcule, écrit ses sorties, puis meurt. Toute sa RAM est
  rendue à l'OS avant l'étape suivante.
- Le parent ne garde aucun tenseur. Pour chaque étape il vérifie les entrées,
  lance le worker, mesure le temps et le pic RSS (`wait4` `ru_maxrss` + lecture
  live de `/proc/<pid>/status`), applique la garde, supprime les entrées
  consommées et écrit une ligne JSONL.
- Chaque ligne de trace contient : `wall_s`, `compute_s`, `vmhwm`, `child_peak_rss`,
  `alloc_bytes`, tailles des entrées/sorties, `freed_bytes`, métriques internes.
- Checkpoints atomiques : fichier `.tmp` + `fsync` + `rename`. Formats `.npy`,
  `.pt`, `.json`, `.bin`.
- Libération : l'entrée d'une étape est supprimée après le succès de cette étape
  (sauf `keep_inputs`). En cas d'échec ou d'arrêt de la garde, elle est conservée.
- Reprise : `trace.jsonl` marque les étapes `ok` avec sorties présentes. Avec
  `--resume` elles sont sautées ; l'étape interrompue est relancée ; un checkpoint
  amont déjà libéré est recalculé.
- Garde : le parent surveille le RSS toutes les ~4 ms, le worker a aussi un thread
  de garde toutes les 5 ms. Au-delà du seuil : `SIGKILL` parent ou `os._exit(42)`
  worker, statut `guard_killed`.

Commande type : `.venv/bin/python -m pulse_essaim.engine --plan runs/<plan>/plan.json --resume`.
Les scripts `run_b1_bpe.py` … `run_b8_resume.py` construisent et exécutent les plans.

## 2. Montée à l'échelle sans saturation

### Réseau 350 couches × 4096 neurones, 512 liens par neurone

Poids total à l'échelle ×1 : 350 × 4096 × 512 × 4 + biais = 2 941 747 200 octets (2,94 Go).

| Échelle | Neurones | Poids si tout chargé | Par étapes (350 étapes) : pic RSS | Par étapes : calcul / wall | Tout d'un coup : pic RSS | Tout d'un coup : statut |
|---|---:|---:|---:|---:|---:|---|
| ×1 | 1 433 600 | 2,942 Go | 48,2 Mo | 16,8 s / 152,9 s | 2,981 Go | ok, 14,7 s |
| ×2 | 2 867 200 | 5,883 Go | 56,6 Mo | 27,9 s / 182,7 s | 5,801 Go | arrêté par la garde (seuil 5,80 Go) |
| ×4 | 5 734 400 | 11,766 Go | 73,4 Mo | 37,5 s / 145,6 s | 5,801 Go | arrêté par la garde (seuil 5,80 Go) |

- Allocation par étape : 8,42 / 16,84 / 33,69 Mo. Checkpoint d'activation : 2 176 octets
  par couche. L'activation d'entrée est supprimée après chaque étape.
- À ×1, le résultat final est identique en mode étapes et en mode « tout d'un coup » :
  norme L2 de sortie 0,0882 dans les deux cas.
- Avec l'ancien seuil 6,10 Go : « tout d'un coup » ×2 a terminé à 5,918 Go (81,3 s) ;
  ×4 a été arrêté à 6,101 Go.
- Le temps par passage n'est pas celui de la référence : 14,3 s en « tout d'un coup »
  ×1, contre 0,0493 s annoncé. Les poids sont régénérés par PRNG à chaque couche, pas
  lus depuis un fichier de 2,9 Go. L'exactitude (0,0253 → 0,2885) n'a pas été testée.

### Entraînement : lots « tout d'un coup » contre micro-lots accumulés

| Mode | Lot effectif | Pic RSS | Statut | Temps |
|---|---:|---:|---|---:|
| Tout d'un coup | 128 | 1 836 Mo | ok | 6,76 s |
| Tout d'un coup | 512 | 5 809 Mo | arrêté par la garde | 7,32 s |
| Tout d'un coup | 1024 | 5 802 Mo | arrêté par la garde | 6,87 s |
| Tout d'un coup | 2048 | 5 803 Mo | arrêté par la garde | 7,76 s |
| Micro-lots de 16 accumulés | 128 | 550,0 Mo | ok (1 étape) | 7,2 s |
| Micro-lots de 16 accumulés | 512 | 551,8 Mo | ok (2 étapes) | 14,1 s |
| Micro-lots de 16 accumulés | 2048 | 553,6 Mo | ok (8 étapes, 128 micro-lots) | 54,0 s |

- Les gradients accumulés sont checkpointés sur disque : 2 422 272 octets de gradients,
  fichier d'état complet 4 922 313 octets.
- Pertes mesurées sur un pas depuis l'initialisation : ~6,94. Norme de gradient :
  1,08 (lot 128), 2,17 (lot 512), 8,64 (lot 2048). Les mises à jour sont réelles.

### Spécialistes denses (interdit)

Table dense 1 000 000 × 4096 float32 = 16 384 000 000 octets (16,384 Go).
Matérialisée par morceaux sans libération : arrêtée par la garde à 5,803 Go en 4,82 s.

## 3. Seuil de garde à 5,80 Go, et pourquoi

- Plafond annoncé : 6,21 Go. Seuil retenu : **5,80 Go**, soit 0,41 Go de marge.
- Pourquoi pas 6,10 Go : avec ce seuil, lors des essais de gros lots torch,
  le noyau a tué le processus par OOM (SIGKILL, signal 9) à environ **6,04 Go de RSS**,
  avant que la garde ne réagisse (croissance trop rapide entre deux mesures).
  Traces conservées dans `runs/old_guard610_*` à l'exécution.
- Après passage à 5,80 Go, tous les dépassements (réseau ×2 et ×4, table dense,
  lots 512 / 1024 / 2048) ont été arrêtés proprement entre 5,801 et 5,809 Go.
- Règle : garder au moins 0,3–0,4 Go sous le plafond réel. Sur le PC de Timothée,
  valider 5,70–5,80 Go par une mesure directe.

## 4. Reprise après arrêt (test réel)

Plan d'entraînement de 6 blocs de 25 pas. Le groupe de processus du runner
(`start_new_session=True`) a été tué par `SIGKILL` pendant `train_01`, après
`init_model` et `train_00` (pas 25). Relance avec `--resume` :

- `init_model` recalculé (son checkpoint avait été libéré par `train_00`) ;
- `train_00` sauté (`resumed: true`) ;
- `train_01` … `train_05`, `val_final`, `test_final`, `export_model` terminés ;
- 0 échec. Rapport : `runs/summary.json` → `b8_resume`.

## 5. Les 8 briques (chiffres mesurés)

| Brique | Découpe / échelle | Allocation par étape | Pic RSS | Temps | Verdict |
|---|---|---|---:|---:|---|
| 1. BPE 1024 + socle de langue | BPE : 25 étapes (4 comptages, 15 blocs de 64 fusions, 3 encodages) ; LM : 26 étapes (init, 15 blocs × 200 pas = 3000 pas, évals, export) | BPE ≤ 5 Mo ; LM 24,8 Mo alloués + état 7,41 Mo | BPE 240 Mo (import torch), sinon ≤ 89 Mo ; LM 629 Mo | BPE 16,0 s ; LM 781,6 s (665,6 s calcul) | réussi ; 605 568 params (réf. 605 538, +30) ; bpc val 1,9230 / test 1,8876 |
| 2. Normalisation avant lecture | 3 étapes : ajout + 300 pas sur 96 params, évals val/test | 384 octets pour la couche | 445 Mo (runtime torch) | 146,2 s | partiel / négatif : test 1,8876 → 1,9369 ; amélioration de la référence non reproduite |
| 3. Sélection | 4 blocs de 250 k (1 M) ou 16 blocs (4 M) + contrôle ; table 2¹⁹ × 8 o = 4 194 304 o | 12,9 Mo | 95,0 Mo (constant) | 1 M : 28,4 s (25,6 µs/signal) ; 4 M : 69,7 s (16,0 µs/signal) | réussi ; compteurs exacts (sum_n = 1 000 000 / 4 000 000) ; perf ~12 µs non atteinte (min 13,2) |
| 4. Clés `A7§1§12§` | 8 blocs de 200 k + fusion + test session pour 1 433 600 ; 29 blocs pour 5 734 400 | 5,09 Mo par bloc | 147,9 Mo (fusion) ; 491,2 Mo à ×4 | 15,6 s ; 53,7 s à ×4 | réussi ; 0 doublon sur 1 433 600 et 5 734 400 ; 0 collision 12→13 |
| 5. Réseau 350 × 4096 | 350 étapes de 1 couche ; ×1/×2/×4 en largeur | 8,42 / 16,84 / 33,69 Mo | 48,2 / 56,6 / 73,4 Mo | 152,9 / 182,7 / 145,6 s de wall | réussi pour l'échelle ; temps non comparable ; exactitude non testée |
| 6. Spécialistes 99 o | 1 M : 4 blocs de 250 k ; capacité : 16 blocs ; dense : 1 étape | 24,75 Mo par bloc | 86,7 Mo | 1 M : 6,75 s ; 3 977 792 : 24,4 s ; dense arrêté en 4,82 s | réussi ; 99 o/neurone exact ; 99 000 000 o pour 1 M ; 393 801 408 o pour 3 977 792 |
| 7. Génération | 3 graines × 6 blocs de 16 jetons (prompt 32), cache KV checkpointé | KV max 487 680 o | 263 Mo | 18 étapes, 73,0 s (27,8 ms/jeton) | réussi ; bpc 3 graines 1,9395 ± 0,0081 |
| 8. Entraînement | 15 blocs × 200 pas ; lots naïfs 128→2048 ; accumulation 16 micro-lots jusqu'à 2048 ; test de reprise | 24,8 Mo + gradients 2,42 Mo | 629 Mo (entraînement) ; 554 Mo (accumulation) | 13 min pour 3000 pas ; relance test 54 s | réussi ; lots naïfs ≥ 512 arrêtés par la garde ; reprise validée |

Détails utiles :

- BPE : 108 caractères de base + 916 fusions = 1024 jetons ; 2 725 399 caractères
  d'entraînement → 1 054 633 jetons (2,584 caractères/jeton) ; validation 91 977,
  test 92 516. Aller-retour d'encodage vérifié.
- Modèle : vocab 1024, d = 48, séquence 128, 10 blocs, MLP 416, tête non liée.
  BPC validation : 2,4554 (400 pas) → 2,2677 (800) → 2,1430 (1200) → 2,0623 (1600)
  → 1,9994 (2000) → 1,9560 (2400) → 1,9299 (2800) → 1,9230 (3000). Test 1,8876.
  Ces valeurs sont les nôtres (corpus Gutenberg, tokenizer maison).
- Normalisation : params 605 664 = 605 568 + 96. BPC test base 1,8876 → couche non
  entraînée 2,4183 → 96 params entraînés 1,9369. Validation 1,9230 → 1,9671.
- Sélection : table 4 Mio (2¹⁹ cases × 8 o), 2048 références, 50 voisins, 13 = 25 %.
  Table réécrite à chaque bloc : 16,8 Mo (1 M) / 67,1 Mo (4 M). Distances moyennes :
  45,19 (50 voisins) et 37,49 (13 plus proches).
- Clés : clé de session exacte `A7§1§12§` (11 octets) ; clé de neurone = clé de session
  + indice (`A7§1§12§0`). Empreintes FNV-1a 64 bits triées.
- Spécialistes : type numpy de 99 octets exactement (8 liens uint32, 8 poids int16,
  échelle/tag/naissance/checksum, 39 octets de méta). 3 977 792 neurones =
  15 × 24 750 000 + 22 551 408 = 393 801 408 octets. Inférence : 254 578 688 MACs,
  pic 86,7 Mo.
- Génération : bpc par graine 1,9485 / 1,9411 / 1,9290 ; textes français approximatifs.

## 6. Ce qui reste à faire

1. Obtenir le code et les données d'origine pour reproduire les chiffres exacts :
   605 538 paramètres, bpc 1,972 / 2,194, normalisation 2,5232 → 2,3547,
   0,0493 s par passage, exactitude 0,0253 → 0,2885.
2. Lire les poids du réseau depuis un fichier mmap de 2,9 Go au lieu de les
   régénérer par PRNG, pour un temps de passage comparable.
3. Refaire la brique 2 avec un entraînement complet depuis zéro (pas 96 paramètres
   sur un cœur gelé).
4. Vectoriser la mise à jour de la table de sélection pour viser ~12 µs/signal.
5. Trier les clés par morceaux pour éviter le pic de 491 Mo à ×4.
6. Valider le seuil de garde sur le vrai PC (notre VM a montré un OOM caché à
   environ 6,04 Go avec une garde à 6,10 Go).
7. Faire 3 entraînements complets si « bpc sur 3 graines » signifie 3 graines
   d'entraînement (notre test : 3 sous-échantillons du test et 3 graines de génération).

## 7. Rejouer

```bash
python3 -m venv .venv
.venv/bin/pip install numpy
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
# récupérer les 5 livres Gutenberg (13846, 17489, 17494, 17518, 17519) dans data/pg*.txt
.venv/bin/python -m pulse_essaim.corpus          # découpe train/val/test
.venv/bin/python run_b1_bpe.py                    # BPE 1024 en étapes
.venv/bin/python run_b1_lm.py                     # modèle + 3000 pas (~13 min)
.venv/bin/python run_b2.py                        # normalisation +96
.venv/bin/python run_b3.py --queries 1000000 4000000
.venv/bin/python run_b4.py --neurons 1433600 5734400
.venv/bin/python run_b5.py --mode staged --scales 1 2 4
.venv/bin/python run_b5.py --mode naive --scales 1 2 4
.venv/bin/python run_b6.py --mode 1m ; .venv/bin/python run_b6.py --mode capacity ; .venv/bin/python run_b6.py --mode dense
.venv/bin/python run_b7.py
.venv/bin/python run_b8.py --mode all
.venv/bin/python run_b8_resume.py
.venv/bin/python analyze.py > runs/summary.json
```

## 8. Contenu publié

- `pulse_essaim/` : moteur, mesure, checkpoints, BPE, modèle, briques, étapes.
- `run_*.py`, `analyze.py` : plans et exécution.
- `runs/summary.json` : résumé agrégé des traces (pas les traces complètes).
- Pas de poids, pas de corpus brut, pas de `__pycache__`, pas de `.venv`.
