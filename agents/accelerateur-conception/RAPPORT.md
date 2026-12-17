# RAPPORT — Accélérateur de gestion des paquets de calcul (pulse-essaim)

## Verdict honnête

- **Réussi sur la gestion des paquets de calcul** : pour les charges où la
  gestion domine (petites unités, beaucoup de paquets), l'accélérateur réduit
  le temps de gestion CPU de **×1,7 à ×12,4** et le temps total de **×1,5 à
  ×16,3** (mural) / **×1,25 à ×11,0** (CPU), avec **sorties identiques au bit
  près** (SHA-256 égaux aux 5 cas du banc et aux pas réels du socle).
- **Partiel / neutre sur les pas réels d'entraînement du socle 10.1 tels qu'ils
  sont paquetés aujourd'hui** : un paquet = un pas complet (0,67 s CPU), la
  gestion ne pèse que **3,0 % du pas en direct** et **4,9–5,2 % via le moteur
  de paquets**. Le gain total mesuré sur 4 pas est dans le bruit
  (CPU ×0,95 à ×1,01 ; mural ×0,96 à ×1,03), même si la file disque passe de
  78 096 o à 498–996 o (×78 à ×157 moins) et la gestion CPU ps1 de 0,1406 s à
  0,1094 s sur 4 pas (×1,29, soit 2 ticks de 15,6 ms).
- **Ce qui ne gagne pas** : mmap (Windows), checkpoint asynchrone sur un modèle
  de 7,3 Mo, gouverneur mesuré à chaque paquet, prélecture quand le calcul ne
  rend pas la main (gain faible ici : 1,3 % mural dans notre test avec calcul
  qui dort).
- **Ce qui reste** : brancher l'accélérateur dans la boucle d'entraînement
  10.1 n'a d'intérêt que si le découpage devient plus fin (plusieurs paquets
  par pas ou sorties de couches) ; sur un pas monolithique, le calcul est ~97 %
  du temps et aucune optimisation de gestion ne peut le changer.

---

## 1. Protocole

- PC Windows partagé : 8 CPU logiques (`os.cpu_count()`), RAM totale mesurée
  17 119 600 640 o (~17,1 Go ; 6,85 Go disponibles en fin de mesure), Python
  3.12.10, torch 2.15.0+cpu, numpy 2.5.5, psutil 7.2.2. D'autres agents et
  `run_palier2.py` tournaient pendant les mesures.
- Processus lourds **séquentiels**, 1 thread (`OMP/OPENBLAS/MKL_NUM_THREADS=1`),
  priorité abaissée (`BELOW_NORMAL_PRIORITY_CLASS`), sous-processus séparés
  pour le socle, runs détachés et reprenables.
- Temps mural (`perf_counter`) **et** temps CPU processus (`process_time`,
  résolution Windows 15,625 ms : les petites durées sont quantifiées, d'où des
  charges dimensionnées et des médianes de 3 répétitions). Pic RSS : garde
  Win32 + `PeakWorkingSetSize`. Disque : taille réelle du dossier de travail.
- **Socle réel** : poids `base_s0.pt` et `e10_tok.pt` du 10.1 (lus en lecture
  seule depuis `work/repo/agents/etape10-exec/work/`, non poussés), pas
  2801–2804, `one_step` identique à `palier101.train_socle`, 4 pas par essai,
  3 répétitions. Trois moteurs comparés : boucle directe, moteur de référence
  `agents/paquets-calcul/engine.py` (inchangé) avec shim Windows
  `resources_nt`, et accélérateur (`accel/`), tailles de paquet 1 et 2.
- **Banc de paquets** : sortie de 32 o par unité (`sha256` d'E/S) pour isoler
  la gestion ; 5 cas dont 4 tailles de paquet (1, 16, 64, 256, 512 unités),
  données `range` (intervalles) et `payload` (objets picklés), 3 répétitions
  par moteur. `total_s` = temps de `run` seul (hors fusion) ; la fusion est
  chronométrée à part. `gestion CPU = CPU processus − CPU calcul de référence
  − enqueue`, mesuré.
- **Options** : ablations médiane de 3 répétitions (2 pour la prélecture, calcul
  qui dort 2 ms/paquet) ; mmap sur 64 Mio de parties ; rotation sur 16 paquets.

---

## 2. Coût réel actuel sur le vrai entraînement du socle (10.1)

Source : `mesures/socle.json`, `mesures/socle.csv`.

### 2.1 Boucle directe (référence de calcul), 4 pas 2801–2804, médiane 3 reps

| Indicateur | Valeur mesurée |
|---|---:|
| Temps mural | **0,7539 s/pas** (total 3,0168 s) |
| Temps CPU processus | **0,6680 s/pas** (total 2,6719 s) |
| Pic RSS | **528,8 Mo** (garde) / **536,9 Mo** (WSET max) |
| Disque | checkpoint **7 328 908 o** (7,33 Mo), journal **1 748 o**, dossier 7 329 608 o |
| Calcul du modèle | **0,7312 s/pas** de mur, soit ~97 % |
| Gestion | **0,0252 s/pas**, soit **3,03 %** du mur |

Décomposition par phase (médianes indépendantes, mur par pas ; la somme
dépasse légèrement le total à cause du bruit de charge sur PC partagé) :

| Phase | Mur médian / pas |
|---|---:|
| forward | 0,2803 s |
| perte | 0,0048 s |
| backward | 0,4452 s |
| clip | 0,0027 s |
| AdamW | 0,0161 s |
| chargement du lot | 0,00055 s |
| log | 0,00050 s |
| checkpoint forcé (1 fois sur 4 pas, amorti) | 0,01235 s (7,33 Mo : 0,0494 s mur, 0,0156 s CPU mesuré) |

Hors checkpoint forcé (qui n'a lieu que toutes les ~200 étapes en vrai), la
gestion est ≈ 0,006–0,010 s/pas, soit **~1 %** ; un checkpoint réel coûte
0,0494 s, soit **0,00025 s/pas amorti** sur 200 pas.

### 2.2 Même entraînement via le moteur de paquets (avant / après)

| Config | Paquets | Mur/pas | CPU/pas | Gestion CPU (4 pas) | Part gestion | Pic RSS | Dossier travail | File disque | Bit identique |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| référence ps1 | 4 | 0,7299 s | 0,6211 s | 0,1406 s | 5,20 % | 528,9 Mo | 10 614 504 o | 78 096 o (SQLite) | oui |
| référence ps2 | 2 | 0,7331 s | 0,6563 s | 0,1406 s | 4,92 % | 539,3 Mo | 10 614 504 o | 78 096 o | oui |
| accélérateur ps1 | 4 | 0,7663 s | 0,6602 s | **0,1094 s** | 3,98 % | 526,9 Mo | **10 537 404 o** | **996 o** (journal) | oui |
| accélérateur ps2 | 2 | 0,7262 s | 0,6523 s | 0,1406 s | 5,32 % | 529,5 Mo | **10 536 906 o** | **498 o** | oui |

Gains totaux : ps1 CPU **×0,95**, mural **×0,96**, gestion CPU **×1,29**
(0,031 s sur 4 pas = 2 ticks de 15,6 ms, non significatif) ; ps2 CPU **×1,01**,
mural **×1,03**, gestion **×1,00**. Conclusion : **pas de gain total mesurable
sur le socle** ; la gestion est déjà marginale, et elle est dominée par
l'écriture/hachage des instantanés de 2,63 Mo par pas (10,54 Mo de parties)
plus que par SQLite. La file disque, elle, est bien réduite (×78–157 moins) et
le dossier de travail de ~77 Ko.

### 2.3 Checkpoint (7,33 Mo)

| Méthode | Mur | CPU | Taille | Rechargement |
|---|---:|---:|---:|---|
| `torch.save` temporaire + `os.replace` (référence) | **0,0361 s** | **0,03125 s** | 7 327 798 o | identique |
| `AsyncCheckpointWriter` (sérialisation mémoire + thread) | 0,0620 s (0,0515 + 0,0105) | 0,0625 s (0,046875 + 0,015625) | 7 326 489 o | tenseurs identiques |

Le checkpoint asynchrone **ne gagne pas** ici : `torch.save` vers `BytesIO`
ajoute une copie mémoire de 7,3 Mo et coûte plus de CPU ; le gain potentiel
(recouvrir l'écriture par le pas suivant) est au mieux ~10 ms, pour un
checkpoint de 0,036 s toutes les 200 étapes. À réserver aux gros modèles ou
disques lents.

---

## 3. Invariance bit à bit

Source : `mesures/invariance.json` (tous les contrôles `all_passed: true`,
15,8 s) et `mesures/socle.json`.

- Synthétique `range` et `payload`, paquets 1/17/64/128 : SHA de sortie égaux
  référence / accélérateur / calcul direct.
- Réduction flottante `<d` sur 6 000 doubles, paquets 37 et 501 : bits
  identiques à la somme séquentielle, y compris après reprise et rotation.
- Panne simulée au 4e paquet, rotation à 2 Ko, queue tronquée : sortie finale
  identique après reprise par rejeu du journal.
- **Socle réel** (2 pas dans `run_tests.py`, 4 pas dans `socle.json`) :
  - `state_sha256` : `952c1eec2e71ca77018bbaa8635b58d4a9a9278db50b63aa0dc2effc23f78624`
  - `snapshots_sha256` : `b3b6c3538beab36cc5a09f88f548a58719efa8c8c5dfa01c37f5baed1f3af2a2`
  - `loss_hex` : `0x1.cb51ca0000000p+1`, `0x1.c13a9a0000000p+1`,
    `0x1.d8ed7600000000p+1`, `0x1.c8ba7e0000000p+1`
  - `checkpoint_model_hash` : `9cff4edb5b4e71c5a284eb01129c527e3651ec7debedab2ac20e877628da3638`
  - identiques pour la boucle directe, le moteur de référence (ps1, ps2) et
    l'accélérateur (ps1, ps2).
- L'accélérateur n'effectue **aucune opération flottante** : il transporte,
  hache (SHA-256) et écrit les octets produits par `compute`, dans l'ordre
  exact des unités et des parties. L'ordre des réductions flottantes de
  l'appelant (`ordered_reduce`) est inchangé.

---

## 4. Ce que la couche déplace (détail dans `SPEC.md`)

- **SQLite → journal binaire en ajout seul** `queue.journal` (enregistrements
  `ENQ_RANGE`, `ENQ_PAYLOAD`, `PACKET`, CRC32, validation groupée en un
  `write`, reprise par rejeu + troncature de queue invalide).
- **Re-picklage des restes de lot supprimé** : `payload.bin` en ajout seul,
  lot de tête décodé une fois et tranché par offsets.
- **Écriture des parties asynchrone bornée** (double tampon, 2 paquets en vol,
  SHA-256 dans le thread d'E/S, fichier tamponné 1 Mo, flush avant validation).
- **Coalescence des petites sorties** (≤ 64 Ko regroupées en blocs ≤ 1 Mo,
  un seul `write` par bloc).
- **Gouverneur piloté par mesures réelles** : tailles disque suivies en
  mémoire (zéro `stat`), CPU/RAM système mutualisés sur 20 ms, RSS à chaque
  paquet, pic `PeakWorkingSetSize`, marge de sécurité 80 %, garde disque
  inchangée.
- **Prélecture du lot picklé suivant** dans un thread (utile si `compute` rend
  le GIL, ce que font les noyaux torch).
- **Windows natif** : `resources_nt.py` (`GetProcessMemoryInfo`,
  `GlobalMemoryStatusEx`, `GetSystemTimes`, repli psutil), `os.replace`,
  fermeture des descripteurs avant mmap/suppression.
- **Checkpoint asynchrone** (`accel/ckpt_async.py`) disponible mais non
  recommandé sur le socle 10.1 (voir § 2.3).

Coût des mesures Win32 (temps CPU, `invariance.json`) : RSS **3,9 µs**, pic
**3,9 µs**, RAM disponible **3,9 µs**, `CpuMeter.sample` **36,5 µs** (mur
300 µs sous charge) contre psutil RSS **9,4 µs** et RAM disponible **46,9 µs**.

Profil cProfile (surcharge du profileur incluse, `mesures/profile.json`) :

| Cas | Référence | Accélérateur |
|---|---:|---:|
| 600 micro-paquets ps1 | 0,572 s : `nt.stat` 0,263 s (1 809 appels), `_win_cpu_times` 0,068 s, SQLite `execute` 0,024 s (1 801), `_win_sys_mem` 0,018 s, `_win_mem` 0,014 s, sampleur 0,011 s | **0,108 s** (×5,3 moins) : `mem_available` 0,0085 s (15 appels), `add_packet_record` 0,0105 s cumulé (600), `plan_packet` 0,0107 s cumulé (600), `_win_mem` 0,0065 s (611), `_win_sys_mem` 0,0051 s (615) |
| 4 096 unités range ps64 | 0,150 s : `nt.stat` 0,0403 s (201 appels), `_win_cpu_times` 0,0133 s (67) | **0,050 s** : hachage du calcul de test 0,0251 s cumulé, `add_packet_record` 0,0043 s (64) |

Les appels `stat` par paquet, le re-picklage, les requêtes SQLite et la mesure
CPU/RAM système par paquet ont bien disparu du chemin chaud.

---

## 5. Chiffres avant / après — banc de paquets

Source : `mesures/packets.json`, `mesures/packets.csv` (médianes de 3
répétitions, sorties 32 o/unité, `run` seul sans fusion).

| Cas (unités × taille) | Paquets | Mur réf → accel (gain) | CPU réf → accel (gain) | Gestion CPU réf → accel (gain) | Part gestion | Pic RSS réf → accel | Dossier réf → accel | File disque réf → accel | Fusion réf → accel |
|---|---:|---|---|---|---:|---|---|---|---|
| `micro2000` 2 000 × 1 | 2 000 | 2,6782 → **0,1641 s** (**×16,3**) | 1,5469 → **0,1406 s** (**×11,0**) | 1,5259 → **0,1359 s** (**×11,2**) | 98,6 → 96,6 % | 31,0 → 30,2 Mo | 883 696 → **478 071 o** | 819 696 → 414 071 o | 0,0358 → 0,0276 s |
| `range_ps64` 32 768 × 64 | 512 | 0,6749 → **0,1564 s** (**×4,32**) | 0,5625 → **0,1250 s** (**×4,5**) | 0,4844 → **0,0391 s** (**×12,4**) | 86,1 → 31,2 % | 35,8 → 35,8 Mo | 1 287 352 → **1 179 648 o** | 238 776 → 131 072 o | 0,0450 → 0,0290 s |
| `range_ps512` 32 768 × 512 | 64 | 0,2396 → **0,1306 s** (**×1,84**) | 0,1562 → **0,1250 s** (**×1,25**) | 0,0781 → **0,0469 s** (**×1,67**) | 50,0 → 37,5 % | 35,4 → 35,8 Mo | 1 147 272 → **1 065 024 o** | 98 696 → 16 448 o | 0,0309 → 0,0243 s |
| `payload_ps16` 8 192 × 16 | 512 | 0,7817 → **0,1184 s** (**×6,60**) | 0,4844 → **0,0781 s** (**×6,2**) | 0,4492 → **0,0430 s** (**×10,45**) | 93,9 → 58,3 % | 31,1 → 30,1 Mo | 657 480 → **469 672 o** | 395 336 → 207 528 o | 0,0341 → 0,0232 s |
| `payload_ps256` 16 384 × 256 | 64 | 0,1679 → **0,1131 s** (**×1,49**) | 0,1250 → **0,0781 s** (**×1,60**) | 0,0820 → **0,0391 s** (**×2,1**) | 62,5 → 41,7 % | 33,1 → 33,2 Mo | 903 144 → **756 695 o** | 378 856 → 232 407 o | 0,0285 → 0,0321 s |

Débit (unités/s mural) : `micro2000` 747 → **12 187** ; `range_ps64`
48 556 → **209 527** ; `range_ps512` 136 740 → **250 961** ; `payload_ps16`
10 480 → **69 209** ; `payload_ps256` 97 572 → **144 917**. Tous les SHA de
sortie sont identiques (`bit_identical: true`, 5/5 cas, 3/3 répétitions).
Pic RSS stable (~30–36 Mo), jamais supérieur à la référence ; disque réduit de
7 % à 46 % selon le cas. Les gains relatifs sont plus modestes quand les
paquets sont gros (64 paquets) et que le calcul synthétique pèse plus lourd ;
sur `range_ps512` et `payload_ps256` le CPU quantifié à 15,6 ms rend les
ratios CPU imprécis (±1 tick).

---

## 6. Ce qui gagne, ce qui ne gagne pas (ablations, `mesures/options.json`)

| Cas / variante (médiane) | Mur | CPU |
|---|---:|---:|
| `micro2000` défaut (coalescence + async + cache gouverneur 20 ms) | **0,168 s** | 0,141 s |
| `micro2000` sans coalescence | 0,302 s | 0,312 s |
| `micro2000` sans thread d'écriture (inline tamponné) | 0,208 s | 0,141 s |
| `micro2000` sans échantillonneur RSS 5 ms | 0,199 s | 0,141 s |
| `micro2000` sans prélecture (un seul lot ici) | 0,174 s | 0,141 s |
| `micro2000` gouverneur mesuré à chaque paquet (`governor_refresh_s=0`) | 0,632 s | 0,234 s |
| `range_ps64` (65 536 u) défaut | **0,274 s** | 0,266 s |
| `range_ps64` sans coalescence | 0,396 s | 0,312 s |
| `range_ps64` gouverneur mesuré à chaque paquet | 0,456 s | 0,312 s |
| `range_ps64` hacheur sur le thread principal | 0,274 s | 0,250 s |
| `range_ps64` sans échantillonneur | 0,270 s | 0,250 s |
| Prélecture (8 000 dicts, calcul dort 2 ms, médiane 2) avec → sans | **1,413 s** → 1,432 s | 0,250 → 0,406 s (bruité) |
| Fusion 64 Mio mmap désactivé → activé | **0,375 s** → 0,396 s | 0,375 → 0,422 s |
| Rotation 2048 o (16 paquets) | 16 fichiers, SHA correct, 32 768 o | — |

- **Gagnent clairement** : suppression de SQLite/re-picklage/stat, coalescence
  des petites sorties (×1,45–1,8 mural sur les petits paquets), cache des
  mesures système 20 ms (×1,7–3,8 mural : c'est le poste le plus coûteux quand
  on mesure chaque paquet), écriture asynchrone tamponnée (mur ×0,81 par
  rapport à l'inline sur micro2000), API Win32 à la place de psutil/`/proc`.
- **Ne gagnent pas / marginaux** : mmap sur Windows (plus lent en CPU, aucun
  gain mural sur 64 Mio ; désactivé par défaut), checkpoint asynchrone sur
  7,3 Mo (§ 2.3), échantillonneur 5 ms (coût nul au CPU, mur dans le bruit ;
  gardé pour la sécurité du pic par paquet), prélecture (1,3 % mural ici,
  gain borné par le temps de décodage du lot ; utile seulement si le calcul
  long libère le GIL ou dort), hachage dans le thread d'E/S (neutre sur ce
  banc, gardé car il retire 2–3 Mo de hachage du thread de calcul).
- `range_ps64` : la variante « mmap désactivé » était identique au défaut
  (déjà `False`) et donne 0,263 s contre 0,274 s, soit ~4 % de bruit de mesure.

---

## 7. Ce qui reste / limites

1. **Pas de gain sur le socle 10.1 en l'état** : un pas = un paquet, calcul
   ~97 %. Pour gagner pendant l'apprentissage, il faudrait découper en unités
   plus fines (par exemple un paquet par micro-lot ou par sortie de couche
   indépendante) ; l'accélérateur est prêt pour ce cas (×4–16 sur paquets
   petits/moyens), mais ce découpage n'a pas été fait dans la boucle 10.1 pour
   ne pas toucher à l'architecture ni aux maths.
2. **Prototype vérifié sur 4 pas** (10.1) et jusqu'à 2 000 paquets par essai ;
   pas de run long de plusieurs heures. Reprise testée par panne simulée et
   queue tronquée, pas par coupure de courant réelle.
3. **Windows uniquement mesuré** (`resources_nt` sans `/proc`). Le repli
   psutil existe mais n'a pas été validé sur Linux ici ; `kernels.c` non
   compilé (pas de gcc sur ce PC).
4. **Journal par paquet** : le chemin absolu des parties est stocké par paquet
   (~130–200 o/enregistrement). Passer à un chemin relatif réduirait encore la
   file disque des micro-paquets ; non fait pour garder la reprise simple.
5. **Checkpoint asynchrone** : conserver la version atomique synchrone pour
   le socle 10.1 ; réévaluer l'asynchrone pour des modèles >> 100 Mo ou des
   disques lents.
6. **Bruit de mesure** : PC saturé par le palier 2 et d'autres agents ; temps
   mural très variable, temps CPU quantifié à 15,6 ms. Les conclusions de gain
   fort (×2 à ×16) sont robustes ; les écarts < 5 % ne le sont pas.

---

## 8. Reproduction

Depuis `agents/accelerateur-conception/` :

```bash
python run_tests.py --out mesures/invariance.json
python run_measure_socle.py --reps 3 --out mesures/socle.json
python bench_packets.py --run-all --out mesures/packets.json
python bench_options.py --out mesures/options.json
python profile_packets.py
```

Fichiers livrés : `accel/` (couche complète), `run_tests.py`,
`run_measure_socle.py`, `bench_packets.py`, `bench_options.py`,
`profile_packets.py`, `SPEC.md`, `RAPPORT.md`, `mesures/` (JSON/CSV/ profil).
Aucun poids, corpus brut, `__pycache__` ni binaire compilé n'est versionné.
