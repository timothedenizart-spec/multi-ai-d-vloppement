# Moteur de calcul — garde mémoire dynamique (chantier `moteur-ram`)

## 1. Verdict

**Réussi pour les deux moteurs (étapes et paquets) sur cette machine.** La garde
n'est plus figée à 5,80 Go : elle est calculée sur la RAM réelle disponible et
totale, reste bridable par un plan (vers le bas seulement), garde un plafond de
secours dur, et la valeur réellement utilisée est écrite dans les journaux et
les rapports de run.

Ce qui n'a **pas** été fait, dit franchement :

- la suite complète `experiments.py suite` du moteur de paquets n'a pas tourné :
  elle demande `gcc` et `/proc` (Linux). `gcc` est absent de ce PC Windows. Le
  moteur de paquets a été validé par le test unitaire et par deux runs de
  référence avant/après (hash identique) ;
- le PC n'a pas été poussé jusqu'à l'OOM réel du système (cela pourrait figer la
  machine). La marge est prouvée par : montée réelle jusqu'à 7,754 Go sans OOM,
  puis coupure propre de la garde à 8,290 Go avec 18,3 Mo de dépassement
  seulement.

## 2. Mesure réelle de la machine (avant modification)

Source : `mesures/machine_avant.json` et sorties PowerShell du 20/12/2026.

| mesure | valeur |
|---|---:|
| RAM totale (visible OS / psutil) | 17 119 600 640 o = **17,12 Go** (16,7 Go affichés par Windows en GiB) |
| RAM disponible réelle au début | 9 906 561 024 o = **9,91 Go** |
| RAM utilisée | 7 213 039 616 o = 7,21 Go (42,1 %) |
| CPU | 4 cœurs physiques, 8 processeurs logiques |
| Processus Python au départ | run Wikipedia `run_wiki.py --run-id run_20261220_after`, PID 9628, 457–719 Mo RSS |
| Processus Python pendant les essais lourds | aucun autre (le run Wikipedia était terminé, 24/24 questions) |

Vérification du code avant modification :

- `work10/agents/etape10-palier2/palier2/engine.py` : `guard_limit =
  min(plan.get("guard_bytes", GUARD_BYTES), GUARD_BYTES)` → plafonné à 5,80 Go
  même si le plan demandait plus ; le parent tuait à `guard_bytes` (même plafond).
- `etapes/agents/etapes/pulse_essaim/engine.py` : même ligne de plafonnement à
  5,80 Go ; les plans `run_b*.py` et `bricks/b3..b6` écrivaient aussi
  `"guard_bytes": 5_800_000_000` en dur.
- `paquets-calcul/agents/paquets-calcul/engine.py` :
  `DEFAULT_MEASURED_CAP_BYTES = 6_210_000_000`, plafond de travail
  `0,80 × 6,21 = 4,968 Go` figé, alors que la RAM disponible réelle était déjà
  prise en compte par `mem_limit = safety_fraction × mem_available`.
- Le moteur de paquets et `pulse_essaim` lisaient `/proc` uniquement (Linux) ;
  sans changement Windows, ils ne tournaient pas sur ce PC. Un repli `psutil` a
  été ajouté (même comportement sur Linux).

## 3. Ce qui a été changé

### Constantes validées par Timothée le 2026-12-20

Timothée a validé les constantes **telles quelles** : réserve OS **3,0 Go**,
marge sous la RAM disponible **1,5 Go**, plafond de secours **12,0 Go**.

Formule de la garde (identique dans les trois modules) :

```
garde_dynamique = min(RAM_totale - 3,0 Go, RAM_disponible - 1,5 Go, 12,0 Go)
garde_effective = min(garde_dynamique, valeur_plan)   # le plan ne peut que brider
```

### Formule commune (les trois modules)

```
garde_dynamique = min(
    RAM_totale - 3,0 Go,        # réserve OS + autres processus
    RAM_disponible - 1,5 Go,    # marge de sécurité mesurée
    12,0 Go                     # plafond de secours dur
)
garde_effective = min(garde_dynamique, valeur_plan)   # le plan ne peut que brider
plancher = 0,512 Go ; repli si mesure indisponible = 5,80 Go (étapes) / 6,21 Go (paquets)
```

- `pulse_essaim/measure.py` (et `palier2/measure.py`) : `dynamic_guard_bytes()`,
  `resolve_guard_bytes()` avec la base complète (total, disponible, réserves,
  valeur plan, source) ; `GuardThread` sans limite explicite prend la garde
  dynamique.
- Moteur par étapes (`palier2` et `pulse_essaim`) : la garde est résolue au
  début du run, écrite dans `plan.json`, la trace JSONL (`guard_bytes`,
  `guard_dynamic_bytes`, `guard_source`, `guard_system_available_bytes`), le
  `summary.json` (`guard_info`) et `worker.json` (`guard_limit_bytes`). Le plan
  peut toujours brider plus bas. Les valeurs `5_800_000_000` en dur ont été
  retirées de `run_palier2.py`, `run_b*.py` et `bricks/b3..b6`.
- Moteur de paquets (`paquets-calcul`) : `EngineConfig.measured_cap_bytes=None`
  par défaut → `min(total - 3 Go, 12 Go)` = 12,0 Go ici, plafond de travail
  `0,80 × 12 Go = 9,6 Go` (avant : 4,968 Go), et l'admission reste bornée par
  `0,80 × disponible` ≈ 7,8–8,0 Go. La valeur effective, le plafond et la base
  sont ajoutés à `RunResult` (`measured_cap_bytes_effective`,
  `cap_ceiling_bytes`, `mem_total_start`, `mem_available_start`, `guard_basis`)
  et donc au rapport JSON et à `result.config`.
- Compatibilité Windows : `pulse_essaim/measure.py`, `pulse_essaim/engine.py`
  (surveillance sans `os.wait4`/`SIGKILL`), `paquets-calcul/resources.py`.
- **Aucun changement du socle** (BPE 1024, d=48, 12 couches, 605 538 paramètres)
  ni de ses poids. Aucun changement de l'ordre de calcul.

## 4. Chiffres mesurés avant / après

### Garde mémoire prise en compte

| moteur | avant | après (mesuré sur ce PC) |
|---|---:|---:|
| étapes `palier2` (garde) | 5 800 000 000 o = 5,80 Go | 7 850 320 128 o = **7,85 Go** (référence), 8,321 Go (essai à blanc) |
| étapes `pulse_essaim` (garde) | 5 800 000 000 o = 5,80 Go | 8 295 784 704 o = **8,30 Go** (threads 1), 8,290 Go (mesure de marge) |
| paquets (plafond mesuré / travail) | 6,21 Go / 4,968 Go | **12,0 Go / 9,6 Go** ; garde disponible-marge mesurée 7,59–7,86 Go |

La différence entre runs vient de la RAM disponible au moment du calcul
(9,79 à 9,88 Go) : `garde = disponible - 1,5 Go`.

### Marge réelle mesurée (`mesures/marge_garde.json`)

Machine au départ : 17,12 Go totale, 9,79 Go disponible, aucun autre Python actif
(seul le processus de mesure). Garde dynamique calculée : **8,290 Go**.

| essai | résultat mesuré |
|---|---|
| allocation réelle jusqu'à 7,754 Go (garde − 512 Mo) | **succès, 0 OOM**, pic RSS 7,815 Go, 3,05 s |
| montée libre avec la garde dynamique 8,290 Go | **coupée proprement**, code de sortie **42**, pic RSS 8,309 Go, **dépassement 18,3 Mo**, 2,53 s |
| RAM disponible après la coupure | 10,02 Go (processus libéré ; ~1,50 Go restait hors budget pendant l'essai) |
| kill au niveau du moteur par étapes, plan bridé à 1,5 Go | statut **`guard_killed`**, pic enfant 1,508 Go, garde journalisée 1 500 000 000 o, source `plan`, garde dynamique 8,541 Go |

Lecture honnête : la marge de 1,5 Go sous la RAM disponible est 82 fois plus
grande que le dépassement mesuré de la garde (18,3 Mo). La réserve de 3,0 Go sur
la RAM totale n'était pas la borne active ici (la borne disponible l'était) ;
elle borne le cas où la machine serait plus libre. Aucun OOM système n'a été
provoqué.

### Identité au bit près (même calcul, avant/après)

Petite étape déterministe (produit matriciel `float32` + JSON de métriques,
`tools/ref_stage.py`), lancée par le moteur :

| mesure | avant | après |
|---|---|---|
| `palier2` (1 thread) | garde 5,80 Go, sha256 **`2690482e…c854b0`**, somme `-11315.938687067479`, 0,414 s, pic 44,1 Mo | garde 7,85 Go, sha256 **`2690482e…c854b0`**, somme `-11315.938687067479`, 0,498 s, pic 44,2 Mo |
| `pulse_essaim` (1 thread) | (capture avant non faite sur Linux) | garde 8,30 Go, sha256 **`2690482e…c854b0`** identique à `palier2` ; avec plan bridé 4,0 Go : même sha256 et même somme |
| `pulse_essaim` (threads par défaut = 4) | — | sha256 `148b6063…` ; avec plan bridé 4,0 Go : même sha256 `148b6063…` |
| paquets | plafond 6,21 Go, sha256 **`ca2c1252…95041d`**, 14 paquets, 0,709 s, pic 32,0 Mo | plafond 12,0 Go, sha256 **`ca2c1252…95041d`** identique, 14 paquets, 0,722 s, pic 30,5 Mo |

Note : le sha `148b6063…` avec 4 threads diffère de `2690482e…` avec 1 thread à
cause de l'ordre de réduction OpenBLAS, pas de la garde (même threads + garde
différente = même hash). Les gardes comparées ne changent aucun bit.

### Temps et pic RSS

- Référence : 0,414 s avant / 0,498 s après (`palier2`), 0,709 s / 0,722 s
  (paquets) — trop petits pour être comparables, aucun gain revendiqué.
- Essai à blanc existant `run_palier2.py --dry-run` : **réussi**,
  `dry_run_ok: true`, équivalence moteur par étapes / direct `weights_max_abs_diff =
  0.0`, pertes `ce`, `kd`, `aux`, `loss`, `grad_norm` écart 0.0, reprise OK,
  contrôle = PULSE OK, 5/5 câblages OK, 44,54 s, pic 835 Mo, garde journalisée
  **8,321 Go** (`mesures/dry_run_palier2_dynamique.json`). L'ancien rapport
  donnait 148,6 s sur PC partagé : la différence est la charge du PC, pas la
  garde ; aucun gain de vitesse n'est revendiqué.
- Suite paquets complète : non exécutée (`gcc` absent sur ce PC Windows).

### Tests

- Nouveau test `tests/test_dynamic_guard.py` : **19/19 PASS** (formule,
  plancher, plafond de secours, repli, bridage par plan vers le bas, pas de
  dépassement vers le haut, cohérence des trois modules, limite par défaut de
  `GuardThread`, cap dynamique et journalisation du moteur de paquets).
- Test existant `run_palier2.py --dry-run` : **EXIT 0**, tous les contrôles
  vrais (voir ci-dessus). Le fichier suivi `mesures/dry_run.json` de la branche
  `etape10-palier2` a été restauré après l'essai.
- Aucune suite de tests propre n'existe dans `etapes` ou `paquets-calcul`
  (seulement `experiments.py suite`, Linux + gcc).

## 5. Fichiers livrés

```
agents/moteur-ram/
  RAPPORT.md
  code/etape10-palier2/palier2/{measure.py,engine.py}
  code/etape10-palier2/run_palier2.py
  code/etapes/pulse_essaim/{measure.py,engine.py}
  code/etapes/run_b1_bpe.py, run_b1_lm.py, run_b2.py, run_b7.py, run_b8.py
  code/etapes/pulse_essaim/bricks/{b3_selection,b4_keys,b5_network,b6_specialists}.py
  code/paquets-calcul/{resources.py,engine.py,experiments.py}
  tests/test_dynamic_guard.py
  tools/measure_machine.py, measure_guard_margin.py, guard_child.py
  tools/ref_stage.py, _ram_hog_stage.py
  tools/run_ref_palier2.py, run_ref_etapes.py, run_ref_paquets.py
  mesures/machine_avant.json
  mesures/ref_palier2_avant.json, ref_palier2_apres.json
  mesures/ref_paquets_avant.json, ref_paquets_apres.json
  mesures/ref_etapes_apres.json, ref_etapes_t1_apres.json
  mesures/marge_garde.json
  mesures/dry_run_palier2_dynamique.json
```

Les mêmes fichiers ont été appliqués dans les copies réelles du PC :
`work10/agents/etape10-palier2/`, `etapes/agents/etapes/` et
`paquets-calcul/agents/paquets-calcul/` (modifications laissées sur place, sans
commit sur les branches des autres chantiers).

## 6. Validation et vérification au prochain run lourd

1. **Constantes validées** par Timothée le 2026-12-20 : réserve OS 3,0 Go, marge
   sous la RAM disponible 1,5 Go, plafond de secours 12,0 Go (voir §3).
2. **Confirmation sur un vrai run lourd (> 6 Go)** : elle se fera au prochain
   entraînement lourd, la boucle Wikipedia (5 pages × 200 passes) du chat
   « Wikipedia — diagnostic et correction de la couche ». Pas d'OOM provoqué ici.
   Dans le dossier du run, vérifier :
   - `plan.json` : champ `guard_bytes` = valeur retenue pour le run.
   - `summary.json` : `guard_bytes`, `guard_info.effective_bytes`,
     `guard_info.dynamic_bytes`, `guard_info.source` (`dynamic` ou `plan`),
     `guard_info.system_available_bytes`, `guard_info.os_reserve_bytes`,
     `guard_info.safety_margin_bytes`, `guard_info.fallback_ceiling_bytes`.
   - `trace.jsonl`, ligne de l'étape lourde : `guard_bytes`,
     `guard_dynamic_bytes`, `guard_source`, `guard_system_available_bytes`,
     `child_peak_rss`, `killed_by_guard` (doit rester `false`), `status` (`ok`).
   - Attendu : `guard_bytes` > 5,80 Go et proche de
     `min(system_total_bytes - 3,0e9, system_available_bytes - 1,5e9, 12,0e9)`,
     et `child_peak_rss` sous `guard_bytes`.
   - Moteur de paquets : `result.config.measured_cap_bytes`,
     `result.measured_cap_bytes_effective`, `result.cap_ceiling_bytes`,
     `result.mem_available_start`, `result.guard_basis`.
3. **Clé de dépôt** : le push HTTPS via le gestionnaire d'identifiants a
   fonctionné ; `MULTI_DEPLOY_KEY` n'était pas nécessaire ici.

---

## 7. Optimisations bit-exactes du système en deux phases (2026-12-20)

### 7.1 Contraintes respectées

- Règle absolue : aucun compromis sauf la vitesse. Aucun poids, aucune formule,
  aucun optimiseur, aucune perte, aucun ordre de lot, aucun calendrier de taux
  d'apprentissage n'a changé. Seule la façon d'exécuter les mêmes opérations
  change ; tous les leviers sont prouvés identiques au bit près (§7.4).
- Garde mémoire validée non dépassée : les essais tournent à ~470 Mo de RSS,
  très loin de la garde `min(RAM totale − 3,0 Go, RAM libre − 1,5 Go, 12,0 Go)`.
- La tranche 1/5 en cours (PID 12784, `lancer_tranches.py` + `phase1_train.py`,
  lancée à 18h49) n'a **jamais été touchée, arrêtée ni relancée** : aucun test
  lourd n'a été lancé (tous les essais font 2 à 8 pas, soit < 10 s). Elle était
  au pas 2 991/20 000 au moment de ce rapport.
- Rien n'est simulé : modèle réel chargé depuis `ref_v6_s0.pt`, corpus réel
  `work/shards/frwiki_livres_100m`, optimiseurs AdamW réels, vérification aussi
  par reprise sur une copie du checkpoint réel de la tranche en cours.

### 7.2 Mesures avant (état réel)

Protocole de comparaison : même modèle, même corpus, même graine, 1 thread,
lot 8 × 128 (1 024 jetons/pas), 2 pas d'échauffement puis 8 pas chronométrés,
médiane ; machine partagée avec la tranche 1 en cours (1 thread sur 4 cœurs).

| mesure | avant |
|---|---:|
| temps par pas (médiane protocole A/B) | **0,731 s/pas** (0,7333 et 0,7287 sur 2 essais) |
| débit | **1 401 jetons/s** |
| pic RSS du processus de test | **~470 Mo** (471,8 Mo) |
| journal réel tranche 1 (989 premiers pas, ancien code) | médiane 0,7263 s/pas, moyenne 0,7396 s/pas |

Profil mesuré (pas supposé), `tools/profil_etape.py` et `tools/profil_detail.py`,
session à 0,778 s/pas (machine un peu plus chargée) :

| bloc | temps | part |
|---|---:|---:|
| backward total | 477,0 ms | 61,3 % |
| dont backward `l_lm` (tronc + DeltaNet + adaptateur) | 303,3 ms | 39,0 % |
| dont backward `l_jepa` (GRUPredictor) | 193,9 ms | 24,9 % |
| dont backward `l_rec` | 3,8 ms | 0,5 % |
| forward du tronc | 169,5 ms | 21,8 % |
| dont DeltaNet (`memory.delta`) | 41,4 ms | 5,3 % |
| dont adaptateur résiduel (48→4 842→48) | 22,6 ms | 2,9 % |
| dont CTM | 13,4 ms | 1,7 % |
| dont n-grammes, clé, MLP, tête, refine | 18,1 ms | 2,3 % |
| pertes et branche JEPA | 100,9 ms | 13,0 % |
| dont `GRUPredictor` (2 couches GRU, boucle sur ~55 mots) | 66,1 ms | 8,5 % |
| dont `jepa_action`, index de mots, pooling, CE | 34,8 ms | 4,5 % |
| `grad_stats` (stats des gradients pour le journal) | 13,1 ms | 1,7 % |
| `optimizer.step()` (3 AdamW) | 17,1 ms | 2,2 % |
| `clip_grad_norm_` | 3,1 ms | 0,4 % |
| lecture du lot (`ShardedCorpus.batch`, memmap) | 0,6 ms | 0,1 % |

Où part le temps, en clair : le backward (61 %) domine ; les deux plus gros
postes sont la boucle Python du `GRUPredictor` (66 ms en forward + 194 ms en
backward = ~260 ms, soit **1/3 du pas**) et DeltaNet (41 ms forward + une
partie du backward `l_lm`). Le disque n'est pas un facteur limitant : la lecture
du lot coûte 0,6 ms (0,1 %) car les shards sont déjà dans le cache système.

### 7.3 Leviers codés, activables, et gain mesuré de chacun

Fichiers dans `systeme-deux-phases/src/` (copie dans `agents/moteur-ram/code/`) :
`optimisations.py` (orchestrateur, `--optimisations tout|aucune|liste`),
`accelerateur.py`, `gru_fusion.py`, `stats_fusion.py`. `phase1_train.py` accepte
`--optimisations` (défaut **`tout`**) et écrit la liste utilisée dans
`resultat.json` (`"optimisations": [...]`). Le chemin d'origine reste intact :
`--optimisations aucune` le réactive.

| levier | ce qu'il fait | médiane 8 pas | gain vs 0,731 s | vitesse |
|---|---|---:|---:|---:|
| aucun (référence) | chemin d'origine | 0,7310 s | — | ×1,00 |
| `delta-ctm` | DeltaNet exécuté par `DeltaLoop` (boucle sans nœuds autograd Python, backward dédié) + CTM sans copie morte de la synchronisation | 0,6642 s | **−9,1 %** | ×1,10 |
| `gru-fusion` | `GRUPredictor` : un seul nœud autograd pour la boucle complète ; forward et backward reproduisent au bit près `nn.GRU`, `silu`, les linéaires par pas et la projection de sortie | 0,6673 s | **−8,7 %** | ×1,10 |
| `stats` | `grad_stats` sans allocation booléenne ni carré inutile : `count_nonzero` + `sum(g*g)`, mêmes entiers et même float64 | 0,7134 s | **−2,4 %** | ×1,02 |
| `delta-ctm` + `gru-fusion` | les deux gros leviers seuls | 0,5708 s | **−21,9 %** | ×1,28 |
| **`tout` (défaut)** | les trois leviers | **0,5555 s** | **−24,0 %** | **×1,32** |

Note : `delta-ctm` utilise l'accélérateur déjà éprouvé sur `palier2`
(`accelerateur.py` : `DeltaLoop` + `ctm_forward_accel`, prouvé bit-exact sur
`palier2`). Il n'était pas câblé dans `systeme-deux-phases/src` ; je l'y ai
intégré comme levier activable.

### 7.4 Preuve d'identité au bit près (vraie exécution, aucun simulateur)

Tous les essais comparent : SHA256 de l'état complet du modèle (poids + buffers),
SHA256 de l'état des 3 optimiseurs AdamW, SHA256 des pertes (`l_lm`, `l_rec`,
`l_jepa`, `total` au bit près), et pour le banc les `gardiens` (normes et nombres
d'éléments non nuls) au pas près.

1. **Run court, 6 pas** (`bench_base.json` vs `bench_delta_ctm.json`,
   `bench_gru.json`, `bench_tout.json`) :
   - modèle : `5e6a3d956a235ce49fa5bccf0229cd8a1384a8e0c64d0cd2dd8b026e7b9d6e77`
     identique pour référence, `delta-ctm`, `gru-fusion` et `tout` ;
   - optimiseurs : `f00f3fd67718781e1f03caf04c6a33768c9e18569b47c6cecdfc2e81fca56853` identique ;
   - pertes : `b3473422c42dfddde44d16d630efc942bc04f191d731969f14df6429a9e43935` identique ;
   - enregistrements complets (`records`) : égalité exacte, écart 0,0.
2. **Run A/B 8 pas** (`bench_ab_*.json`) : référence et `tout` donnent le même
   modèle `800d44dfaad8daba977e97242c0693328c6d6689f6ed246f1b9d61efc3db60f5`
   et les mêmes pertes `b8ac6b7941aabe52bfc9523d9623488c8aa9b87e50733168bebb94d219de55c0`
   (tous les leviers individuels aussi).
3. **Reprise depuis le checkpoint réel de la tranche en cours**
   (`tools/test_reprise_optim.py`, copie du checkpoint au pas **2 775**, 3 pas
   exécutés avec et sans leviers) : modèle `a1d6459b8c0124c4a93307e13d1fd8c64a61708ff1a5fd8266421abdd0ccfdf9`
   identique, optimiseurs identiques, pertes identiques, code de sortie 0.
4. **Bout en bout `phase1_train.py` réel** (4 pas, corpus frwiki, dossier
   temporaire, `--pas-de-mesure`, `--etape 3`) : défaut `tout` vs
   `--optimisations aucune` → même SHA256 de checkpoint `f9ecaee5c471d7f7…`,
   mêmes `pertes_fin` (`l_lm=4.180879592895508`, `l_rec=2.272706985473633`,
   `l_jepa=0.007026512175798416`, `total=4.408853054046631`), verdict `reussi`
   des deux côtés ; 0,5744 s/pas contre 0,8251 s/pas sur ce mini-essai.
5. **Test automatisé** `tests/test_optimisations_bit_exact.py` : **PASS**
   (modèle, optimiseurs, pertes, records identiques).

### 7.5 Débit après et projection

| mesure | avant | après (`tout`) | écart |
|---|---:|---:|---:|
| temps par pas (médiane 8 pas) | 0,7310 s | **0,5555 s** | **−24,0 %** (×1,32) |
| débit | 1 401 jetons/s | **1 844 jetons/s** | +31,6 % |
| pic RSS | ~470 Mo | ~468 Mo | +0 (même ordre) |

Projection au débit mesuré (hors évaluations, identiques avant/après) :

| horizon | avant | après | temps gagné |
|---|---:|---:|---:|
| tranche de 20 000 pas | 4,06 h | **3,08 h** | **0,98 h (58,7 min)** |
| 97 656 pas (étape 5 complète) | 19,83 h | **15,06 h** | **4,77 h** |

### 7.6 Pistes évaluées et écartées (mesurées)

- **Threads multiples (4 cœurs) : casse l'identité au bit près.** Même essai
  court (2 pas) : 1 thread → modèle `eac6bdfd…`, 2 threads → `3fae50b8…`,
  4 threads → `cd90bac1…` ; optimiseurs et pertes diffèrent aussi. Les kernels
  MKL changent l'ordre des réductions flottantes. 2 threads allaient plus vite
  sur le chemin d'origine (0,613 s contre 0,805 s sur cet essai à 2 pas), mais
  c'est interdit par la règle « même résultat au bit près ». Aucun découpage
  bit-exact n'est possible sans changer les formes de GEMM (donc l'ordre des
  sommes). Conclusion : **1 thread obligatoire**, le CPU n'est pas exploité à
  4 cœurs.
- **Cache RAM des shards / pré-tokenisation : ne rend rien**
  (`mesures/cache_ram.json`). Charger les 100 M jetons + longueurs en RAM prend
  2,953 s et ~588 Mo de RSS en plus (196,9 → 784,6 Mo) ; le lot passe de
  0,373 ms (memmap, déjà en cache OS) à 0,230 ms (RAM), soit **0,142 ms/pas
gagné = 0,03 %** du pas. Sur 20 000 pas : 2,8 s gagnés pour 3 s de chargement et
  600 Mo ; non retenu. Les lots sont identiques au bit près (vérifié sur 3 pas).
- **Fusion d'opérateurs de l'adaptateur résiduel (48→4 842→48)** : mesuré à
  ~116 ms en forward+backward, mais c'est du temps de GEMM MKL pur ; pas de gain
  bit-exact identifié sans changer les opérations.
- **DeltaNet : réutilisation de tampons dans `DeltaLoop`** : testée, identique
  au bit près, mais gain de seulement 4 ms sur 118 ms (~0,7 % du pas) ; non
  retenue pour ne pas complexifier l'accélérateur déjà prouvé.

### 7.7 Fichiers livrés (ajout au chantier `moteur-ram`)

```
agents/moteur-ram/
  RAPPORT.md (cette section)
  code/systeme-deux-phases/src/{optimisations.py,accelerateur.py,gru_fusion.py,
                                stats_fusion.py,phase1_train.py}
  tests/test_optimisations_bit_exact.py
  tools/{profil_etape.py,profil_detail.py,bench_systeme.py,test_reprise_optim.py}
  mesures/
    profil_avant.json, profil_avant_ops.json, profil_detail_avant.json,
    profil_apres.json, profil_apres_ops.json,
    bench_base.json, bench_delta_ctm.json, bench_gru.json, bench_tout.json,
    bench_lever_delta-ctm.json, bench_lever_gru-fusion.json,
    bench_lever_stats.json, bench_lever_delta-ctm_gru-fusion.json,
    bench_ab_base_*.json, bench_ab_tout_*.json,
    bench_t1_2steps.json, bench_t2.json, bench_t4.json,
    reprise_optim.json, cache_ram.json
```

Les mêmes fichiers sont appliqués dans la copie réelle
`systeme-deux-phases/agents/systeme-deux-phases/src/` (modification laissée
sur place, sans commit sur la branche `freebuff/systeme-deux-phases`).

### 7.8 Ce qui reste à valider / à faire quand la machine sera libre

1. **La tranche 1 en cours garde l'ancien code** (0,73–0,83 s/pas) : elle était
   déjà chargée en mémoire, elle n'est pas touchée. La **tranche 2** lancée
   automatiquement par `lancer_tranches.py` au pas 20 000 appellera le nouveau
   `phase1_train.py` avec le défaut `--optimisations tout` et bénéficiera donc
   du gain sans changement de commande. À vérifier dans
   `work/phase1_100m/resultat_40000.json` : champ `"optimisations":
   ["delta-ctm", "gru-fusion", "stats"]`, `secondes_par_pas_moyenne` attendu
   ~0,55–0,58 s (contre 0,73–0,74 s sur la tranche 1), et
   `checkpoint_sha256` cohérent avec la reprise.
2. **Confirmer le gain sur une tranche complète** (20 000 pas) quand la machine
   sera libre : la projection 3,08 h contre 4,06 h doit être vérifiée en réel
   (les évaluations et checkpoints s'ajoutent aux deux côtés).
3. **Décider du défaut** : `--optimisations tout` est activé par défaut dans
   `phase1_train.py` pour que les tranches suivantes en profitent ; `aucune`
   restaure le chemin d'origine bit pour bit.
4. **Parallélisme 4 cœurs** : non utilisé car il casse l'identité au bit près
   (mesuré). Si Timothée accepte un jour un autre mode (non bit-exact), il
   faudra une décision explicite ; en l'état la règle interdit cette piste.
