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
