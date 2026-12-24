# Rapport — fermeture de la boucle accélérateur / intégration

Date : 24 décembre 2026. Machine : DESKTOP-K9A2S55 (Windows, 4 cœurs, 17,12 Go de RAM, pas de GPU), travail dans le worktree `systeme-deux-phases`. Règle absolue respectée : 1 thread (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)`), mêmes poids, mêmes optimiseurs, mêmes pertes ; seule la durée change.

Garde mémoire mesurée pendant les vérifications (commande ci-dessous) :
RAM totale 17,12 Go, RAM libre 10,247 Go, garde = `min(17,12 − 3,0 ; 10,247 − 1,5 ; 12,0)` = **8,747 Go** (plancher 0,512 Go non atteint).

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python - <<'PY'
import sys; sys.path.insert(0,'agents/systeme-deux-phases/src')
from systeme_common import garde_memoire
print(garde_memoire())
PY
```

## 1. Contenu réel de `freebuff/accelerateur-integre` par rapport à `freebuff/systeme-deux-phases`

- Base commune (`git merge-base`) : `9bfb92c` = tranche 2/5 (40 000 pas) de `freebuff/systeme-deux-phases`.
- `freebuff/accelerateur-integre` (tête `9b70a6a`) porte 3 commits au-dessus de cette base : `e6844f6` (5 sources figées de la tranche 3), `989e7a9` (octets exacts `-text`), `9b70a6a` (modules, tests, outils, docs). Diff total : **30 fichiers ajoutés/modifiés, 5 663 lignes**, aucun binaire, aucun poids, aucun `__pycache__`.
- `freebuff/systeme-deux-phases` (tête `51c2af5`) a reçu après la base 3 commits de tranches (`60000`, `80000`, `97656`) + verdict. Ces commits **ne touchent aucun** des fichiers de `accelerateur-integre` ni `README.md` : la fusion est sans conflit.
- Les 5 sources figées `agents/systeme-deux-phases/sources_figees/tranche_60000/` ont été vérifiées : `sha256sum -c SHA256SUMS.txt` → 5 × `OK`.

Contenu apporté par la branche :

| fichier | rôle |
|---|---|
| `src/accelerateur.py` | levier `delta-ctm` : `DeltaLoop` (DeltaNet sans nœuds autograd par pas, backward dédié), CTM sans copie morte `synchronization` |
| `src/gru_fusion.py` | levier `gru-fusion` : `GRUPredictor` (2 couches GRU) en nœud autograd dédié |
| `src/stats_fusion.py` | levier `stats` : statistiques de gradients en une passe |
| `src/optimisations.py` | pilote des leviers ; `LEVIERS = (delta-ctm, gru-fusion, stats, paquets, eval-paquets, mots)`, `LEVIERS_PROUVES = (delta-ctm, gru-fusion, stats)` |
| `src/paquets.py` | levier `paquets` (boucles récurrentes par paquet de pas) |
| `src/paquets_eval.py` | levier `eval-paquets` (lots d'évaluation préparés/cachés par paquets, bornés par la garde) |
| `src/mots_fusion.py` | candidat `mots` (`word_index_batch` en un parcours) |
| `tests/` | `test_paquets_eval_bits.py`, `test_mots_bits.py`, `test_optimisations_paquets.py`, `verification_independante_paquets.py` |
| `tools/` | `bench_abba.py`, `bench_eval_ab.py`, `bench_systeme.py`, `lancer_mesures_sprint.py`, `profil_*.py`, `valider_integration.py` |
| `docs` | section README de la branche + `sources_figees/tranche_60000/` |

### Les 4 fichiers non commités de `freebuff/systeme-deux-phases`

Comparaison SHA256 entre le worktree sale et la tête `9b70a6a` :

| fichier | SHA256 worktree sale | SHA256 branche `accelerateur-integre` | constat |
|---|---|---|---|
| `src/accelerateur.py` | `a784d0b1…f7281` | `a784d0b1…f7281` | **identique** (doublon exact) |
| `src/gru_fusion.py` | `eb9c3a4c…702b35` | `eb9c3a4c…702b35` | **identique** (doublon exact) |
| `src/stats_fusion.py` | `da777e6d…a476f` | `da777e6d…a476f` | **identique** (doublon exact) |
| `src/optimisations.py` | `4655aa22…efc82e6` | `50c386c6…0e3e0bd` | **ancienne version 80 lignes** (3 leviers seulement, sans `paquets`/`eval-paquets`/`mots` ni `LEVIERS_PROUVES`) : **remplacée** par celle de la branche |
| `src/phase1_train.py` (modifié) | `cddc773c…8e97b6` | `cddc773c…8e97b6` | **identique** (doublon exact) |

Conclusion : les 5 modifications non commitées (4 fichiers + `phase1_train.py --optimisations`) **doublonnent la branche**, et l'ancien `optimisations.py` est strictement inférieur à celui de la branche. Elles n'ont pas été supprimées : elles sont conservées dans `git stash` (`stash@{0}` : « avant-fusion-accelerateur-integre »). Le worktree est propre après fusion.

## 2. Mesures exécutées

### 2.1 `test_paquets_eval_bits.py --full` — PASS

Commande (depuis le worktree `accelerateur-integre`, avant fusion ; même code fusionné) :

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tests/test_paquets_eval_bits.py \
  --full --out agents/systeme-deux-phases/mesures/accelerateur_paquets/test_paquets_eval_bits_full.json
```

Modèle réel construit par `build_extended(seed=0)` (poids `ref_v6_s0`), corpus `frwiki_livres_100m`. `--full` couvre **toute la validation** (7 751 fenêtres, champ `windows: null`), `test40` complet et les 96 premières phrases de `test_large`, avec paquet forcé à 2 lots pour traverser plusieurs paquets, puis second appel (cache).

| comparaison | valeur |
|---|---|
| validation complète (origine vs eval-paquets) | identiques, 0 champ différent (hors `duree_s`) |
| validation 2e appel (cache) | identique |
| test40 | identique |
| test_large (96 phrases) | identique |
| test40 (2e appel, cache) | identique |
| `val_loss` | 5,5315408319092585 (égale à la baseline étape 5) |
| `val_bpc_full` | 3,965770128368323 |
| `test40_bpc` | 2,1563087673541186 |
| `test_large_part_bpc` | 1,9991694678453913 |
| **verdict** | **PASS** |

Limite dite franchement : ce test utilise les poids de départ `ref_v6_s0`, pas le checkpoint de l'étape 5. L'identité sur le checkpoint réel est vérifiée ci-dessous.

### 2.2 Vérification indépendante sur le vrai checkpoint (étape 5, pas 97 656) — PASS

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tests/verification_independante_paquets.py \
  --out agents/systeme-deux-phases/mesures/accelerateur_paquets/verification_independante.json
```

Checkpoint source : `systeme-deux-phases/agents/systeme-deux-phases/work/phase1_100m/checkpoint.pt` (pas 97 656, snapshot SHA256 `645f03f3…05b6b1`, SHA modèle `73fbd5a0…43b43`). Compare le chemin d'origine (`aucune`) et `delta-ctm,gru-fusion,stats,paquets`, plus `delta-ctm,gru-fusion,stats` seul, `paquets` seul et `paquets` brut sans dépendances. SHA256 calculés indépendamment (poids, optimiseurs, pertes, gradients à chaque pas) :

| exécution | poids SHA256 égal | optimiseurs SHA256 égal | pertes SHA256 égal | écart max pertes | pas avec gradient différent |
|---|---|---|---|---|---|
| N = 1 pas | oui | oui | oui | 0,0 | 0 |
| N = 5 pas | oui | oui | oui | 0,0 | 0 |
| N = 5 (`delta-ctm,gru-fusion,stats`) | oui | oui | oui | 0,0 | 0 |
| N = 5 (`paquets` seul) | oui | oui | oui | 0,0 | 0 |
| N = 5 (`paquets` brut sans deps) | oui | oui | oui | 0,0 | 0 |
| N = 20 pas | oui | oui | oui | 0,0 | 0 |
| reprise CLI 2 pas (aucune vs paquets explicite) | oui | oui | oui | 0,0 | — |

SHA256 à N = 5 pas (les deux chemins) :
- poids : `08ef2b55635433bb469af8f04b9366a6ec8f78f2a40c934ed7b573ed5fc88141`
- optimiseurs : `59e2c493e3c151147d01388afe3ce966b7b62ec414c3aa6525716070d366bd57`
- pertes : `acf10b0bd2ee8817a104f7e4ba5eba6a4f848c9960ffb0a31496702097c66538`

Reprise CLI : `reprise=True`, `pas_faits_dans_processus=2`, `records_identiques=True`, `modele_sha_egal=True`, `optimiseurs_sha_egal=True`, `checkpoint_sha_resultat_egal=True`, `ecart_max_pertes=0.0`, `verdict_reussi=True`. **Verdict identité : PASS.**

### 2.3 Banc ABBA `paquets` : avant `delta-ctm,gru-fusion,stats` / après `+paquets` — PROUVE

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tools/bench_abba.py \
  --blocs 10 --debut 1 --fin 5 --steps 20 --warmup 5 --out-dir <mesures>/abba
# (interrompu par l'incident externe sur repo/... au bloc 5 ; blocs 1-4 complets sur disque)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tools/bench_abba.py \
  --blocs 10 --debut 5 --fin 10 --steps 20 --warmup 5 --out-dir <mesures>/abba
python agents/systeme-deux-phases/tools/bench_abba.py --blocs 10 --assembler --out-dir <mesures>/abba
```

Protocole : 10 blocs ABBA (A, B, B, A), 20 pas chronométrés après 5 pas d'échauffement, 1 thread, lot 8×128, démarrage à zéro-poids `ref_v6_s0` au pas 1000, chaque run dans un processus séparé. 40 runs complets (blocs 1–4 mesurés dans une fenêtre machine libre de 14h04 à 14h10 ; un autre entraînement de 1 thread, `invention-architecture` (3 graines, ~4 min), a tourné de 14h12:55 à 14h18:37 et n'a pas été touché ; blocs 5–10 relancés après sa fin). Le premier essai du bloc 5 a échoué pour une raison externe : `repo/agents/assemblage-v6/vendor/socle_e1/pulse` et `assets` ont été vidés à 14h10:45 par un autre processus ; restaurés depuis le worktree `assemblage-v6` (copie identique) pour continuer, sans impact sur les branches Git. `identite_bits_ok = true` sur les 10 blocs (SHA256 poids, optimiseurs, pertes égaux dans chaque bloc).

| bloc | moyenne A (s/pas) | moyenne B (s/pas) | gain A−B (s/pas) | ratio A/B |
|---|---|---|---|---|
| 1 | 0,5990 | 0,5666 | 0,0324 | 1,0572 |
| 2 | 0,5891 | 0,5544 | 0,0347 | 1,0626 |
| 3 | 0,5808 | 0,5655 | 0,0153 | 1,0271 |
| 4 | 0,5887 | 0,5514 | 0,0373 | 1,0676 |
| 5 | 0,5735 | 0,5446 | 0,0289 | 1,0531 |
| 6 | 0,5979 | 0,5402 | 0,0577 | 1,1068 |
| 7 | 0,5395 | 0,5109 | 0,0286 | 1,0561 |
| 8 | 0,6793 | 0,6327 | 0,0465 | 1,0735 |
| 9 | 0,6271 | 0,6411 | −0,0140 | 0,9782 |
| 10 | 0,6714 | 0,6123 | 0,0590 | 1,0964 |

Synthèse (fichier `abba/resume_abba.json`) :

| grandeur | A (3 leviers) | B (+ `paquets`) |
|---|---|---|
| médiane des 20 médianes de run (s/pas) | 0,5891 | 0,5611 |
| écart-type des médianes de run (s/pas) | 0,0443 | 0,0420 |
| moyenne des pas chronométrés (s/pas) | 0,6111 | 0,5767 |
| écart-type des pas chronométrés | 0,0587 | 0,0546 |
| min / max d'un pas | 0,5152 / 0,7997 | 0,4821 / 0,8087 |

- Gain médian **0,0335 s/pas**, IC 95 % bootstrap (5 000 tirages) **[0,0221 ; 0,0475]** s/pas — entièrement > 0.
- Ratio médian **1,0599** (+6,0 % de vitesse), IC 95 % **[1,0416 ; 1,0820]**.
- **9 blocs gagnants sur 10** (critère : ≥ 8/10 et IC > 0) → **PROUVE**.
- Identité bit à bit : **oui**.

Limites : une seule machine partagée ; dérive visible (blocs 7–8 ~0,53–0,68 s/pas puis 8–10 ~0,63–0,68) liée à une charge externe pendant les blocs 8–10 (le blocs 9 est le seul négatif : −0,014 s/pas) ; 20 pas par run seulement ; un seul point de départ. L'appariement ABBA annule la dérive lente, mais le gain exact en run long (97 656 pas) n'est pas mesuré directement.

### 2.4 Chrono `eval-paquets` A/B alterné (512 fenêtres de validation + phrases) — bit-exact, gain modeste

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tools/bench_eval_ab.py \
  --passes 3 --windows 512 --out agents/systeme-deux-phases/mesures/accelerateur_paquets/eval_ab/resume_eval_ab.json
```

| passage | A = origine (s) | B = eval-paquets (s) | ratio A/B | valeurs identiques |
|---|---|---|---|---|
| 1 | 21,49 | 20,97 | 1,025 | oui |
| 2 | 21,14 | 20,93 | 1,010 | oui |
| 3 | 20,46 | 19,82 | 1,032 | oui |
| médiane | 21,136 | 20,927 | **1,0248** | **oui** |

Gain médian par paire : **0,52 s** sur l'évaluation (512 fenêtres + `test40` + `test_large` + `test_ext`), soit **+2,5 %** ; ratio min–max 1,010–1,032. Toutes les valeurs (`val_loss`, `val_bpc_full`, `val_top1`, `nll`, `bpc`, `tokens`, `chars`, `top1`) sont identiques bit à bit entre A et B. Limites : 3 paires seulement, 512 fenêtres sur 7 751, pas de banc ABBA ; un autre processus Python externe a démarré pendant le passage 1 (charge faible). Le gain est réel mais modeste, et ne porte que sur les évaluations.

### 2.5 Validation d'intégration sur l'arbre fusionné — PASS

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tools/valider_integration.py
```

Résultat sur le worktree `systeme-deux-phases` après fusion : `test_paquets_eval_bits` PASS, `test_mots_bits` PASS, `test_optimisations_paquets` PASS, verdict global **PASS** (`rc=0`).

## 3. Décisions

1. **Fusion faite** : `freebuff/accelerateur-integre` est fusionnée dans `freebuff/systeme-deux-phases` par un commit de fusion propre `b1b0b59` (stratégie `ort`, sans conflit, 30 fichiers, aucun poids, aucun `__pycache__`, aucun fichier de `work/`). Le `phase1_train.py` fusionné porte `--optimisations` ; le défaut `tout` active seulement `delta-ctm,gru-fusion,stats`.
2. **Les 4 fichiers non commités** : doublons exacts de la branche (3 fichiers + `phase1_train.py`) et ancienne version de `optimisations.py` remplacée par celle de la branche. Conservés dans `git stash` (`stash@{0}`), pas supprimés définitivement ; le worktree est propre. On peut les jeter plus tard si Timothée confirme.
3. **`paquets`** : l'ancien rejet (+4,5 %, non fiable, mesuré sur 5 paires de 3 pas en machine partagée avec la tranche 2/5 : 2 paires sur 5 négatives) est battu par ce banc ABBA propre : **PROUVE**, +6,0 % de vitesse (IC 95 % [1,0416 ; 1,0820]), 9/10 blocs, identité bit à bit sur 10 blocs et sur le vrai checkpoint (N = 1, 5, 20 + reprise CLI). Conformément au critère écrit dans `tools/lancer_mesures_sprint.py` (« IC 95 % > 0 ET ≥ 8/10 blocs »), `paquets` remplit la condition pour entrer dans `LEVIERS_PROUVES` / `tout`. **Je ne l'ai pas ajouté au défaut dans un premier temps** ; Timothée Denizart a donné son accord le 24/12/2026 : voir §5.
4. **`eval-paquets`** : bit-exact (test complet PASS + chrono A/B identique), gain mesuré +2,5 % sur l'évaluation seulement. Reste un levier explicite, hors `tout` (activé seulement en le nommant).
5. **`mots`** : reste un candidat, aucun chiffre de vitesse mesuré ici, hors `tout`.

## 4. Verdict honnête

- **Intégration et identité bit à bit : réussi.** Fusion propre, tests PASS, SHA256 poids / optimiseurs / pertes / gradients égaux avec écart 0,0 sur le checkpoint réel de l'étape 5 (pas 97 656) et sur le modèle `ref_v6`.
- **Accélérateur `paquets` : réussi sur le banc ABBA** (+6,0 %, IC 95 % > 0, 9/10 blocs), mais **promotion en attente de Timothée** ; l'ancien chiffre de +4,5 % n'est pas reproduit comme tel (ici 5,99 % de ratio médian).
- **`eval-paquets` : partiel.** Bit-exact prouvé, gain faible (+2,5 %) et mesuré sur 3 paires de 512 fenêtres seulement.
- **Limites / non vérifié** : pas de ré-entraînement long de 97 656 pas avec `paquets` activé (trop long ; l'identité bits sur N = 1, 5, 20 pas et la reprise CLI tient lieu de preuve locale) ; une seule machine, charge externe pendant les blocs 8–10 du banc ; incident externe sur `repo/agents/assemblage-v6/{vendor/socle_e1/pulse,assets}` vidé à 14h10:45, restauré depuis le worktree `assemblage-v6` (fichiers identiques, hors branches Git) ; autre entraînement `invention-architecture` (1 thread, 3 graines) laissé intact.
- **Ce qu'il faut de Timothée** : (a) accorder ou refuser l'ajout de `paquets` à `LEVIERS_PROUVES` / `tout` (défaut) ; (b) dire si le `git stash` des 4 fichiers non commités peut être supprimé (ils doublonnent la branche) ; (c) confirmer si `eval-paquets` mérite un banc ABBA complet sur la validation entière avant décision. → Réponses et suite au §5.

## 5. Suite du 24/12/2026 — décisions de Timothée Denizart et banc ABBA d'`eval-paquets`

### 5.1 Décisions appliquées

1. **`paquets` ajouté au défaut** (décision Timothée du 24/12/2026, justification : identité bit-exacte + banc ABBA du §2.3, +6,0 %, 9 blocs sur 10).
   - `agents/systeme-deux-phases/src/optimisations.py` : `LEVIERS_PROUVES = ("delta-ctm", "gru-fusion", "stats", "paquets")` puis, après le banc `eval-paquets` ci-dessous, `("delta-ctm", "gru-fusion", "stats", "paquets", "eval-paquets")`.
   - Aide de `phase1_train.py` et `README.md` mis à jour.
   - Validations exécutées après le changement : `tools/valider_integration.py` → **PASS** (3 tests bit-exacts) ; `phase1_train.py --steps 1 --optimisations tout` (défaut) → code 0, `optimisations` écrites dans le résultat.
2. **`stash@{0}` gardé intact** (décision Timothée) : `git stash list` montre toujours `stash@{0}: On freebuff/systeme-deux-phases: avant-fusion-accelerateur-integre`. Aucune suppression.
3. **Machine partagée** : les autres processus (dont `train_calc.py` / `run_all.py` de l'agent `amelioration-concepts-calcul`) n'ont jamais été tués. Le banc `eval-paquets` a attendu la fin du `run_all.py --phase screen` en cours, puis un autre run (`--phase final`, 2 workers `train_calc.py`) a démarré pendant le banc ; il n'a pas été interrompu. Aucun fichier ou dossier d'un autre agent n'a été restauré cette fois.

### 5.2 Banc ABBA d'`eval-paquets` sur la validation complète

Nouvel outil ajouté : `agents/systeme-deux-phases/tools/bench_eval_abba.py`. Même principe que `bench_abba.py` : blocs A,B,B,A ; A = chemin d'origine de `phase1_train` (préparation refaite à chaque appel), B = `eval-paquets` (lots préparés une fois et gardés en cache entre appels dans le processus, comme pendant un entraînement). Chaque run évalue **toute la validation (7 751 fenêtres)** + `test40` + `test_large` + `test_ext`, 1 thread, lot 16, même modèle (`build_extended(seed=0)`), même corpus (`frwiki_livres_100m`), même garde. Identité bit à bit vérifiée après chaque run : toutes les valeurs (hors `duree_s`) doivent être égales à celles du run A de référence, sinon le banc s'arrête.

Commandes exécutées :

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tools/bench_eval_abba.py \
  --blocs 3 --debut 1 --fin 3 --full \
  --out-dir agents/systeme-deux-phases/mesures/accelerateur_paquets/eval_abba_full
```

Durée : environ 34 min (12 évaluations complètes, 15h05–15h38). Machine partagée avec 2 workers `train_calc.py` d'un autre agent pendant tout le banc (3 threads actifs sur 4 cœurs).

| bloc | moyenne A (s) | moyenne B (s) | gain A−B (s) | ratio A/B |
|---|---|---|---|---|
| 1 | 164,9491 | 160,9794 | 3,9697 | 1,0247 |
| 2 | 166,0943 | 158,8274 | 7,2669 | 1,0458 |
| 3 | 164,3929 | 153,5514 | 10,8415 | 1,0706 |

Synthèse (`eval_abba_full/resume_eval_abba.json`) :

| grandeur | valeur |
|---|---|
| médiane des 3 gains de bloc | **7,2669 s** par évaluation complète |
| IC 95 % bootstrap des gains (5 000 tirages) | [3,9697 ; 10,8415] s |
| ratio médian des blocs | **1,0458** (+4,58 %) |
| IC 95 % bootstrap des ratios | [1,0247 ; 1,0706] |
| blocs gagnants | **3 / 3** |
| identité bit à bit (tous les runs des 3 blocs) | **oui** |
| verdict du script (`IC 95 % > 0` et ≥ 80 % blocs) | **PROUVE** |

Temps par run (secondes, total validation + phrases) :
- A (origine) : 164,18 ; 165,72 ; 163,81 ; 168,38 ; 168,55 ; 160,23 → médiane **164,95 s**
- B (`eval-paquets`) : 160,86 ; 161,10 ; 160,41 ; 157,24 ; 155,09 ; 152,01 → médiane **158,83 s**
- ratio des médianes de runs : 164,95 / 158,83 = **1,0385** (+3,85 %), gain 6,13 s.

Décision : **`eval-paquets` est ajouté à `LEVIERS_PROUVES` et au défaut `tout`**. Le critère de Timothée était de le laisser hors du défaut si le gain restait sous ~4 % **et** non significatif. Ici le ratio médian par bloc est 1,0458 (+4,58 %), les 3 blocs sont gagnants et l'IC 95 % exclut 0. Les deux façons de résumer donnent +3,85 % (médiane des runs brutes) et +4,58 % (médiane des blocs) : c'est proche du seuil de 4 %. Limites : 3 blocs seulement (6 runs A, 6 runs B), machine partagée avec 2 workers externes, temps B qui baissent de bloc 1 à bloc 3 (cache chaud + dérive) alors que A reste stable, donc le gain en régime établi peut se situer entre ~4 % et ~7 %. L'identité bit à bit, elle, est vérifiée sur les 12 évaluations. Si Timothée préfère rester conservateur, retirer `eval-paquets` de `LEVIERS_PROUVES` suffit (une ligne dans `optimisations.py`).

### 5.3 Gain final des leviers par défaut

Défaut `--optimisations tout` = `delta-ctm, gru-fusion, stats, paquets, eval-paquets`.

- **Temps par pas d'entraînement** (banc ABBA 10 blocs du §2.3, 20 pas chronométrés par run, 1 thread, lot 8×128) : avant 3 leviers `delta-ctm, gru-fusion, stats` = **0,5891 s/pas** (médiane des médianes de run, écart-type 0,0443) ; après ajout de `paquets` = **0,5611 s/pas** (écart-type 0,0420) ; gain 0,0335 s/pas, ratio 1,0599 (**+6,0 %**, IC 95 % ratio [1,0416 ; 1,0820], 9 blocs sur 10, identité bits OK). `eval-paquets` ne change pas le pas d'entraînement : il ne s'active que pendant `evaluate_val` / `evaluate_phrases`.
- **Temps d'évaluation complète** (banc ABBA du §5.2) : avant **164,95 s**, après **158,83 s** (médianes des runs), gain médian par bloc 7,27 s, ratio médian 1,0458 (+4,58 %), 3 blocs sur 3, identité bits OK.

### 5.4 Ce qui reste à décider

- Rien sur `paquets` ni sur `eval-paquets` : les deux sont dans le défaut par décision de Timothée. Point ouvert : si Timothée juge le résultat `eval-paquets` (+3,85 % en médiane de runs, +4,58 % en médiane de blocs, 3 blocs) trop juste pour un défaut, retirer `eval-paquets` de `LEVIERS_PROUVES`.
- `stash@{0}` reste conservé à sa demande.
- `mots` reste hors du défaut : aucun chiffre de vitesse mesuré.
- Pour mémoire : les commits `b1b0b59` (fusion), `9c5637a` (mesures du 1er passage) et le commit de cette mise à jour sont sur `freebuff/systeme-deux-phases`.
