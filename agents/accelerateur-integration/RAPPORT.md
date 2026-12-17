# Intégration des accélérateurs bit-exacts — corrections, boucle palier 2, vérifications (17 décembre 2026)

Branche : `freebuff/accelerateur-integration` (worktree dédié, le run long `work10/agents/etape10-palier2/work/run_palier2` n'a été ni touché, ni arrêté, ni modifié ; ses données ont seulement été lues en copie pour les tests).
Machine : Windows, Python 3.12.10, torch 2.15.0+cpu, 1 thread (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), PC partagé. Aucun poids, corpus brut, `__pycache__` ni `.so` n'est versionné.

## 1. Ce qui a été corrigé

### 1.1 Couche conception (`agents/accelerateur-conception/accel/`)

- `journal.py` :
  - détection de corruption au milieu du journal (`JournalStore.corrupted`, `corruption_detail`) : un enregistrement invalide (magic, CRC32, incohérence) suivi d'au moins un enregistrement valide est signalé comme corruption, pas comme simple queue tronquée ;
  - `add_range_row` et `_apply_record` refusent une plage à pas `<= 0` ou un nombre d'unités négatif ;
  - `commit()` efface l'état corrompu une fois le journal tronqué au dernier enregistrement valide puis complété par des enregistrements valides.
- `fast_engine.py` :
  - `_exiger_journal_complet()` appelé par `merge_parts`, `iter_parts` et `ordered_reduce` : lève `RuntimeError` si le journal est corrompu **ou** s'il reste des unités en attente. Une fusion avant reprise complète ne rend donc plus un résultat partiel silencieux ;
  - `enqueue(range)` refuse explicitement `step <= 0` par `ValueError` (plage à pas négatif/nul non gérée).
- `resources_nt.py` : `peak_rss_bytes()` lit `VmHWM` dans `/proc/self/status` hors Windows (`linux_vmhwm_bytes`), au lieu de retomber sur le RSS courant.
- `run_tests.py` : deux tests de non-régression ajoutés (`pas_negatif`, `corruption_journal`), plus un test de relecture du parseur `VmHWM` Linux sur un faux fichier `status`.

### 1.2 Couche exec (`agents/accelerateur-exec/src/accelerateur.py`)

- Repli automatique sur le chemin d'origine dans `delta_forward_accel` : `DeltaLoop` n'est utilisé que pour les formes prouvées bit-exactes, `batch >= 2` et `(heads, d_head) ∈ {(2,24), (4,16), (4,24)}`. Hors de ces formes (batch 1, `(d=16, heads=1)`, etc.) ou si `return_state=True`, la méthode appelle `_ORIG_DELTA_FORWARD`.
- `peak_rss_bytes()` ajouté : `peak_wset` sous Windows, `VmHWM` (`/proc/self/status`) sous Linux, repli RSS courant ; `PicRSS.stop()` prend le maximum avec cette valeur.
- Découverte du dossier `vendor` rendue générique pour la copie utilisée par le palier 2.

### 1.3 Intégration palier 2 (`agents/etape10-palier2/`)

- Copie de `accelerateur.py` dans `palier2/accelerateur.py` (même code que `agents/accelerateur-exec/src/accelerateur.py`).
- `palier2/stages.py` : drapeau opt-in `config["accelerateur"]` (défaut `False`). Dans `run_phase`, s'il est actif : `activer_modele(model)`, `activer_modele(teacher)`, et `FluxLots` remplace `token_batch` avec les mêmes compteurs et graines. Le repli hors formes validées est automatique dans `delta_forward_accel`.
- `palier2/measure.py` : `peak_rss_bytes()` corrigé pour Linux (`VmHWM`), même logique que ci-dessus.
- `run_palier2.py` : option `--accelerateur` (`store_true`, désactivée par défaut), propagée dans `common_cfg_args` et la config des étapes.
- Le run en cours n'utilise pas cette branche et le drapeau est désactivé par défaut : aucun effet sur lui.

## 2. Preuves bit à bit (commandes exécutées)

### 2.1 Conception — tests complets

```bash
cd agents/accelerateur-conception
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  SOCLE_EXEC_ROOT=<accelerateur-verif/agents/etape10-exec> \
  python run_tests.py --out .../mesures/conception_tests_apres.json
```

Résultat : `all_passed=true` en 8,6 s. `synthetic`, `ordered_reduce`, `resume`, `pas_negatif`, `corruption_journal`, `linux_vmhwm`, `socle` (2 pas réels) tous `true`.
- Pas négatif : `ValueError('plage à pas négatif ou nul non supportée: step=-1')`, 0 partie, 0 pending, fichier absent.
- Corruption milieu : corruption détectée, 1 part / 55 pending après réouverture, `merge_parts`, `iter_parts` et `ordered_reduce` refusés (`RuntimeError`), aucun fichier partiel créé, reprise complète → SHA final attendu et pending 0.

### 2.2 Conception — script de vérification indépendant adapté

`agents/accelerateur-verif/scripts/verif_conception.py` a été copié dans `agents/accelerateur-integration/scripts/verif_conception_apres.py` avec un seul changement : l'appel `merge_parts` sur journal corrompu est capturé pour vérifier le refus (l'original laissait l'exception non gérée et s'arrêtait). Exécution :

```bash
ACCEL_CONCEPTION_ROOT=<.../accelerateur-conception> python agents/accelerateur-integration/scripts/verif_conception_apres.py \
  --out agents/accelerateur-integration/mesures/conception_apres.json
```

Résultat : synthétique 8/8 identique, réduction flottante identique, panne/troncature/junk/OOM/fichier vide/garde disque OK, rotation identique (16 fichiers), `range` à pas positif OK. Corruption : `corruption_detectee=true`, `fusion_refusee=true` (`RuntimeError('fusion des parties refusée: journal corrompu (CRC32 invalide à 235), 55 unités en attente')`, `fichier_partiel_absent=true`), `sha_final_apres_reprise_ok=true`. Pas négatif : `accel` refuse (`ValueError`), la référence lève aussi une erreur.

### 2.3 Exec — correctifs DeltaNet et pic RSS

```bash
python agents/accelerateur-integration/scripts/verif_exec_corrections.py \
  --out agents/accelerateur-integration/mesures/exec_corrections.json
```

Résultat : `all_passed=true`.
- DeltaNet isolé (11 formes, dont `b=1`, `(d=16, heads=1)` en b=1/2/3, et b=16/32) : sortie, gradient x, gradients paramètres et `return_state` **tous égaux** ; `max_diff_sortie=0.0` sur les cas testés. Les formes hors whitelist délèguent au chemin d'origine.
- Modèle réel avec poids `base_s0.pt` : logits batch 1, 2 et 8 **bit-identiques** (`max_diff=0.0` pour les trois, y compris batch=1 qui différait de 3,8e-6 avant).
- Pic RSS : parseur `VmHWM` validé sur faux fichier pour `resources_nt` et `palier2.measure` (123456 kB → 126 418 944 o) ; chemin Windows `peak_rss_bytes()` positif (348 471 296 o). **Le chemin Linux réel (`/proc/self/status`) n'a pas été exécuté sur un vrai noyau Linux ici.**

### 2.4 Boucle palier 2 réelle — drapeau activé/désactivé

```bash
python agents/accelerateur-integration/scripts/verif_palier2_flags.py \
  --out agents/accelerateur-integration/mesures/palier2_flags.json
```

Méthode : `palier2.stages.run_phase` du worktree d'intégration, état `socle+r1` chargé depuis la copie de `socle_r1_s0_init/state.pt` (lecture seule à la source), phase `joint`, mêmes graines/lots/lr, 2 pas continus puis reprise 1+1, avec `config["accelerateur"]` à `false` puis `true`.
- Identité 2 pas : `ce`, `kd`, `loss`, `grad_norm` égaux ; hashes modèle, teacher, optimiseur, EMA égaux.
- Reprise 1+1 : loss et hashes modèle/teacher/optimiseur égaux au run continu, pour `ref` **et** `acc`.
- Temps boucle (une mesure séquentielle, ref puis acc, PC partagé) : ref 4 153 ms/pas mural, acc 3 505 ms/pas mural → **×1,185 mural**, ×1,183 CPU. À prendre comme ordre de grandeur (mesure unique, charge variable).

La vérification indépendante d'origine `verif_palier2.py` repasse aussi sur le worktree d'intégration (activation par monkeypatch externe) : identité, reprise 1+1, **×1,210 boucle mural** (×1,203 CPU), 4 141 → 3 421 ms/pas.

### 2.5 Exec — vérification indépendante complète

```bash
ACCEL_EXEC_ROOT=<.../accelerateur-exec> python agents/accelerateur-verif/scripts/verif_exec.py \
  --out agents/accelerateur-integration/mesures/exec_verif_apres.json \
  --steps-identite 20 --abba-blocs 4 --abba-pas 10 --eval-windows 512
```

Résultat (108,1 s) : `lots=true`, `delta_isole=true` (les 7 formes, dont batch=1 et `(3,5,16,1)`, sont maintenant toutes égales), `ctm_isole=true`.
- 20 pas réels : pertes (hex), gnorms, hash snapshots, hash modèle `d766124e…`, optimiseur `52afaee6…`, gradients `4b88b5f2…` tous égaux.
- Variantes `lr=1e-3`, `wd=0`, `lr=1e-2/wd=0` : toutes égales.
- Reprise : checkpoints identiques, 4 sens (réf/acc croisés) tous égaux.
- ABBA 8 blocs ×10 pas : médiane murale ×1,235, total mural ×1,234, médiane CPU ×1,250, total CPU ×1,251 ; RSS processus 0,607 Gio au maximum.
- Éval 512 fenêtres : égale, froid ×1,113 ; `test40`, `test_large`, `test_ext` égaux ; cas limites dernier lot de taille 1 (`val` 33 et phrases 17) égaux.

### 2.6 Évaluation complète 4085 fenêtres

```bash
ACCEL_EXEC_ROOT=<.../accelerateur-exec> python agents/accelerateur-verif/scripts/verif_eval_complet.py \
  --out agents/accelerateur-integration/mesures/eval_complet_apres.json
```

Résultat : 4 085 fenêtres, métriques identiques (`val_loss=3.8244730245527174`, `val_bpc=1.9722341276047364`, mêmes tokens/chars), ref 49,66 s, acc froid 46,51 s (**×1,068**), acc chaud 47,61 s (×1,043). Gain honnête et modeste sur cette machine partagée.

## 3. Chiffres honnêtes et limites

- Gains d'entraînement : ~×1,18–1,21 sur la boucle palier 2 réelle selon la mesure ; ×1,23–1,25 sur le socle 10.1 en ABBA. Les écarts entre mesures viennent de la charge du PC partagé et de l'ordre des essais ; ce ne sont pas des garanties par pas.
- Gains d'évaluation : ×1,11 sur 512 fenêtres, ×1,07 sur la val complète (froid). Le cache ne saute pas les forwards.
- Commande conception : les gains paquets de la branche d'origine ne sont pas remesurés ici ; seuls les tests fonctionnels et la non-régression ont été rejoués.
- Points à ne pas surinterpréter : les temps en millisecondes dépendent de la charge ; l'identité bit à bit, elle, est vérifiée par égalité stricte.

## 4. Ce qui reste

1. **Linux réel** : le pic RSS `VmHWM` est seulement relu/testé sur faux fichier ; pas de vrai noyau Linux ni de backend différent. Idem pour le chemin `peak_rss_bytes` de `palier2.measure`.
2. **CUDA** : aucun test CUDA ; l'ordre de réduction `matmul`/`einsum` peut dépendre du backend. Les formes DeltaNet validées restent une liste blanche à étendre avec des tests avant d'élargir.
3. **Run long palier 2** : non rejoué (le run en cours n'a pas été touché) ; la preuve porte sur 2+1+1 pas et la reprise 1+1, plus 20 pas du socle et les évaluations.
4. **Socle 10.1 / découpage plus fin des unités** : non fait ; un pas reste un paquet monolithique, la couche conception n'a casi rien à gérer (~2,4 %). Découper en unités plus fines (micro-lots ou sorties de couches) reste le préalable à un gain de la couche conception pendant l'apprentissage.
5. **Écart de taille de checkpoint** observé par la vérification (quelques centaines d'octets de métadonnées) non modifié ; le contenu et la reprise sont identiques.
6. **Tests de la vérification** : `verif_conception.py` original s'arrête sur l'appel non protégé à `merge_parts` sur journal corrompu ; la copie adaptée dans `agents/accelerateur-integration/scripts/verif_conception_apres.py` vérifie le refus attendu et passe.

## 5. Reproduction

Depuis `accelerateur-integration/` (worktree de la branche) :

```bash
# tests conception complets (adapter SOCLE_EXEC_ROOT vers un dossier avec base_s0.pt/e10_tok.pt)
cd agents/accelerateur-conception
SOCLE_EXEC_ROOT=... python run_tests.py
# vérif conception adaptée (refus corruption/pas négatif)
cd ../..
ACCEL_CONCEPTION_ROOT=$PWD/agents/accelerateur-conception \
  python agents/accelerateur-integration/scripts/verif_conception_apres.py \
  --out agents/accelerateur-integration/mesures/conception_apres.json
# correctifs exec (DeltaNet + RSS Linux)
python agents/accelerateur-integration/scripts/verif_exec_corrections.py \
  --out agents/accelerateur-integration/mesures/exec_corrections.json
# boucle palier 2 réelle avec le drapeau (2+1+1, reprise 1+1)
python agents/accelerateur-integration/scripts/verif_palier2_flags.py \
  --out agents/accelerateur-integration/mesures/palier2_flags.json
# vérifications indépendantes d'origine
ACCEL_EXEC_ROOT=$PWD/agents/accelerateur-exec \
  python agents/accelerateur-verif/scripts/verif_exec.py --out .../exec_verif_apres.json \
  --steps-identite 20 --abba-blocs 4 --abba-pas 10 --eval-windows 512
PALIER2_DIR=$PWD/agents/etape10-palier2 ACCEL_EXEC_ROOT=$PWD/agents/accelerateur-exec \
  python agents/accelerateur-verif/scripts/verif_palier2.py --out .../palier2_verif_apres.json
ACCEL_EXEC_ROOT=$PWD/agents/accelerateur-exec \
  python agents/accelerateur-verif/scripts/verif_eval_complet.py --out .../eval_complet_apres.json
```
