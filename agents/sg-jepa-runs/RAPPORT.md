# SG-JEPA runs — 9 runs appariés, évaluations, agrégation et verdict

Branche : `freebuff/sg-jepa-runs` — dossier `agents/sg-jepa-runs/` (worktree créé depuis
`freebuff/sg-jepa-exec`, commit de base `38eea2c`). Aucun poids (`*.pt`), corpus brut ni
`__pycache__` dans le commit (voir `.gitignore`). Le run palier 2 n'a pas été touché.

## 0. État après la coupure (17/12 22:14 → 18/12 17:19)

Au retour du PC (18/12 17:20), les **9 runs et les 9 évaluations étaient déjà écrits**
(horodatages 17/12 22:21 → 22:59) avant la mise en veille. Vérification faite :

- les 18 JSON `mesures/runs/{arm}_s{s}.json` et `eval_{arm}_s{s}.json` se relisent sans
  erreur et contiennent les champs attendus (`total_seconds`, `bpc`, `logical`) ;
- chaque JSON d'entraînement contient les phases complètes : `joint` 600 pas
  (`start_batch` 3600, lots 3601..4200) et `frozen` 800 pas (`start_batch` 2800, lots
  2801..3600 ; absent pour `ctrl`, bras sans couche) ;
- les 9 checkpoints `work/checkpoints/{arm}_s{s}.pt` existent et ont été relus par
  `eval_sgjepa.py` pour produire les 9 évaluations.

**Aucun run n'était incomplet ou corrompu ; aucune reprise sur checkpoint n'a été
nécessaire, rien n'a été relancé.** L'orchestrateur `src/run_runs.py` (reprise sur
checkpoint, skip si JSON valide) était prévu pour cela mais n'a pas été réutilisé après
la coupure.

Palier 2 : au retour, **aucun processus Python ne tournait** et je n'ai trouvé aucun
fichier palier 2 modifié après le 17/12 22:00 (dossiers `work10/agents/etape10-palier2`
et `accelerateur-integration/agents/etape10-palier2` absents ou vides). Je ne l'ai ni
relancé ni inspecté davantage ; son état réel n'est **pas confirmé** — à vérifier de votre
côté.

## 1. Protocole exécuté

- 3 bras × 3 graines (0, 1, 2), 2 workers max, 1 thread par worker, garde 5,80 Gio,
  accélérateur bit-exact (`--accel`, vérifié sur 10 pas dans `bench_50pas` avant usage).
- `ctrl` : socle seul, **600 pas conjoints seulement** (pas de phase gelée : il n'y a pas
  de couche), comme le témoin v7 / PLAN §5.1.
- `d_mlp384` : MLP de tête v7 (642 978 p), 600 pas conjoints puis 800 pas socle gelé.
- `sgjepa_gru` : couche SG-JEPA GRU (1 140 258 p), 600 pas conjoints puis 800 pas gelés.
- lr socle 1,5e-3 / lr couche 3e-3, AdamW wd 0,01, clip 1,0.
- Évaluation de chaque checkpoint : bpc `val_full` / `val_sub256` et bancs propres
  large (116 phrases, 4 207 jetons, sha `db247058…`) et externe (232 phrases,
  10 818 jetons, sha `c56cb312…`), même protocole que v7 ; logique des mots sur
  `assets/banc_logique_mots.csv` (sha `61e0f5e7…`, `banc_sha_ok: true` dans les 9 JSON).

### Commandes exactes

Entraînement (une par bras × graine, via `python src/run_runs.py --max-workers 2 --phase all`) :

```
python -u src/train_sgjepa.py --arm <arm> --seed <s> --joint-steps 600 --frozen-steps 800 \
  --threads 1 --ckpt-every 50 --log-every 50 \
  --ckpt work/checkpoints/<arm>_s<s>.pt --log work/logs/<arm>_s<s>.jsonl \
  --out mesures/runs/<arm>_s<s>.json --accel
```

Évaluation :

```
python -u src/eval_sgjepa.py --variant <arm> --seed <s> \
  --checkpoint work/checkpoints/<arm>_s<s>.pt --threads 1 \
  --out mesures/runs/eval_<arm>_s<s>.json
```

Agrégation (produit `mesures/resume_sgjepa.json` et `mesures/resultats.md`) :

```
python src/aggregate_sgjepa.py
```

## 2. Coût réel mesuré (`mesures/runs/<arm>_s<s>.json`)

| bras | params | temps total (s) s0 / s1 / s2 | pic RSS (GiB) |
|---|---:|---|---:|
| ctrl | 605 538 | 211,9 / 197,3 / 196,8 | 0,494 |
| d_mlp384 | 642 978 | 414,6 / 377,8 / 364,6 | 0,515–0,516 |
| sgjepa_gru | 1 140 258 | 1 020,1 / 1 004,1 / 960,2 | 0,573–0,575 |

Pic RSS maximal observé : **0,575 GiB**, très en dessous de la garde 5,80 Gio.
Portes après entraînement (48 paramètres) : `d_mlp384` `mlp_gate_norm` 0,97 / 1,01 / 1,04 ;
`sgjepa_gru` `gate_norm` 2,03 / 2,12 / 1,99 (non effondrées à zéro).

## 3. Résultats bpc (moyenne ± écart-type ddof=0, n=3)

| bras | bpc large | bpc externe | val_bpc_full | val_bpc_sub256 |
|---|---|---|---|---|
| ctrl | 1,869615 ± 0,003001 | 2,022815 ± 0,008991 | 1,921774 ± 0,004267 | 1,893176 ± 0,003980 |
| d_mlp384 | 1,856749 ± 0,002854 | 2,011557 ± 0,008519 | 1,910766 ± 0,003610 | 1,882645 ± 0,002991 |
| sgjepa_gru | 1,800065 ± 0,006636 | 1,889829 ± 0,010664 | 1,719062 ± 0,003373 | 1,695746 ± 0,002871 |

Écarts appariés par graine (delta = X − Y ; SE ddof=1/√3 ; p bilatéral Student df=2) :

| comparaison | bpc large | bpc externe |
|---|---:|---:|
| d_mlp384 − ctrl | −0,012866 ± 0,000190 (3/3, p = 0,00022) | −0,011259 ± 0,000741 (3/3, p = 0,0043) |
| sgjepa_gru − ctrl | **−0,069550 ± 0,004283** (3/3, p = 0,0038) | **−0,132986 ± 0,008750** (3/3, p = 0,0043) |
| sgjepa_gru − d_mlp384 | **−0,056685 ± 0,004125** (3/3, p = 0,0053) | **−0,121728 ± 0,008011** (3/3, p = 0,0043) |

Par graine, bpc large : ctrl 1,868438 / 1,873734 / 1,866672 ; d_mlp384 1,855931 /
1,860581 / 1,853736 ; sgjepa_gru 1,807218 / 1,801750 / 1,791227.
Le critère bpc du PLAN §5.4 est **atteint** (delta large ≤ −2 SE et pas de dégradation
> 1 SE sur l'externe) pour `sgjepa_gru` contre `ctrl` **et** contre `d_mlp384`.

## 4. Logique des mots (moyenne n=3, détail par graine dans `mesures/resultats.md`)

| métrique | ctrl | d_mlp384 | sgjepa_gru | chance / remarque |
|---|---:|---:|---:|---|
| retrieval train_global | 0,074074 | 0,074074 | 0,004444 | sgjepa < ctrl (p = 0,0058) |
| retrieval G1 | 0,037500 | 0,037500 | 0,052778 | +1,6 SE vs ctrl, n.s. |
| retrieval G2 | 0,816667 | 0,816667 | 0,133333 | sgjepa < ctrl (p = 0,0041) |
| retrieval analogie | 0,238994 | 0,238994 | 0,015723 | sgjepa < ctrl (p = 0,018) |
| retrieval transformation | 0,009091 | 0,009091 | 0,006061 | n.s. |
| retrieval temps | 0,266667 | 0,266667 | 0,241667 | n.s. |
| retrieval négation | 0,958333 | 0,958333 | 0,333333 | sgjepa < ctrl (p = 0,0099) |
| retrieval catégorie | 0,000000 | 0,000000 | 0,005650 | n.s. |
| sonde catégorie | 0,203704 | 0,203704 | 0,111111 | majorité 0,135 (10 classes) ; sgjepa = majorité, ≤ ctrl |
| sonde ordre | 1,000000 | 1,000000 | 1,000000 | **dégénérée** : 1 classe dans le train |
| sonde temps | 1,000000 | 1,000000 | 0,974359 | majorité 0,519 ; > hasard+2 SE mais < ctrl |
| sonde négation | 1,000000 | 1,000000 | 1,000000 | **dégénérée** : 1 classe dans le train |
| G3 | — | — | — | **non calculable** : une seule gravité dans le train (30 lignes `altere` toutes en test) |
| composition mse / inverse mse / noncomm diff | — | — | 0,001826 / 0,048896 / 0,283712 | pas de référence ctrl (couche absente) |
| pertes latentes mse (banc train) | — | — | 0,058963 | idem |

Constats : les sondes `ordre` et `negation` sont triviales par construction (une seule
classe dans le train) et ne peuvent pas servir de critère. La sonde `temps` est au-dessus
du hasard mais **pas** au-dessus de `ctrl` (+0,974 vs 1,000). Aucune tâche logique de
`sgjepa_gru` n'est au-dessus du hasard + 2 SE **et** ≥ ctrl + 2 SE. Sur le retrieval,
`sgjepa_gru` est **nettement en dessous** de `ctrl` (analogie, négation, G2, global).
Les métriques logiques de `d_mlp384` sont identiques à `ctrl` au chiffre près (le MLP v7
n'agit pas sur les états lus par les sondes/retrieval) ; ce n'est pas une erreur de copie.

## 5. Comparaison avec la référence v7 propre

- `ctrl` reproduit exactement la référence v7 propre (3 graines 0–2) :
  1,869615 / 2,022815 (large / externe) au chiffre près → le code d'évaluation est
  cohérent avec v7 ; aucune réévaluation des checkpoints v7 n'a donc été lancée.
- `d_mlp384 − ctrl` re-mesuré ici : −0,012866 / −0,011259 (n=3) contre −0,010748 /
  −0,010975 dans v7 propre (n=10) : même signe et même ordre de grandeur.

## 6. Verdict honnête : **partiel**

Règle PLAN §5.4 appliquée par `src/aggregate_sgjepa.py` (`mesures/resume_sgjepa.json`,
bloc `verdict`) :

- **bpc : réussi** — `sgjepa_gru` fait −0,0696 bpc large (16,2 SE) et −0,1330 externe
  contre `ctrl`, et −0,0567 / −0,1217 contre `d_mlp384` ; 3/3 graines gagnantes ; pas de
  dégradation externe. C'est un gain bien au-delà de 2 SE, mais sur **n = 3 graines**.
- **logique : non atteint** — aucune tâche au-dessus de hasard + 2 SE **et** de `ctrl` +
  2 SE ; retrieval inférieur à `ctrl` ; G3 non calculable ; sondes ordre/négation
  dégénérées.
- Le PLAN définit `réussi` = bpc significatif **et** au moins une tâche logique/composition
  au-dessus du hasard et du contrôle. Cette seconde condition manque, donc le verdict
  automatique est **partiel**. À noter : la définition littérale de `partiel` du PLAN
  (« tâches logiques au-dessus du hasard mais bpc non significatif ») ne colle pas non
  plus exactement — ici c'est l'inverse (bpc très significatif, logique au niveau du
  hasard/contrôle). Je le dis tel quel plutôt que de forcer une case.
- Interprétation prudente : le gain bpc de `sgjepa_gru` (+0,13 bpc externe, ~+6,6 %)
  est réel sur ces 3 graines et ce budget, mais il ne s'accompagne d'aucun gain de
  représentation mesurable sur la logique des mots, et le retrieval latent se dégrade.
  Le corpus est petit (3 graines) : confirmer sur 5+ graines avant toute conclusion forte.

## 7. Ce qui reste à faire

- Ablations `sans L_comp` et `sans SIGReg` × 3 graines : **non commencées** (temps).
- Extension à 5 graines pour consolider le delta bpc et les tâches logiques.
- G3 : impossible sur ce banc (une seule gravité dans le train) ; il faut un banc avec
  plusieurs gravités côté train pour le rendre calculable.
- Vérification palier 2 par vous (non relancé ici).

## 8. Fichiers du commit

- `src/` : `train_sgjepa.py` (ajout `DMLPModel`, bras `ctrl`/`d_mlp384`, `--accel`,
  reprise, garde), `eval_sgjepa.py` (`--variant ctrl|d_mlp384|sgjepa_gru`),
  `run_runs.py` (orchestrateur 2 workers, reprise), `aggregate_sgjepa.py` (stats §5.4,
  verdict), et le reste de `sg-jepa-exec` recopié.
- `assets/`, `vendor/socle_e1/` : identiques à `sg-jepa-exec`.
- `mesures/runs/{ctrl,d_mlp384,sgjepa_gru}_s{0,1,2}.json` (entraînement : temps, RSS,
  paramètres, portes, hash d'état, étapes) et `mesures/runs/eval_<arm>_s<s>.json`
  (bpc, logique, sha du banc).
- `mesures/resume_sgjepa.json`, `mesures/resultats.md` (générés par le script
  d'agrégation), `RAPPORT.md`.
