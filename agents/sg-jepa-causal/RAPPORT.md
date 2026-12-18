# SG-JEPA causal — correction du pooling, test de causalité, 9 réentraînements et verdict

Branche `freebuff/sg-jepa-causal`, dossier `agents/sg-jepa-causal/`.
Tous les chiffres ci-dessous sortent des scripts de ce dossier et des JSON commités dans
`mesures/` (aucune valeur saisie à la main). Aucun poids, corpus brut ni `__pycache__` dans
le commit. Le run palier 2 n'a pas été touché : aucun entraînement palier 2 n'a été lancé.

## 0. Verdict honnête final : **ÉCHOUE**

Avec le pooling rendu causal et un budget strictement égal (3 bras × 3 graines, mêmes lots,
mêmes pas, même lr, même graine du socle) :

- le gain bpc apparent de `sgjepa_gru` (`−0,0696` large / `−0,1330` externe, dû à la fuite
  intra-mot) **disparaît** ; le modèle corrigé est au niveau de `ctrl`, très légèrement
  au-dessous en moyenne (`−0,00275` large, `−0,00430` externe), mais **nettement moins bon
  que `d_mlp384`** (`+0,01011` large / `+0,00696` externe, 0/3 graines gagnantes, p = 0,021 /
  0,010) ;
- **aucune tâche logique** n'est au-dessus de `hasard + 2 SE` **et** de `ctrl + 2 SE` ;
  plusieurs métriques de retrieval sont au niveau du hasard ou très en dessous de `ctrl` ;
- le critère de verdict PLAN §5.4 conduit à **échoue** (bpc dégradé > 1 SE vs `d_mlp384` sur
  l'externe, et aucune tâche logique ne satisfait le seuil de succès ; les seules métriques
  au-dessus du hasard — `retrieval_temps`, `probe_temps` — restent sous `ctrl`).

Conclusion : **la couche SG-JEPA corrigée n'apporte ni gain bpc ni gain logique mesurable
sur ce banc et ce budget**. Le gain précédent était un artefact de fuite, confirmé et
éliminé.

## 1. Correction du pooling non causal

Choix retenu : **injection du latent à la frontière entre deux mots** (option 2 acceptée).
Le pooling `s_w = moyenne des h_pre du mot w` et l'encodeur de mot sont inchangés pour les
cibles JEPA auxiliaires (`z_w`), mais le latent `z_w` n'est plus réinjecté dans les tokens
du mot `w`. À la position `t`, on n'injecte que le dernier mot **déjà terminé strictement
avant `t`** (le mot précédent) : le mot n'est injecté qu'après son dernier token, jamais
dans ses propres tokens ni dans un mot futur. Code modifié : `src/sgjepa_model.py`
(`PulseSGJEPA.forward`, calcul `ended` / `prefix = cummax` / décalage d'une position).

Le reste de la couche est inchangé : encodeur de mots 78 432 p, action/gravité 48 512 p,
GRU 395 392 p, H=16, K=4, γ=0,9, `L_comp`, SIGReg, pont `W_out` + porte 48 init 0
(12 384 p), 600 pas conjoints lots 3601..4200 (lr socle 1,5e-3 / couche 3e-3) puis 800 pas
socle gelé lots 2801..3600 (lr couche 3e-3). Total couche 534 720 p, ensemble 1 140 258 p.

**Porte 0 bit-exacte** : avant tout entraînement, `test_gate_zero_logits_bitexact` mesure
écart max logits socle vs SG-JEPA = **0,0** (`torch.equal = True`, porte 48 paramètres à 0,
lot réel 3601). Suite complète `python src/test_sgjepa.py` : **11/11 OK**
(`mesures/tests.json`), y compris le nouveau test causal.

## 2. Test automatique de causalité (bloquant, pytest)

Fichier `src/test_causalite.py` (aussi ajouté à la liste `TESTS` de `src/test_sgjepa.py`).
Pour chaque bras (`ctrl`, `d_mlp384`, `sgjepa_gru`), sur un lot réel 2×32 (pas 3601,
graine 0), pour chaque position `t = 0..30`, les tokens `t+1` et suivants sont remplacés par
d'autres tokens BPE et on vérifie que les logits aux positions `≤ t` ne changent **jamais**
(écart max exactement 0,0). La porte de `sgjepa_gru` est fixée à 1,0 dans le test
(déterministe) : à porte 0 tout écart serait masqué, ce qui rendrait le test trivial.

Preuve enregistrée dans `mesures/test_causalite_preuve.json` :

| code | `ctrl` | `d_mlp384` | `sgjepa_gru` | pytest |
|---|---:|---:|---:|---|
| ancien pooling (commit `49d8c0b`, copie isolée) | 0,0 | 0,0 | **0,5240** (à t=28) | **échec** (rc=1) |
| pooling causal corrigé | 0,0 | 0,0 | **0,0** | **passe** |

Contrôle supplémentaire sur les 9 checkpoints entraînés
(`python src/eval_causalite_checkpoints.py` → `mesures/causalite_checkpoints.json`) :
écart max = **0,0** pour les 9 runs ; norme de porte des checkpoints `sgjepa_gru`
0,555 / 0,570 / 0,552 (non effondrée à zéro, donc le chemin d'injection est bien actif).

## 3. Protocole des 9 réentraînements

Commandes : `python src/run_runs.py --max-workers 2 --phase all` (chaque run :
`train_sgjepa.py --arm <arm> --seed <s> --joint-steps 600 --frozen-steps 800 --threads 1
--ckpt-every 50 --log-every 50 --accel`, puis `eval_sgjepa.py --variant <arm> --seed <s>`).
2 workers, 1 thread chacun, garde 5,80 Gio. Mêmes conditions que les runs de référence.
`ctrl` = socle seul 600 pas (pas de phase gelée) ; `d_mlp384` et `sgjepa_gru` = 600 pas
conjoints + 800 pas gelés.

- Paramètres : `ctrl` 605 538 ; `d_mlp384` 642 978 ; `sgjepa_gru` 1 140 258.
- Temps d'entraînement moyens : `ctrl` 194,4 s ; `d_mlp384` 356,6 s ; `sgjepa_gru` 898,3 s
  (882,0 / 890,5 / 922,4 s par graine) ; pic RSS moyen 0,493 / 0,516 / 0,575 GiB
  (max 0,578 GiB, très sous la garde).
- Portes finales : `d_mlp384` 0,968 / 1,007 / 1,043 ; `sgjepa_gru` 0,555 / 0,570 / 0,552.
- Reproductibilité : les `state_hash` de `ctrl` et `d_mlp384` (3 graines) sont **identiques**
  à ceux des runs précédents (`sg-jepa-runs`, commit `8004e4e`), et les bpc `ctrl` /
  `d_mlp384` sont identiques aux chiffres v7 propre. Seul le code de `sgjepa_gru` change.

## 4. Résultats bpc (moyenne ± écart-type ddof=0, n=3)

Source : `mesures/runs/eval_*_s*.json`, agrégé par `src/aggregate_sgjepa.py`
(`mesures/resume_sgjepa.json`, `mesures/resultats.md`).

| bras | bpc large (116 ph. / 4 207 jetons) | bpc externe (232 ph. / 10 818 jetons) | val_bpc_full | val_bpc_sub256 |
|---|---:|---:|---:|---:|
| `ctrl` | 1,869615 ± 0,003001 | 2,022815 ± 0,008991 | 1,921774 ± 0,004267 | 1,893176 ± 0,003980 |
| `d_mlp384` | 1,856749 ± 0,002854 | 2,011557 ± 0,008519 | 1,910766 ± 0,003610 | 1,882645 ± 0,002991 |
| `sgjepa_gru` (corrigé) | 1,866861 ± 0,004696 | 2,018512 ± 0,009437 | 1,916408 ± 0,004472 | 1,887911 ± 0,004242 |

Écarts appariés par graine (delta = X − Y ; SE = σ(ddof=1)/√3 ; p bilatéral Student df=2) :

| comparaison | bpc large | bpc externe |
|---|---:|---:|
| `d_mlp384 − ctrl` | −0,012866 ± 0,000190 (3/3, t = −67,84, p = 0,00022) | −0,011259 ± 0,000741 (3/3, t = −15,20, p = 0,0043) |
| `sgjepa_gru − ctrl` | −0,002754 ± 0,001318 (3/3, t = −2,09, p = 0,172) | −0,004303 ± 0,000517 (3/3, t = −8,32, p = 0,014) |
| `sgjepa_gru − d_mlp384` | **+0,010111 ± 0,001494** (0/3, t = +6,77, p = 0,021) | **+0,006956 ± 0,000706** (0/3, t = +9,85, p = 0,010) |

Recalcul indépendant avec `scipy.stats.ttest_rel` : écarts **0,0** avec l'agrégation
(`mesures/controle_stats.json`). Par graine, bpc large : `ctrl` 1,868438 / 1,873734 /
1,866672 ; `d_mlp384` 1,855931 / 1,860581 / 1,853736 ; `sgjepa_gru` 1,863747 / 1,873497 /
1,863337.

Lecture : le delta `sgjepa_gru − ctrl` est négatif sur 3/3 graines, mais faible
(−0,0028 large / −0,0043 externe). Le seuil littéral « ≥ 2 SE » est franchi sur le large
(t = −2,09) avec p = 0,17 à df=2 ; sur l'externe t = −8,32, p = 0,014. En revanche
`sgjepa_gru` est **dégradé** de +0,0101 / +0,0070 par rapport à `d_mlp384` (0/3 graines
gagnantes, > 1 SE sur l'externe). L'ancien gain de −0,0696 / −0,1330 n'existe plus.

## 5. Logique des mots et hasards recalculés

Moyennes n=3 (`mesures/resume_sgjepa.json`) ; hasards recalculés dans
`aggregate_sgjepa.py` (`chances.retrieval` : tirage uniforme parmi les latents candidats,
hasard exact + moyenne sur 10 000 tirages ; `chances.probes` : majorité train/test,
uniforme, tirage aléatoire sur 10 000 tirages ; seuils à p + 2 SE binomiale
`sqrt(p(1−p)/n)`).

| métrique | ctrl | d_mlp384 | sgjepa_gru | hasard | écart vs ctrl | au-dessus hasard+2SE | ≥ ctrl+2SE |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| retrieval train_global | 0,0741 | 0,0741 | 0,0030 | 0,0067 | −0,0711 ± 0,0068 (p=0,009) | non | non |
| retrieval G1 | 0,0375 | 0,0375 | 0,0375 | 0,0271 | 0,0000 ± 0,0024 | non | non |
| retrieval G2 | 0,8167 | 0,8167 | 0,1000 | 0,0800 | −0,7167 ± 0,0601 (p=0,007) | non | non |
| retrieval analogie | 0,2390 | 0,2390 | 0,0157 | 0,0189 | −0,2233 ± 0,0346 (p=0,023) | non | non |
| retrieval transformation | 0,0091 | 0,0091 | 0,0152 | 0,0175 | +0,0061 ± 0,0080 | non | non |
| retrieval temps | 0,2667 | 0,2667 | 0,2333 | 0,0250 | −0,0333 ± 0,0363 | oui | non |
| retrieval négation | 0,9583 | 0,9583 | 0,2292 | 0,0625 | −0,7292 ± 0,0551 (p=0,006) | non | non |
| retrieval catégorie | 0,0000 | 0,0000 | 0,0169 | 0,0182 | +0,0169 ± 0,0085 | non | non |
| sonde catégorie | 0,2037 | 0,2037 | 0,2407 | 0,1667 (test) | +0,0370 ± 0,0668 | non | non |
| sonde ordre | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 0,0000 | **dégénérée** (1 classe) | non |
| sonde temps | 1,0000 | 1,0000 | 0,9231 | 0,5385 (test) | −0,0769 ± 0,0444 | oui | non |
| sonde négation | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 0,0000 | **dégénérée** (1 classe) | non |
| G3 | — | — | — | — | — | **non calculable** | — |

- Hasards aléatoires 10 000 tirages : sondes `categorie` 0,1011 (uniforme 0,10 ;
  majorité test 0,1667) ; `temps` 0,4990 (majorité test 0,5385) ; `ordre` et `negation`
  1,0 (dégénérées). Retrieval : `train_global` 0,0066 (exact 0,0067), `G1` 0,0270
  (exact 0,0271), `G2` 0,0790 (exact 0,0800), `analogie` 0,0187 (exact 0,0189),
  `negation` 0,0619 (exact 0,0625) — détail complet dans `chances`.
- Composition (`sgjepa_gru` seulement) : composition MSE 0,001423, inverse MSE 0,034164,
  non-commutativité 0,249046, perte latente banc train 0,059529 ; pas de contrôle `ctrl`
  (couche absente) ni de hasard explicite → hors critère de succès, comme le note
  l'agrégation (`composition_dans_critere: false`).
- Diagnostic identique à la vérification : `probe_ordre` et `probe_negation` ont une seule
  classe dans le train (triviales) ; G3 n'a qu'une gravité dans le train (non calculable).

## 6. Agrégation corrigée et application de PLAN §5.4

Corrections dans `src/aggregate_sgjepa.py` :
1. **hasard du retrieval** explicite (exact par tirage uniforme parmi les candidats +
   baseline aléatoire 10 000 tirages), sélection des requêtes/candidats identique à
   `eval_sgjepa.py` ;
2. **baseline aléatoire demandée** pour les sondes : majorité train/test, uniforme et
   tirage aléatoire sur 10 000 tirages (seed fixe) ;
3. **SE d'accuracy binomiale** `sqrt(p(1−p)/n_eval)` au lieu de l'écart-type entre graines
   pour le seuil « hasard + 2 SE » ; SE appariées conservées pour « ≥ contrôle + 2 SE » ;
4. **verdict strict** : suppression de la branche favorable `elif ... or crit_bpc: partiel`
   qui classait « partiel » un modèle au bpc significatif mais sans tâche logique.

Règle appliquée : `réussi = (bpc large ≤ −2 SE vs ctrl ET bpc externe ≤ +1 SE vs ctrl) ET
au moins une tâche logique/composition > hasard + 2 SE ET ≥ ctrl + 2 SE` ;
`partiel = tâches logiques au-dessus du hasard mais bpc non significatif ou dégradé ≤ 1 SE` ;
`échoue = bpc dégradé > 1 SE ou tâches au niveau du hasard`.

Ici : `critere_bpc_sg_vs_ctrl.reussi_bpc_2se = true` (large −2,09 SE, externe −8,32 SE),
mais `sgjepa_gru` est dégradé > 1 SE sur l'externe vs `d_mlp384`
(`degrade_plus_1se_ext = true`), `logique_succes = []`, `logique_au_dessus_hasard_2se =
["retrieval_temps", "probe_temps"]` (toutes deux sous `ctrl`, donc pas de succès logique).
Verdict calculé : **échoue** (et même en ne regardant que `ctrl`, l'absence totale de tâche
logique ≥ contrôle + 2 SE et le bpc au niveau de `ctrl` ne permettent ni `réussi` ni
`partiel`).

## 7. Fichiers livrés dans `agents/sg-jepa-causal/`

- `src/` : copie du code des runs avec `sgjepa_model.py` corrigé (injection à la frontière
  de mot), `test_causalite.py` (pytest), `test_sgjepa.py` (11 tests dont causalité),
  `eval_causalite_checkpoints.py`, `aggregate_sgjepa.py` corrigé, `run_runs.py`,
  `train_sgjepa.py`, `eval_sgjepa.py`, `sgjepa_data.py`, `sgjepa_loss.py`, `actions.py`,
  `common.py`, `accelerateur.py`, `bench_50pas.py`.
- `mesures/runs/` : 9 JSON d'entraînement `{ctrl,d_mlp384,sgjepa_gru}_s{0,1,2}.json` et
  9 JSON d'évaluation `eval_*.json` (bpc, logique, composition, sha du banc).
- `mesures/resume_sgjepa.json`, `mesures/resultats.md` (générés par l'agrégation).
- `mesures/tests.json` (11/11), `mesures/test_causalite_preuve.json`,
  `mesures/causalite_checkpoints.json`, `mesures/controle_stats.json`.
- `assets/`, `vendor/socle_e1/` : identiques à `sg-jepa-runs` (socle P.U.L.E. inchangé).

Commandes pour tout rejouer :

```bash
export SGJEPA_WORKSPACE=<racine du workspace avec fresh/ et repo/>
cd agents/sg-jepa-causal
python -m pytest -q src/test_causalite.py
python src/test_sgjepa.py
python src/run_runs.py --max-workers 2 --phase all
python src/eval_causalite_checkpoints.py
python src/aggregate_sgjepa.py
```

## 8. Limites

- n = 3 graines seulement ; un écart significatif à 2 SE avec df=2 correspond à p ≈ 0,17.
  Confirmer sur 5+ graines avant toute conclusion fine sur le petit avantage
  `sgjepa_gru − ctrl`.
- Le test causal sur modèle neuf force la porte à 1,0 ; sur les checkpoints entraînés la
  porte est celle apprise (0,55–0,57) et le contrôle donne aussi 0,0.
- Ablations `sans SIGReg` / `sans L_comp`, variantes SSM/Transformer et G3 exploitable ne
  sont pas traitées ici.
- Le palier 2 n'a pas été relancé, comme demandé.
