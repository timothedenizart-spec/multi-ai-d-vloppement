# sprint-ponts

Sprint d'architecture P.U.L.S.E. du 21/12 (15h50 → 18h45), branche `freebuff/sprint-ponts`, créée depuis
`freebuff/assemblage-v7-propre` (`0b6a833`, qui contient v7 et v7-propre).

Objectif : tester des idées légères sur le pont MLP dense 48→384→48 (`d_mlp384`, meilleur bras
de v7/v7-propre) sans entraînement lourd.

## Variantes testées

| bras | changement | params pont | params totaux |
|---|---|---|---|
| `base384` | contrôle : pont MLP dense v7 (LayerNorm avant, GELU, porte statique 48) | 37 440 | 642 978 |
| `dynamic_gate` | porte vectorielle dépendante de l'entrée : `sigmoid(W_g·norm(h) + b_g)`, `b_g = logit(0.1)` | 39 744 | 645 282 |
| `postnorm` | LayerNorm sur la sortie du MLP avant la porte (normalisation après le pont) | 37 536 | 643 074 |
| `silu` | activation SiLU au lieu de GELU | 37 440 | 642 978 |
| `dual` | deux ponts en parallèle (384 puis 96), sorties sommées | 46 944 | 652 482 |
| `dual_postnorm` | combinaison `dual` + `postnorm` (LayerNorm de sortie sur les deux ponts) | 47 136 | 652 674 |
| `mlp480` | MLP unique 48→480→48 (contrôle de capacité) | 46 752 | 652 290 |

## Protocole apparié (réduit pour tenir en ≤ 5 min par run)

- Socles `base_s{seed}.pt` de v7 (2800 pas), graines 0–5.
- 400 pas ponts seuls, socle figé, lots 2801..3200, lr ponts 3e-3, AdamW wd 0.01, clip 1.0,
  batch 8, seq 128. Mêmes graines, mêmes lots, mêmes pas, même lr pour tous les bras.
- 1 thread (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0`), garde mémoire 5,80 Gio
  (`MemoryGuard`), un seul processus à la fois.
- Métriques : banc propre externe (`test_ext_v6_clean.csv`, 232 phrases / 10 818 jetons, sha256
  `c56cb312...`) = critère ; banc propre large (`test_large_v3_clean.csv`, 116 / 4 207, sha256
  `db247058...`) ; anciens bancs v3/v6 ; `val_sub256`.
- Stats : delta apparié `variante − base384` par graine, SE = écart-type(ddof=1)/√n, t = moyenne/SE,
  p bilatéral Student df = n−1, gagnantes = delta < 0.
- Graines 0–2 : 5 bras. Graines 3–5 : `base384`, `postnorm`, `dual` (renforcement).

## Repro

```bash
cd agents/sprint-ponts
# prérequis locaux non commités dans work/ : e10_tok.pt, base/base_s0..5.pt, test_ext_v6.csv,
# clean/test_ext_v6_clean.csv, clean/test_large_v3_clean.csv, task_labels.npy,
# assets/test_large_v3.csv, assets/e10_test_phrases.csv (repris de v7 / v7-propre)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 bash run_all.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 bash run_extra.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 bash run_combo.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 bash run_mlp480.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/aggregate_sprint.py
# validation protocole v7 complet (600 conjoints + 800 gelés, 3 graines, ~11-12 min/run)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 bash run_full.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/aggregate_full.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/test_causalite.py
```

Fichiers : `src/sprint_model.py`, `src/train_sprint.py`, `src/train_full.py`,
`src/aggregate_sprint.py`, `src/aggregate_full.py`, `src/test_causalite.py`,
`mesures/arm_*_s*.json`, `mesures/full_*_s*.json`, `mesures/resume_sprint.json`,
`mesures/resume_full.json`, `RAPPORT.md`. La validation complète compare aux JSON
`agents/assemblage-v7/mesures/arm_d_mlp384_s*.json` et
`agents/assemblage-v7-propre/mesures/clean_eval/clean_eval_v7_d_mlp384_s*.json`.
Aucun poids, aucun corpus brut, aucun `__pycache__` commité (`work/` ignoré).
