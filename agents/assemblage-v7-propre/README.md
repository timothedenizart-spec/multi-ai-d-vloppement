# assemblage-v7-propre

Revalidation des conclusions `assemblage-v7` sur le banc propre construit par `verif-v2`
(commit `c14a11a`), **sans réentraînement** : réévaluation des checkpoints v7 et v6 déjà
entraînés localement.

## Banc propre (règle verif-v2)

8-grammes de tokens BPE exclus contre `train.txt` et `val_sub256` :

- `work/clean/test_large_v3_clean.csv` : 116 phrases / 4 207 tokens,
  sha256 `db24705829b619412f713804117ae9138e104362aa92f1c323857bf25cd432dd` ;
- `work/clean/test_ext_v6_clean.csv` : 232 phrases / 10 818 tokens,
  sha256 `c56cb312385b208fed10873f75f9ff4b1c33c1d85ca733526ddf6a530248bf26`.

Ces CSV de texte brut ne sont pas commités (ignorés via `work/`) ; ils se reconstruisent
avec `agents/verif-v2/src/build_clean_bench.py` et les sha256 sont vérifiés à chaque
évaluation.

## Prérequis locaux (non commités)

- checkpoints v7 : `agents/assemblage-v7/work/full/v7_*.pt` et `v7ext{3200,4000}_d_mlp384_s*.pt` ;
- checkpoints v6 : `fresh/agents/assemblage-v6/work/full/v6_*.pt` ;
- entrées : `agents/assemblage-v7/work/{e10_tok.pt,train.txt,val.txt,test_ext_v6.csv}` et
  `agents/assemblage-v7/assets/` ;
- CSV propres copiés dans `work/clean/` depuis `fresh/agents/assemblage-v6/work/clean/`.

## Commandes

```bash
# depuis agents/assemblage-v7-propre (un seul processus, 1 thread par évaluation)
python -u src/run_evals.py       # 57 checkpoints : 32 v7 + 6 snapshots + 19 v6
python src/aggregate_propre.py   # écrit mesures/resume_propre.json
```

`--old` réévalue en plus les anciens bancs pour la graine 0 de chaque bras (contrôle de
reproduction des chiffres publiés). Les poids, corpus brut et `__pycache__` ne sont jamais
commités.
