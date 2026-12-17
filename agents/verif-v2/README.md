# verif-v2 — banc étanche, réévaluation des bras v6, test d_mlp vs d_nokey

Branche `freebuff/verif-v2`, créée depuis `freebuff/verif-assemblage` (qui contient v6 et
la vérification précédente). Aucun poids, aucun corpus brut, aucun `__pycache__`.

## Contenu

- `RAPPORT.md` — verdict, chiffres mesurés, limites.
- `src/build_clean_bench.py` — construit le banc propre (règle 8-grammes de tokens,
  exclusions train.txt / val_sub256, sha256).
- `src/eval_clean.py` — réévalue un checkpoint v6 sur le banc propre et sur les bancs
  d'origine (contrôle de reproduction).
- `src/train_missing.py` — réentraîne un bras v6 manquant avec la même boucle, les mêmes
  graines et le même budget que `agents/assemblage-v6/src/train_v6.py`, reprise sur disque.
- `src/seed0_check.py` — contrôle de reproduction graine 0 (JSON de réexécution
  verif-assemblage + nos évaluations fraîches sur bancs publiés).
- `src/analyze.py` — agrège `mesures/clean_eval/*.json`, tests appariés, `resume_v2.json`.
- `src/shims/resource.py` — shim Windows de `resource` (même rôle que verif-assemblage).
- `mesures/clean_bench_stats.json` — règle, compteurs retirés/ gardés, sha256.
- `mesures/seed0_repro.json` — écarts graine 0 vs publiés.
- `mesures/clean_eval/` — évaluations par bras/graine (banc propre + bancs d'origine).
- `mesures/retrain/` — journaux JSON des réentraînements.
- `mesures/retrain_run.log` — journal de la file de réentraînement.
- `mesures/resume_v2.json` — agrégat final (tableaux, deltas appariés, t, p).

## Repro (depuis ce dossier, clone avec `agents/assemblage-v6/work/` reconstruit)

```bash
# work/train.txt, work/val.txt, work/e10_tok.pt, assets/, work/test_ext_v6.csv
# reconstruits comme dans verif-assemblage (§2) ; base_s0..s2 dans work/base/
python src/build_clean_bench.py
python src/seed0_check.py
for a in ctrl b d d_mlp; do python src/eval_clean.py --arm $a --seed 0; done
# réentraînements manquants (un processus à la fois, reprise automatique) :
for pair in "d_nokey 0" "d_mlp 1" "d_nokey 1" "d_mlp 2" "d_nokey 2"; do
  set -- $pair; python src/train_missing.py --arm $1 --seed $2; done
for x in d_nokey:0 d_mlp:1 d_nokey:1 d_mlp:2 d_nokey:2; do
  python src/eval_clean.py --arm ${x%:*} --seed ${x#*:}; done
# extension 5 graines (d_mlp/d_nokey) et 3 graines (b/d/ctrl) :
for pair in "d_mlp 3" "d_nokey 3" "d_mlp 4" "d_nokey 4" \
            "b 1" "b 2" "d 1" "d 2" "ctrl 1" "ctrl 2"; do
  set -- $pair; python src/train_missing.py --arm $1 --seed $2
  python src/eval_clean.py --arm $1 --seed $2; done
python src/analyze.py
```

Les CSV de phrases du banc propre (`agents/assemblage-v6/work/clean/*_clean.csv`) ne sont
pas commités (texte du corpus) ; ils sont reconstruits à l'identique par
`src/build_clean_bench.py` et vérifiables par les sha256 de `mesures/clean_bench_stats.json`.
