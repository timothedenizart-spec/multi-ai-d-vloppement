# verif-assemblage — vérification à l'aveugle de `freebuff/assemblage-v6`

Branche `freebuff/verif-assemblage`, créée depuis `freebuff/assemblage-v6` (`6259629`).
Lire `RAPPORT.md` pour le verdict et les chiffres.

## Contenu

- `RAPPORT.md` : vérification du code, des tests, des statistiques et réexécution graine 0.
- `code/verify_stats.py` : recalcule depuis les JSON publiés les moyennes, écarts-types,
  tests t appariés (scipy), tâches 2 et 3 ; écrit `mesures/stats_recompute.json`.
- `code/verify_model.py` : vérifie les comptages de paramètres, l'init des portes,
  l'égalité ctrl == socle et b == socle à l'init, et les différences d'init des ablations.
- `code/verify_freeze.py` : vérifie le flux de gradient `CE_key` vers le socle pendant la
  phase conjointe et le gel effectif du socle pendant la phase gelée.
- `code/verify_leak.py` : vérifie la reconstruction du test externe (sha256), les sélections
  de tests et les recouvrements train / val / test.
- `code/run_arm_win.py`, `code/shims/resource.py` : harnais Windows (le code du dépôt
  importe `resource` et utilise `multiprocessing` `fork`, indisponibles sur Windows).
- `code/compare_rerun.py` : compare les JSON réexécutés graine 0 aux JSON publiés.
- `mesures/` : sorties JSON de ces vérifications et JSON de réexécution.

## Réexécution graine 0 (clone neuf de `freebuff/assemblage-v6`)

Le dossier `work/` n'est pas commité. Il a été reconstruit ainsi :

```bash
mkdir -p work/base work/full work/logs
cp <socle-e1>/data/corpus2/train.txt work/train.txt   # sha 1372c826...
cp <socle-e1>/data/corpus2/val.txt   work/val.txt     # sha 84903d80...
git show origin/freebuff/assemblage-v3:agents/assemblage-v3/assets/e10_test_phrases.csv > assets/e10_test_phrases.csv
git show origin/freebuff/assemblage-v3:agents/assemblage-v3/assets/test_large_v3.csv > assets/test_large_v3.csv
python src/make_tokenized.py                          # train 4 603 786 / val 527 089 tokens
# work/task_labels.npy = assets/task_labels_v3.json["labels"]
python src/build_test_ext.py                          # sha256 1ee1481996... identique au publié
```

Puis, avec le shim `resource` de `code/shims` dans `PYTHONPATH` (ou `run_base_win.py`) :

```bash
python code/run_base_win.py --seed 0 --threads 1       # socle base_s0.pt, 2800 pas
python code/run_arm_win.py --arm ctrl  --seed 0        # 600 pas
python code/run_arm_win.py --arm b     --seed 0        # 600 + 800 pas
python code/run_arm_win.py --arm d     --seed 0
python code/run_arm_win.py --arm d_mlp --seed 0
python code/compare_rerun.py
```

Note : `arm_d_mlp_s0.json` existait déjà dans `assemblage-v6/mesures/` ; il a été
sauvegardé puis restauré après la réexécution. Les checkpoints `work/` ne sont pas commités.
