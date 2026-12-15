# P.U.L.S.E. — prototype JEPA + petit LM français (CPU)

Prototype autonome : un module qui prédit dans l'espace des représentations (JEPA)
coopère avec un petit modèle de langue français, comparé à un témoin sans JEPA.
Bras : `base`, `base_wide` (témoin apparié en paramètres), `aux` (perte auxiliaire sur
module découplé), `aux_sh` (perte auxiliaire branchée sur les états cachés du LM),
`inject` (prédiction latente réinjectée en contexte).
Python + PyTorch CPU uniquement. Aucun code du dépôt P.U.L.S.E. n'est présent ici,
donc aucun chiffre de ce dépôt n'est réutilisé ou comparé.

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install torch numpy --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install pytest
```

## Reproduction complète

```bash
.venv/bin/python scripts/fetch_corpus.py      # livres français (Gutenberg) -> data/corpus
.venv/bin/python scripts/prepare.py           # BPE 512 + tokens -> data/prepared
.venv/bin/python -m pytest tests -q           # 15 tests unitaires
.venv/bin/python scripts/suite.py --plan all --steps 4000 --seeds 0 1   # runs -> results/*.csv
.venv/bin/python scripts/summarize.py         # tableaux + verdict -> results/summary.md

# deuxième passage : réparation de l'effondrement, 3 bras, multi-horizon
.venv/bin/python scripts/suite.py --plan repair --steps 4000 --seeds 0 1
.venv/bin/python scripts/rebuild_csv.py       # CSV reconstruits depuis results/runs/*.json
.venv/bin/python scripts/summarize_repair.py  # -> results/summary_pass2.md
```

## Lecture des résultats

- `docs/PREREGISTRATION.md` : critères écrits avant les runs.
- `docs/DESIGN.md` : architecture du module, modes de coopération, tests, limites.
- `docs/REPORT.md` : mesures du premier passage, verdict, recommandation.
- `docs/REPORT_PASS2.md` : réparation de l'effondrement, courbe du rang, visée
  multi-horizon, verdict final (piste rejetée).
- `results/language.csv`, `results/representation.csv`, `results/collapse.csv`,
  `results/cost.csv` : un CSV par famille de mesures ; `results/runs/*.json` : détail par run
  (courbe de validation, config, instantanés d'effondrement).
