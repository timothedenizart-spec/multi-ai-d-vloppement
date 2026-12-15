# P.U.L.S.E. — module liquide (LNN) : trois passes

**Décision finale : abandonner le liquide, intégrer un adaptateur MLP sans dynamique.**
Fiche de fusion : [`docs/FUSION_SHEET.md`](docs/FUSION_SHEET.md).

**Passe 3 (effet de taille)** : à paramètres égaux, l'adaptateur bat la base élargie de
0,057-0,066 bit de BPC (3 graines sur 3) et de 1,5-7,3 points de décision (2 graines sur
3). Le gain n'est donc pas un simple effet de taille. Détails :
[`docs/RESULTS_ROUND3.md`](docs/RESULTS_ROUND3.md).

Petit module **liquide à temps continu** (LTC simplifié, constante de temps apprise)
couplé à un petit modèle de langue français. Python + PyTorch CPU uniquement.

**Verdict de la passe 2 : REJETÉ.** À paramètres appariés, le liquide fait **pire** que
le placebo sans dynamique : −0,076 bit de BPC et −5,0 points de décision, sur 3 graines
sur 3, pour 2,4× le temps par pas. Détails : [`docs/RESULTS_ROUND2.md`](docs/RESULTS_ROUND2.md).

## Passe 3 — paramètres appariés

| bras | params | BPC test (3 graines) | décision | s/pas |
|---|---:|---|---:|---:|
| base | 129 088 | 2,4077 / 2,4046 / 2,4073 | 0,6992 | 0,058 |
| wide (base élargie) | 140 003 | 2,3904 / 2,3917 / 2,4055 | 0,7000 | 0,067 |
| placebo_half | 134 588 | 2,3661 / 2,3629 / 2,3611 | 0,7417 | 0,072 |
| placebo | 139 992 | 2,3331 / 2,3293 / 2,3396 | **0,7467** | 0,075 |

## Passe 2 (celle qui rejette le liquide)

Corpus français naturel du domaine public (Project Gutenberg, 5,93 M caractères, splits
par livre), 4000 pas, 3 graines, 3 bras.

| bras | params | BPC test | décision (2 continuations) | rappel différé (4 choix) | s/pas | durée du run |
|---|---:|---:|---:|---:|---:|---:|
| base | 129 088 | 2,4065 | 0,6992 | 0,3678 | 0,058 | 4,1 min |
| placebo (sans dynamique) | 139 992 | **2,3340** | **0,7467** | 0,3678 | 0,075 | 5,4 min |
| read4 (liquide, lecture) | 139 996 | 2,4097 | 0,6967 | 0,3978 | 0,181 | **12,5 min** |

Contrôle bloquant : `base` = 0,6992 sur la tâche de décision (seuil 0,560) → la tâche
porte du signal, le verdict est valide. Hasard : 0,500 (continuations), 0,250 (rappel).

Critère écrit avant les runs (`docs/CRITERIA_ROUND2.md`) : read4 retenu s'il bat le
placebo de +0,05 bit et +3 points sur au moins 2 graines sur 3. Résultat : 0 graine sur 3
sur les deux critères → **rejeté, piste arrêtée**.

## Passe 1 (historique)

Première passe sur corpus synthétique, 400 pas, 6 bras : verdict « échoue », mais le
protocole ne pouvait pas trancher (tête de décision bloquée à 0,500, corpus de gabarits).
Archives : `docs/RESULTS.md`, `docs/CRITERIA.md`, `results/*.csv` (sans suffixe `_r2`).

## Structure

```
pulse_lnn/          bibliothèque : liquide, modèle, BPE, corpus naturel, tâche de décision
experiments/        fetch_corpus.py, train_lm.py, decision.py, analyse_round2.py, run_round2.sh
tests/              19 tests unitaires (formes, stabilité, causalité, gradients, BPE, tâche)
docs/               CRITERIA_ROUND2.md, DESIGN_ROUND2.md, RESULTS_ROUND2.md (+ passe 1)
results/            *_r2.csv (passe 2), *.csv (passe 1), ckpt/, logs/
data/corpus/        textes Gutenberg nettoyés, splits par livre, BPE, MANIFEST.json
```

## Reproduire

```bash
python3 -m venv .venv
.venv/bin/pip install torch numpy --index-url https://download.pytorch.org/whl/cpu
python3 -m experiments.fetch_corpus            # ~6 s, 9 livres, MANIFEST.json
.venv/bin/python -m unittest discover -s tests -v     # 19 tests
bash experiments/run_round2.sh                 # 9 runs séquentiels (~80 min au total)
.venv/bin/python -m experiments.analyse_round2  # tableaux + verdict depuis les CSV
```

Un seul run lourd à la fois ; chaque run individuel reste sous 20 minutes (max mesuré :
785 s pour read4).
