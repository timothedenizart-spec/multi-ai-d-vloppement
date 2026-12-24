# amelioration-concepts-calcul — SURSAUT, VITAL et amélioration de NAB

Mission : tester les deux concepts écrits mais jamais mesurés (`CONCEPT_SURSAUT.md`,
`CONCEPT_VITAL.md`), puis réduire le coût et chercher des variantes plus fortes de NAB
(`CONCEPT_NAB.md`), contre le contrôle apparié `base384` sur les bancs indépendants Wikipedia
(`wiki_ext`, `wiki_large`), socle P.U.L.S.E. gelé `base_s{seed}.pt`, 400 pas, 1 thread,
lissage d'entraînement 0,05 (`ls005`), évaluation en CE non lissée.

## Contenu

- `RAPPORT.md` — synthèse, verdicts, meilleur résultat chiffré (params, MACs, bpc, temps).
- `RAPPORT_SURSAUT.md` — concept 2 : calcul conditionnel par erreur de prédiction interne.
- `RAPPORT_VITAL.md` — concept 3 : fatigue homéostatique + ré-adressage dynamique.
- `RAPPORT_NAB_AMELIORATIONS.md` — origine du coût ≈2× de NAB, variantes moins chères / plus
  fortes chiffrées avant mesure, criblage 2 graines, confirmation 6 graines, règle de rétention.
- `CONCEPT_SURSAUT.md`, `CONCEPT_VITAL.md`, `CONCEPT_NAB.md` — concepts d'origine (copiés de
  `invention-couche-calcul` pour référence ; prédictions inchangées).
- `src/` — code exécutable : `models.py` (tous les ponts), `train_calc.py`, `common.py`,
  `couts.py`, `aggregate.py`, `tables.py`, `resume.py`, `chrono_calc.py`, `run_all.py`,
  `test_models.py`.
- `mesures/` — JSON produits : `couts.json`, `proto_<bras>_s<graine>.json`,
  `synthese_*.json`, `chrono_*.json`, `RESUME.md` (tableaux générés), `test_models.json`.
- `assets/` — tokenizer BPE 1024 et bancs Wikipedia (`wiki_ext.csv`, `wiki_large.csv`, SHA-256
  vérifiés dans `src/common.py`).
- `vendor/socle_e1/` — copie du socle P.U.L.S.E. utilisée par les runs.

Aucun poids, aucun `__pycache__`, aucun fichier de travail n'est versionné (`work/` est ignoré).

## Script unique pour refaire les mesures

```bash
cd agents/amelioration-concepts-calcul
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python src/test_models.py        # formes, gradients, comptages
python src/couts.py              # params et MACs de tous les bras
python src/run_all.py --phase all --workers 2   # tous les runs + agrégats + chrono
python src/resume.py             # mesures/RESUME.md
```

Phases séparées : `controls` (base384 ls005 6 graines + fidélité sans lissage), `concepts`
(SURSAUT, VITAL, NAB graines 0–2), `screen` (7 variantes NAB graines 0–1), `final`
(VITAL, nab_tied, nab_512_256 graines 2–5), `nab6` (NAB graines 3–5), `chrono` (200 pas
chronométrés par bras), `aggregate`. Les runs d'entraînement sont repris s'il existe déjà
leur JSON (`proto_*_s*.json`).

Le dossier de travail externe (`base/base_s{0..5}.pt` et `e10_tok.pt`) est cherché
automatiquement dans le worktree voisin `sprint-ponts/agents/sprint-ponts/work` ; sinon passer
`--work-root` ou définir `PULSE_WORK_ROOT`. Chaque run a une garde mémoire 5,80 Go et une garde
temps interne de 5 minutes. Ne lancer qu'un ou deux runs à la fois sur la machine partagée.

## Résultats en une ligne

- **SURSAUT** : rejeté en l'état. Δ vs `base384` = −0,00046 bpc (`wiki_ext`, 2/3, p = 0,28) et
  −0,00026 (`wiki_large`, 2/3, p = 0,52) à 3 graines ; le signal de surprise ne sépare les
  jetons difficiles que sur une graine sur trois.
- **VITAL** : passe le seuil strict contre `base384` (6/6 graines ; −0,00773 bpc sur
  `wiki_ext`, p = 0,028 ; −0,00977 sur `wiki_large`, p = 0,0065), mais **pas** contre NAB
  (p = 0,82 / 0,35) ; le ré-adressage n'a jamais été déclenché (0 neurone dormant).
- **NAB amélioré** : aucune variante ne bat NAB significativement (toutes p > 0,3 contre NAB à
  6 graines). `nab_tied` (adresses partagées avec l'entrée) est moins cher (−33 % de params de
  pont, 30 720 MACs/jeton sous `base384`) à qualité statistiquement égale à NAB, mais échoue de
  peu au seuil p < 0,05 sur `wiki_ext` (p = 0,0675, 5/6). `nab_mask` (dense masqué) est ~24 %
  plus rapide que NAB à qualité égale, mais fait 2× plus de MACs. `nab_512_256` passe le seuil
  contre `base384` (6/6, p = 0,025 / 0,009) mais pas contre NAB et coûte +33 % de MACs.
  Avec `ls005`, NAB seul passe le seuil strict contre `base384` : 6/6, p = 0,0456 / 0,0125.
