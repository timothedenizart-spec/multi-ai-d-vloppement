# amelioration-concepts-calcul — SURSAUT, VITAL et amélioration de NAB

Mission : tester les deux concepts écrits mais jamais mesurés (`CONCEPT_SURSAUT.md`,
`CONCEPT_VITAL.md`), puis réduire le coût et chercher des variantes plus fortes de NAB
(`CONCEPT_NAB.md`), contre le contrôle apparié `base384` sur les bancs indépendants Wikipedia
(`wiki_ext`, `wiki_large`), socle P.U.L.S.E. `base_s{seed}.pt`, 1 thread, lissage
d'entraînement 0,05 (`ls005`), évaluation en CE non lissée. Deux campagnes : étude 400 pas
socle gelé (6 graines), puis **protocole complet v7 ordre B** (600 pas conjoints socle dégelé +
800 pas gelés, graines 0–2) pour NAB contre `base384` `ls005`. Décisions : NAB seul retenu,
VITAL arrêtée, SURSAUT clos et rejeté.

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
  `test_models.py`, `train_full.py`, `run_full.sh`, `full_full.py`.
- `mesures/` — JSON produits : `couts.json`, `proto_<bras>_s<graine>.json`,
  `synthese_*.json`, `chrono_*.json`, `RESUME.md` (tableaux générés), `test_models.json`,
  `full_nab_s{0,1,2}.json`, `full_base384_s{0,1,2}.json`, `ref_confirmation_v7_ls005_s{0,1,2}.json`,
  `full_fidelity.json`, `full_synthese_nab_vs_base384.json`.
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

Protocole complet v7 (600 pas conjoints + 800 gelés, garde 1500 s, un run à la fois) :

```bash
bash src/run_full.sh base384 0 1500
bash src/run_full.sh nab 0 1500 && bash src/run_full.sh nab 1 1500 && bash src/run_full.sh nab 2 1500
python src/full_full.py
```

`run_full.sh` attend qu'aucun autre python ne tourne avant chaque run (sans jamais le tuer).
Le contrôle graine 0 est reproduit bit-exactement ; les graines 1–2 du contrôle sont reprises de
`confirmation-v7` (`v7_ls005_s1/s2`, commit `9e54ea4`).

Le dossier de travail externe (`base/base_s{0..5}.pt` et `e10_tok.pt`) est cherché
automatiquement dans le worktree voisin `sprint-ponts/agents/sprint-ponts/work` ; sinon passer
`--work-root` ou définir `PULSE_WORK_ROOT`. Chaque run a une garde mémoire 5,80 Go et une garde
temps interne de 5 minutes. Ne lancer qu'un ou deux runs à la fois sur la machine partagée.

## Résultats en une ligne

- **SURSAUT** : clos, rejeté. Δ vs `base384` = −0,00046 bpc (`wiki_ext`, 2/3, p = 0,28) et
  −0,00026 (`wiki_large`, 2/3, p = 0,52) à 3 graines ; le signal de surprise ne sépare les
  jetons difficiles que sur une graine sur trois.
- **VITAL** : arrêtée. Elle passait le seuil strict contre `base384` (6/6 graines ; −0,00773 bpc
  sur `wiki_ext`, p = 0,028 ; −0,00977 sur `wiki_large`, p = 0,0065), mais **pas** contre NAB
  (p = 0,82 / 0,35) ; le ré-adressage n'a jamais été déclenché (0 neurone dormant). Pas de run
  4 000 pas, pas de graines 6–9.
- **NAB protocole complet v7 (600 + 800 pas, graines 0–2 vs `base384` ls005)** : **échoué,
  non confirmé**. `wiki_ext` Δ = −0,003490 (SE 0,000904, t = −3,86, p = 0,0610, 3/3) ;
  `wiki_large` Δ = −0,001065 (SE 0,001230, t = −0,87, p = 0,4781, 2/3). Aucun banc ne passe
  p < 0,05 ; NAB n'est donc pas candidat à l'intégration. Contrôle graine 0 bit-exact.
- **NAB amélioré** : aucune variante ne bat NAB significativement (toutes p > 0,3 contre NAB à
  6 graines). `nab_tied` (adresses partagées avec l'entrée) est moins cher (−33 % de params de
  pont, 30 720 MACs/jeton sous `base384`) à qualité statistiquement égale à NAB, mais échoue de
  peu au seuil p < 0,05 sur `wiki_ext` (p = 0,0675, 5/6). `nab_mask` (dense masqué) est ~24 %
  plus rapide que NAB à qualité égale, mais fait 2× plus de MACs. `nab_512_256` passe le seuil
  contre `base384` (6/6, p = 0,025 / 0,009) mais pas contre NAB et coûte +33 % de MACs.
  Avec `ls005`, NAB seul passait le seuil strict en 400 pas contre `base384` : 6/6,
  p = 0,0456 / 0,0125. Décision : **NAB seul retenu** (aucune variante adoptée) ; `nab_tied`
  (chrono ×0,85 de NAB à qualité égale) et `nab_mask` (×0,76) restent des pistes de coût non
  adoptées. **Nota bene** : si le coût devient limitant, `nab_tied` est l'option ×0,85.
