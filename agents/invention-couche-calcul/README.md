# invention-couche-calcul — NAB et deux concepts de couche

Mission : inventer une couche de calcul qui augmente l'intelligence de P.U.L.S.E. sans
augmenter massivement le calcul (au plus ~2–4×, idéalement près du coût actuel), puis la
mesurer contre un contrôle apparié sur le socle v7.

## Contenu

- `RAPPORT.md` — synthèse, résultats mesurés, verdict honnête, recommandations, repro.
- `CONCEPT_NAB.md` — **pont à neurones adressés** (routage top-k au niveau du neurone) :
  concept + prédictions écrites avant mesure + résultats ajoutés après mesure.
- `CONCEPT_SURSAUT.md` — calcul conditionnel par erreur de prédiction interne (concept non testé).
- `CONCEPT_VITAL.md` — neurones à vitalité et ré-adressage dynamique (concept non testé).
- `src/` — code exécutable : `model_nab.py`, `train_invention.py`, `common.py`, `couts.py`,
  `test_nab.py`, `aggregate.py`.
- `mesures/` — JSON produits : coûts, runs NAB graines 0–2, contrôle capacité `dense771`
  graines 0–2, reproduction exacte `dense384` graine 0, ablation `aux=0` graine 0, synthèses
  appariées.
- `controles/` — copies des contrôles appariés (`arm_base384`, `proto_dense964`, `proto_moe`)
  pour provenance ; champs de durée machine retirés (consigne).
- `assets/` — tokenizer BPE, étiquettes de tâche, bancs propres (SHA-256 vérifiés dans
  `src/common.py`).
- `vendor/socle_e1/` — copie du socle P.U.L.S.E. (socle-e1) utilisée par les runs.

Aucun poids, aucun `__pycache__`, aucun `work/` n'est versionné.

## Résultat en une ligne

NAB (512 neurones, top-128 actifs par jeton, adresses apprises) : **36 864 MACs/jeton** (égal
au pont dense 384 ; coût total v7 ×1,0000), 74 944 p de pont (+37 504 p). Sur 3 graines,
400 pas, socle gelé : Δ `clean_ext` = **−0,004886 bpc** (SE 0,000995, 3/3, p = 0,039) vs
`base384` ; Δ = **−0,003845 bpc** vs le contrôle de capacité `dense771` à paramètres égaux
(3/3, p = 0,035). Détail et limites dans `RAPPORT.md`.

## Lancer

```bash
cd agents/invention-couche-calcul
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python src/test_nab.py
python src/couts.py
python src/train_invention.py --variant nab --seed 0 --steps 400
```

Le dossier de travail externe (`work/base/base_s*.pt` et `work/e10_tok.pt`) est cherché
automatiquement dans le worktree `sprint-ponts` voisin ; sinon passer `--work-root` ou définir
`PULSE_WORK_ROOT`. Les bancs propres sont dans `assets/clean/` et leur SHA-256 est vérifié.
