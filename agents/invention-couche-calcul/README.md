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

## Résultat en une ligne (banc indépendant Wikipédia, 6 graines)

NAB (512 neurones, top-128 actifs par jeton, adresses apprises) : **36 864 MACs/jeton** (égal
au pont dense 384 ; coût total v7 ×1,0000), 74 944 p de pont (+37 504 p). Sur le banc
**indépendant** Wikipédia (6 graines, 400 pas, socle gelé, 1 thread) :
- vs `base384` : Δ `wiki_ext` = **−0,005782 bpc** (SE 0,002884 ; 5/6 ; p = 0,101) ;
  Δ `wiki_large` = **−0,006879** (SE 0,002395 ; 5/6 ; p = 0,035).
- vs `dense771` (mêmes paramètres) : Δ `wiki_ext` = **−0,004534** (5/6 ; p = 0,105) ;
  Δ `wiki_large` = **−0,005718** (5/6 ; p = 0,021).
- Le gain moyen tient ; il n'est significatif à 5 % que sur `wiki_large`. Les anciens bancs
  `clean_ext` / `clean_large` sont dans `val.txt` (232/232 et 116/116) : leurs chiffres ne font
  plus foi. Le chrono mural (§7.6 du rapport) montre que NAB est plus lent par pas que `base384`
  et `dense771`. Détail et limites dans `RAPPORT.md` §7.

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
