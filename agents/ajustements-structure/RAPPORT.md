# Ajustements de structure — rapport global (22/12/2026)

Branche `freebuff/ajustements-structure`, base `freebuff/verification-sprint`
(`77dfb35`). Machine locale DESKTOP-K9A2S55, Python 3.12.10, torch 2.15.0+cpu,
1 thread par run. Bancs indépendants `bench/wiki_ext.csv` (232 phrases, 10 800
jetons) et `bench/wiki_large.csv` (116 phrases, 4 611 jetons), zéro recouvrement
avec train/val (copiés de `freebuff/verification-sprint`, même sha256).

## Résumé

Deux pistes isolées, à coût quasi constant, ont été mesurées sur 6 graines
appariées contre `base384`, sur les deux bancs :

| piste | modification | paramètres pont | MACs/jeton | Δ wiki_ext (SE, gagnantes, p) | Δ wiki_large (SE, gagnantes, p) | verdict |
|---|---|---|---|---|---|---|
| **`swiglu256`** | MLP SwiGLU 48→256→48 à la place de 48→384→48 | 37 568 (+128) | 36 864 (=) | **−0,007788** (0,002102 ; **6/6** ; **p=0,0139**) | **−0,008174** (0,002202 ; **5/6** ; **p=0,0138**) | **retenu** |
| **`deep2_150`** | deux couches cachées 150 à la place d'une 384 (iso-paramètres) | 37 392 (−48) | 36 900 (+36) | +0,003326 (0,000913 ; 0/6 ; p=0,0148) | +0,004014 (0,000433 ; 0/6 ; p=0,0002) | **écarté** |

Moyennes absolues (bpc, plus bas = mieux) :

| bras | paramètres totaux | wiki_ext | wiki_large |
|---|---|---|---|
| `base384` (contrôle) | 642 978 | 3,346672 | 3,113593 |
| `swiglu256` | 643 106 | 3,338885 | 3,105419 |
| `deep2_150` | 642 930 | 3,349998 | 3,117607 |

Delta apparié = piste − contrôle par graine (négatif = piste meilleure).
SE = écart-type apparié (ddof=1)/√6 ; t = moyenne/SE ; p bilatéral Student
df = 5 ; gagnantes = delta < 0.

**Gain de `swiglu256`** : −0,00779 bpc sur `wiki_ext` = **−0,233 % relatif**,
−0,00817 bpc sur `wiki_large` = **−0,263 % relatif**. C'est significatif
(p < 0,05) sur les deux bancs avec 5/6 ou 6/6 graines, à coût égal (mêmes MACs,
+128 paramètres, +0,02 % du modèle). C'est la seule piste prometteuse ; elle
reste à confirmer en protocole complet (socle dégelé, 600+800 pas) avant
intégration.

**`deep2_150`** dégrade franchement (0/6 sur les deux bancs). À budget égal,
la largeur unique 384 est meilleure que deux couches de 150 dans ce protocole.

## Protocole et fidélité du contrôle
- Socles `base_s{seed}.pt` (2800 pas, figés) de v7/v5/v6 ; 400 pas sur le pont
  seul ; lots 2801..3200 ; lr pont 3e-3 ; AdamW wd 0,01 ; clip 1,0 ; batch 8 ;
  séquence 128 ; graines 0–5 ; 1 thread par processus ; garde 5,80 Gio
  (`MemoryGuard`, jamais déclenchée, RSS max observé 0,53 GiB).
- Contrôle `base384` : graine 0 réentraînée par notre script → `wiki_ext`
  3,37437512 / `wiki_large` 3,13577277, **identiques au bit** aux JSON publiés
  par `freebuff/verification-sprint` (3,37437512107676 / 3,13577277285337).
  Les graines 1–5 du contrôle sont les JSON publiés (mêmes socles, lots, pas,
  lr, évaluateur), réutilisés tels quels ; `mesures/wiki_bench_base384_s1..5.json`.
- Aucune piste n'ajoute de capacité significative : `deep2_150` a −48 p et
  +36 MACs ; `swiglu256` a +128 p et exactement les mêmes MACs. Pas de contrôle
  élargi nécessaire.
- Toutes les variantes sont causales (décalage/moyenne causale uniquement) et
  vérifiées : perturbation du jeton 10 → logits avant 10 identiques (diff 0,0),
  logits à 10 changent.
- Script unique pour tout refaire :
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python agents/ajustements-structure/src/run_struct.py --jobs 3`
  (ou `--aggregate-only` pour relire les JSON). Il retrouve `sprint-ponts`
  (socles + `e10_tok.pt`) à côté du worktree, ou via `SPRINT_DIR`.

## Limites et honnêteté
- **Temps mural** : d'autres chantiers tournaient en parallèle sur la même
  machine 4 cœurs (~15 processus Python) pendant toute la mesure. Chaque run a
  duré 1 116–1 268 s (dont ~1 100–1 230 s d'entraînement) au lieu de ~2–3 min
  seul, donc au-delà de la limite de 5 min par run. Le protocole numérique est
  respecté (400 pas, 6 graines, 1 thread, mêmes lots, garde 5,80 Gio) et les
  comparaisons appariées ne dépendent pas du temps mural (calcul déterministe,
  reproduction bit-exacte du contrôle prouvée). À signaler pour la relecture.
- **Pistes préparées mais non mesurées** (codées dans `src/struct_model.py`,
  faute de temps machine sous contention) : `bigram48` (terme local
  `W_b h_{t-1}`, +2 400 p, +2 304 MACs) et son contrôle de capacité `wide409`
  (même MLP, largeur 409, +2 425 p, +2 400 MACs) ; `mem4` (moyenne causale des
  4 jetons précédents à l'entrée du MLP, +48 p) ; `layerscale` (gain résiduel
  appris par canal sur le MLP, +48 p). Aucune conclusion n'est tirée pour elles.
- Protocole réduit : 400 pas pont seul, socle figé, un seul banc de domaine
  (Wikipédia ~3,1–3,3 bpc contre ~1,9–2,0 sur les livres). n = 6, p non
  corrigés pour la multiplicité (2 métriques × 2 pistes ; `swiglu256` reste
  < 0,025 = Bonferroni sur 2).

## Fichiers
- `src/struct_model.py` : variantes (`base384`, `swiglu256`, `deep2_150`,
  `bigram48`, `wide409`, `mem4`, `layerscale`), comptage paramètres/MACs.
- `src/run_struct.py` : script unique entraînement + évaluation + agrégation.
- `pistes/swiglu256/RAPPORT.md`, `pistes/deep2_150/RAPPORT.md` : rapports par
  piste (idée, formule, coût, prédiction, tableau par graine, verdict).
- `mesures/wiki_bench_<piste>_s<graine>.json`, `mesures/resume.json`.
- `bench/`, `assets/`, `vendor/` : bancs et code socle copiés pour
  l'auto-suffisance ; `work/` ignoré (aucun poids commité, aucun `__pycache__`).

## Ce qu'il faut à Timothée
1. Confirmer `swiglu256` sur le protocole complet v7 (600 pas conjoints +
   800 pas gelés, socle dégelé) sur au moins 6 graines et les deux bancs
   Wikipédia ; c'est le seul candidat retenu ici (−0,23 % / −0,26 % relatif).
2. Trancher les pistes non mesurées (`bigram48` + `wide409`, `mem4`,
   `layerscale`) sur une machine libre, en respectant la limite de 5 min par
   run (prévoir ~2 runs simultanés au maximum sur 4 cœurs).
3. Décider si un gain de ~0,008 bpc vaut un changement du bloc MLP du pont
   (risque de décaler les chiffres publiés v7) ou s'il faut un banc plus grand
   / multi-domaines avant intégration.
