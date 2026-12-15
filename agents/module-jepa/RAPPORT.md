# Module JEPA — rapport

**Question** : un module de prédiction dans l'espace latent (JEPA) apporte-t-il de la
compréhension à un petit LM français (~130k–300k paramètres, BPE 512, corpus Gutenberg) ?

**Verdict : piste JEPA REJETÉE** comme signal d'entraînement du LM.

## Chiffres décisifs (passage 2, 3 bras × 2 graines, 4000 pas, λ = 0,1)

| bras | params total | test bpc (moy. ± écart) | rang final / 48 | visée h4 − copie naïve | verdict |
|---|---|---|---|---|---|
| `base_wide` (témoin) | 275 072 | 2,1615 ± 0,0167 | — | — | — |
| `aux_sh` | 297 248 | 2,2625 ± 0,0133 | 0,325 | +0,0660 | REJETÉE |
| `inject` | 342 168 | 2,4050 ± 0,0510 | 0,307 | −0,0457 | REJETÉE |

Critère unique fixé avant les runs : RETENUE si un bras bat `base_wide` d'au moins
0,05 bit bpc test, si le rang effectif final ≥ 0,25, si le bras bat la copie naïve à
l'horizon 4, et si l'écart entre graines est plus petit que le gain. Aucun bras ne
remplit le premier point : `aux_sh` coûte **+0,1010 bpc** et `inject` **+0,2435 bpc**.

## Ce qui a été réparé

- Effondrement : rang passé de 0,09–0,16 (passage 1) à 0,31–0,34 en fin d'entraînement,
  par charnière de variance (std = 1) sur latents prédits et latent de contexte,
  décorrélation, blanchiment périodique (pas 250) et prédicteur 3 couches (48→192→192→48).
- Équilibrage des gradients : sans lui, la perte latente noie la langue (test bpc 3,2477).
- Visée multi-horizon (1, 4, 8 segments de 8 tokens) : `aux_sh` bat la copie naïve aux
  trois horizons (+0,1046 / +0,0660 / +0,0740).
- Courbe du rang mesurée à chaque évaluation (0, 500, 1000, 1500, 2000, 2500, 3000,
  3500, 4000) : creux au pas 500 (0,13–0,26), puis remontée régulière.

## Non mesuré

Trois tailles non testées, un seul corpus, deux graines, CPU seulement. Pas d'ablation
isolée du blanchiment ni du prédicteur 3 couches. Pas de tâche aval réelle. Le creux de
rang au pas 500 n'est pas expliqué. 15 tests unitaires passent.

## Recommandation

Abandonner la piste JEPA comme signal d'entraînement du LM à cette échelle : le meilleur
bras (`aux_sh`) coûte +0,1010 bit par caractère contre un témoin de même famille, avec
l'effondrement réparé et la visée validée. Le module réparé reste utilisable comme
analyseur de représentations, hors du gradient du LM.

## Contenu du paquet

- `rapports/` : `PREREGISTRATION.md`, `DESIGN.md`, `REPORT.md`, `REPORT_PASS2.md`,
  `summary.md`, `summary_pass2.md`, `README.md` (détail des deux passages).
- `code/` : `src/pulse/` (modèle, JEPA, données, BPE, sonde, métriques, entraînement),
  `scripts/` (corpus, préparation, suite, synthèses), `tests/test_jepa.py`.
- `mesures/` : 6 CSV (`language`, `representation`, `collapse`, `cost`, `rank_curve`,
  `horizon`) et `runs/` (21 JSON : 12 runs passage 1, 3 diagnostics, 6 runs passage 2).

Aucun poids de modèle, aucun corpus brut, aucun `__pycache__`.
