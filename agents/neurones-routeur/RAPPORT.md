# Neurones adaptatifs tagués + routeur — rapport de chantier

Branche : `freebuff/neurones-routeur` — dossier : `agents/neurones-routeur/`.
Prototype P.U.L.S.E. en Python + PyTorch CPU sur banc synthétique. Aucun chiffre
du vrai P.U.L.S.E. n'est utilisé. Tous les chiffres ci-dessous viennent de commandes
exécutées (3 graines : 0, 1, 2 ; 1 thread CPU).

## Contenu du dossier

- `rapports/` : `DESIGN.md`, `PROTOCOL*.md`, `RESULTS*.md`, `TABLES*.md` (protocoles écrits avant chaque série de runs).
- `code/` : `pulse/` (modèle, bancs, boucles v1/v2/v3, routeurs), runners, scripts d'analyse, `tests/test_units.py`.
- `mesures/` : `results/` (v1), `results_v2/` (v2), `results_v3/` (v3). Un CSV par famille de mesures, plus deux `summary.json`.

## Les trois passages

### v1 — architecture complète (8 tâches, 6 bras, 54 s)

Croissance par blocs (+8 neurones si exactitude < 0,90, plafond 160), étiquettes dures `T<k>-<id>`
pour tous les neurones servis, cœur K = 8, activation par symbole, routeur séparé.
Verdict global : **PARTIEL**.

| bras | apprend 8/8 ≥ 0,80 | perte rétention T1-T3 | rétention moyenne | verdict |
|---|---|---|---|---|
| `full` (halo 25 %) | oui (min 0,883) | 0,0208 (seuil 0,00825) | 0,886 | échoue |
| `no_halo` (0 %) | oui (min 0,879) | 0,0000 | 0,958 | réussi |
| `halo50` | oui (min 0,872) | 0,0512 | 0,885 | échoue |
| `no_comm` | oui (min 0,881) | 0,0326 | 0,899 | échoue |
| `no_growth` | non (min 0,292) | 0,0061 | 0,690 | échoue |
| `mono` (témoin) | oui (min 0,896) | référence | 0,898 | témoin |

- Sans croissance, T5-T8 tombent à 0,638 / 0,339 / 0,298 / 0,556.
- Le halo n'aide pas et crée l'oubli : 0 % de halo réussit tous les critères, 25 % échoue.
- La communication probabiliste n'a aucun effet mesurable.
- Routeur : 1,000 sur les 8 tâches (banc facile).

### v2 — sélection en phase 2 (12 tâches, 6 bras A-F, 62 s)

Phase 2 = T9-T12 ; mise à jour restreinte avec `SparseAdam` ; espace de travail de 24 neurones neufs.

| bras | exactitude P2 | rétention P1 | ms/pas | verdict |
|---|---|---|---|---|
| A tous | 0,904 | 0,866 | 1,06 | référence |
| B neufs seuls | 0,892 | **0,964** | **0,54** | témoin (hors critère) |
| C neufs + 10 % score | 0,896 | 0,955 | 0,59 | REJETÉ |
| D neufs + 25 % score | 0,894 | 0,940 | 0,63 | REJETÉ |
| E 25 % au hasard | 0,902 | 0,878 | 0,60 | témoin |
| F 25 % les plus proches | 0,889 | 0,838 | 0,70 | REJETÉ |

- Aucun bras C/D/F ne bat le hasard E ; le score d'utilité n'apporte rien à l'apprentissage.
- B domine A pour la rétention (+0,098) et le temps (0,54 contre 1,06 ms/pas), mais converge 1,7× plus lentement et ajoute 101 neurones (H 213).
- T4 (parité) sert de compteur de dégâts : 0,980 pour B, 0,527 pour A, 0,474 pour F.
- Routeur : 0,907 en global, mais **0,542 sur T11/T12** et 0,653 sur T3/T11 : point dur.

### v3 — routeur seul (3 graines, 73 s)

| bras | meilleur réglage | global | T11/T12 | verdict |
|---|---|---|---|---|
| R1 descripteur riche (97 valeurs) | 2048 exemples | 1,000 | 1,000 | RETENU au critère |
| R2 few-shot (prototypes) | K = 500 | 0,956 | 0,736 | REJETÉ |
| R3 contrastif (InfoNCE + 1-PPV) | 512 exemples | 0,977 | 0,861 | REJETÉ |

- Réserve mesurée : R0 (52 valeurs, sans descripteur riche) donne **le même score au même nombre d'exemples** (0,903 à 256, 0,917 à 512, 1,000 à 1024). Le gain vient du nombre d'exemples par décision, pas de la richesse du descripteur.
- Il faut 256 à 1024 exemples non étiquetés d'une tâche nouvelle pour séparer deux tâches qui diffèrent d'une translation de 10 %.
- Coût : R1 = 7 052 paramètres, 0,11-1,45 ms/décision ; R0 = 3 132 paramètres, 0,08-0,22 ms. R2 = 192 paramètres, 0,05 ms.

## Fiche d'intégration — prix mesuré

| brique | réglage retenu | effet mesuré | prix mesuré | source |
|---|---|---|---|---|
| Croissance par blocs | +8 neurones, seuil 0,90, plafond 224 | sans elle, T5-T8 à 0,30-0,64 | +37 neurones en phase 2 (A), 1,06 ms/pas | v1, v2 |
| Étiquettes dures | `T3-014`, tous les neurones servis, cœur K = 8 | rétention 0,958 (v1), 0,964 (v2) | 1 entier par neurone | v1, v2 |
| Halo | 0 % | 25 % : perte 0,021 et T4 à 0,55 ; 50 % : 0,051 | 0 (écarté) | v1 |
| Communication latérale | désactivée | aucun effet mesurable | +0,14 ms/pas si activée | v1 |
| Phase 2 par défaut | neurones neufs seuls (B) | rétention 0,964 contre 0,866 pour A | 0,54 ms/pas, +101 neurones, convergence 1,7× plus lente | v2 |
| Sélection par score | D (25 %) si compromis | rétention 0,940, exactitude inchangée | 0,63 ms/pas, 35 % des paramètres | v2 |
| Sélection par proximité | écartée | rétention 0,838, la pire | — | v2 |
| Routeur | 52 valeurs + 256 à 1024 exemples non étiquetés | 0,903 à 256, 0,917 à 512, 1,000 à 1024 sur T11/T12 | 3 132 paramètres, 0,08-0,22 ms/décision | v3 |
| Routeur riche | 97 valeurs, même nombre d'exemples | identique au routeur simple | 7 052 paramètres, 0,11-1,45 ms | v3 |
| Routeur few-shot | K ≤ 10 étiquetés | 0,29-0,35 sur la paire → inutilisable | 192 paramètres, 0,05 ms | v3 |
| Routeur contrastif | InfoNCE + 1-PPV | 0,861 sur la paire → rejeté | 7 312 paramètres, 0,16-0,32 ms | v3 |

Coût total des trois campagnes : 54 + 62 + 73 = **189 s de CPU**, 20 tests passent, 324 Mo de pointe.

## Non mesuré

- Le vrai P.U.L.S.E. : aucun chiffre du projet n'est utilisé.
- Une translation plus petite que 10 % ou un bruit plus fort ; d'autres classifieurs few-shot ; plus de 3 graines.
- Le coût d'acquisition de 512-1024 exemples réels ; l'effet d'une erreur de routage sur la rétention en phase 2.
- Pas de GPU, pas d'apprentissage en flux avec rejeu, un seul ordre de tâches.

## Reproduire

Interpréteur : `.venv/bin/python` (torch CPU, numpy, pytest), `torch.set_num_threads(1)` dans les runners.

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python run_experiments.py --seeds 0 1 2 --out results
.venv/bin/python run_phase2.py --seeds 0 1 2 --out results_v2
.venv/bin/python run_router3.py
.venv/bin/python analysis_router3.py
```

Les modèles sont déterministes par graine (deux exécutions identiques vérifiées).
