# Piste `tie` — Partage des poids entre l'entree et la sortie du bloc

**Verdict : écarté (dégradation significative).**

## 1. Idée

Deux matrices 48x384 et 384x48 ont le meme nombre de poids. On les lie : la sortie utilise la transposee de la matrice d'entree (out.weight = in.weight^T). La matrice de sortie n'est plus un parametre distinct ; le biais de sortie est conserve.

## 2. Formule

```
Base:  delta = g * (W_out * gelu(W_in * norm(h)) + b_out), W_out in R^{48x384}
Tie:   delta = g * (W_in^T * gelu(W_in * norm(h)) + b_out), W_in in R^{384x48}
Init: W_in garde l'init kaiming de nn.Linear(48, 384) (non modifiee).
```

## 3. Coût (chiffré d'avance)

params pont 19 008 (-18 432 p, -49,2 %) ; total 624 546 (-2,87 %) ; MACs/jeton total 634 819,5 inchanges (memes deux produits matriciels). Cout << +10 % (le seul bras qui reduit fortement les parametres).

- Code : `src/mesurer.py (bras tie, bridge_params exclut out.weight)`.

## 4. Prédiction (écrite avant les résultats)

Risque de perte de capacite : le bloc perd la moitie de ses parametres et la matrice partagee est contrainte a etre symetrique en composition. Attendu une legere degradation (+0,001 a +0,01 bpc), ou un effet nul si le bloc n'exploite que peu de directions.

## 5. Tableau des 6 graines (bpc, plus bas = mieux)

Contrôle `base384` = mêmes graines, mêmes lots (2801..3200), 400 pas, même lr 3e-3, 1 thread. Delta = bras − base384 (négatif = le bras est meilleur).

| graine | wiki_ext base | wiki_ext bras | delta ext | wiki_large base | wiki_large bras | delta large |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.374375 | 3.387669 | +0.013294 | 3.135773 | 3.146002 | +0.010229 |
| 1 | 3.363819 | 3.382678 | +0.018859 | 3.139709 | 3.156066 | +0.016358 |
| 2 | 3.308107 | 3.316240 | +0.008133 | 3.082619 | 3.091715 | +0.009097 |
| 3 | 3.363129 | 3.367592 | +0.004463 | 3.127684 | 3.134513 | +0.006830 |
| 4 | 3.332868 | 3.348736 | +0.015867 | 3.097773 | 3.108586 | +0.010813 |
| 5 | 3.337735 | 3.358361 | +0.020626 | 3.098003 | 3.115007 | +0.017004 |

## 6. Statistiques appariées (n = 6, ddof = 1, Student bilatérale df = 5)

| banc | delta moyen | SE | t | p | gagnantes | relatif | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| wiki_ext | +0.013540 | 0.002554 | +5.30 | 0.0032 | 0/6 | +0.405 % | ecarte (degradation significative) |
| wiki_large | +0.011722 | 0.001666 | +7.04 | 0.0009 | 0/6 | +0.376 % | ecarte (degradation significative) |

Moyennes absolues : base384 wiki_ext 3.346672, wiki_large 3.113593 ; bras `tie` wiki_ext 3.360213, wiki_large 3.125315.

## 7. Verdict retenu

**écarté (dégradation significative).**

Aucun des deux bancs n'atteint p < 0,05 avec au moins 5 graines gagnantes. Aucune deuxième passe n'est donc déclenchée pour cette piste ; le chiffre mesuré est reporté tel quel.
