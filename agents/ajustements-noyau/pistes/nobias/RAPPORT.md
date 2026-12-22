# Piste `nobias` — Biais retires des deux couches lineaires du bloc

**Verdict : écarté (dégradation significative).**

## 1. Idée

Supprimer les biais de la projection d'entree 48->384 et de la projection de sortie 384->48. La couche de normalisation en amont et la porte de sortie peuvent deja porter un decalage ; les biais des lineaires sont donc un candidat naturel au retrait.

## 2. Formule

```
Bloc de base: delta = g * (W_out * gelu(W_in * norm(h) + b_in) + b_out)
Variante:     delta = g * (W_out * gelu(W_in * norm(h)))
```

## 3. Coût (chiffré d'avance)

params pont 37 008 (-432 p, -1,15 %) ; total 642 546 (-0,067 %) ; MACs/jeton total 634 819,5 inchanges (les biais sont des additions, pas des MACs). Cout << +10 %.

- Code : `src/mesurer.py (bras nobias)`.

## 4. Prédiction (écrite avant les résultats)

Quasi neutre ; les biais des lineaires sont redondants avec LayerNorm + porte. Attendu |delta| < 0,001 bpc et -432 parametres.

## 5. Tableau des 6 graines (bpc, plus bas = mieux)

Contrôle `base384` = mêmes graines, mêmes lots (2801..3200), 400 pas, même lr 3e-3, 1 thread. Delta = bras − base384 (négatif = le bras est meilleur).

| graine | wiki_ext base | wiki_ext bras | delta ext | wiki_large base | wiki_large bras | delta large |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.374375 | 3.374714 | +0.000339 | 3.135773 | 3.136212 | +0.000439 |
| 1 | 3.363819 | 3.364286 | +0.000467 | 3.139709 | 3.140625 | +0.000916 |
| 2 | 3.308107 | 3.308745 | +0.000639 | 3.082619 | 3.082859 | +0.000240 |
| 3 | 3.363129 | 3.363946 | +0.000817 | 3.127684 | 3.128492 | +0.000809 |
| 4 | 3.332868 | 3.334081 | +0.001212 | 3.097773 | 3.098909 | +0.001136 |
| 5 | 3.337735 | 3.338581 | +0.000846 | 3.098003 | 3.098770 | +0.000767 |

## 6. Statistiques appariées (n = 6, ddof = 1, Student bilatérale df = 5)

| banc | delta moyen | SE | t | p | gagnantes | relatif | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| wiki_ext | +0.000720 | 0.000127 | +5.68 | 0.0024 | 0/6 | +0.022 % | ecarte (degradation significative) |
| wiki_large | +0.000718 | 0.000133 | +5.40 | 0.0030 | 0/6 | +0.023 % | ecarte (degradation significative) |

Moyennes absolues : base384 wiki_ext 3.346672, wiki_large 3.113593 ; bras `nobias` wiki_ext 3.347392, wiki_large 3.114311.

## 7. Verdict retenu

**écarté (dégradation significative).**

Aucun des deux bancs n'atteint p < 0,05 avec au moins 5 graines gagnantes. Aucune deuxième passe n'est donc déclenchée pour cette piste ; le chiffre mesuré est reporté tel quel.
