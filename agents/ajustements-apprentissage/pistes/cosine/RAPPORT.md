# Piste `cosine` — décroissance cosinus du lr (écartée)

## Idée
Réduire le pas d'apprentissage en fin de run plutôt que de garder un lr constant 3e-3.

## Formule
Avec `T = 400`, `lr_max = 3e-3`, échauffement linéaire `W = 20` pas, lr final = 10 % du lr crête :
- `t <= 20` : `lr(t) = lr_max * t / 20`
- `t > 20`  : `lr(t) = lr_max * (0.1 + 0.9 * 0.5 * (1 + cos(pi * (t - 20) / 380)))`

Seul le lr change. Mêmes graines, mêmes lots (`token_batch`, pas 2801..3200), mêmes 400 pas,
même AdamW (wd 0.01), même écrêtage (1.0), 1 thread, même modèle `base384` (605 538 p socle gelé
+ 37 440 p pont).

## Coût
0 paramètre ajouté, aucun calcul ajouté. 37 440 paramètres entraînables, comme le contrôle.

## Prédiction chiffrée (avant mesure)
Gain faible attendu : −0,001 à −0,004 bpc sur `wiki_ext` (plus bas = mieux).

## Résultats — 6 graines, 400 pas, delta = cosine − base384 (négatif = meilleur)

| graine | base384 wiki_ext | cosine wiki_ext | delta wiki_ext | base384 wiki_large | cosine wiki_large | delta wiki_large |
|---|---|---|---|---|---|---|
| 0 | 3,374375 | 3,381118 | +0,006743 | 3,135773 | 3,141209 | +0,005436 |
| 1 | 3,363819 | 3,369801 | +0,005982 | 3,139709 | 3,143694 | +0,003985 |
| 2 | 3,308107 | 3,311809 | +0,003702 | 3,082619 | 3,086987 | +0,004368 |
| 3 | 3,363129 | 3,365595 | +0,002466 | 3,127684 | 3,130878 | +0,003194 |
| 4 | 3,332868 | 3,338695 | +0,005827 | 3,097773 | 3,101373 | +0,003600 |
| 5 | 3,337735 | 3,343296 | +0,005561 | 3,098003 | 3,102872 | +0,004869 |

| banc | delta moyen | erreur-type | t (df=5) | p bilatéral | graines gagnantes | gain relatif |
|---|---|---|---|---|---|---|
| wiki_ext | **+0,005047** | 0,000661 | +7,64 | **0,0006** | **0/6** | +0,151 % (dégradation) |
| wiki_large | **+0,004242** | 0,000337 | +12,58 | **0,0001** | **0/6** | +0,136 % (dégradation) |

## Verdict
**Écarté.** La décroissance cosinus dégrade les deux bancs, 6 graines sur 6, de façon
significative. À 400 pas le modèle progresse encore : baisser le lr en fin de run coûte
environ +0,004 à +0,005 bpc. Ce n'est pas un ajustement à retenir pour ce budget.

## Reproduction
```bash
cd ajustements-apprentissage/agents/ajustements-apprentissage
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/mesurer.py --arms cosine --seeds 0,1,2,3,4,5 --workers 1
```
