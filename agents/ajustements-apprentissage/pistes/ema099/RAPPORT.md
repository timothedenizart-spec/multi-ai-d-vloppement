# Piste `ema099` — moyenne exponentielle des poids du pont (écartée)

## Idée
Évaluer une moyenne glissante exponentielle des poids du pont, au lieu des poids du dernier pas.

## Formule
Après l'initialisation, `m_0 = θ_0`. Après chaque pas `t = 1..400` :
`m_t = 0.99 * m_{t-1} + 0.01 * θ_t` (sur les 37 440 paramètres entraînables du pont).
Les logits sont calculés avec les poids bruts `θ_t` pendant l'entraînement ; seules les poids
`m_400` sont évalués au verdict (les poids bruts sont aussi enregistrés dans `eval_raw`).

## Coût
0 paramètre entraînable ajouté. 37 440 valeurs de buffer (poids miroir, non entraînées) ;
mise à jour en place du miroir, coût négligeable devant le pas.

## Prédiction chiffrée (avant mesure)
Gain faible attendu : −0,001 à −0,003 bpc sur `wiki_ext`.

## Résultats — 6 graines, 400 pas, delta = ema099 − base384 (négatif = meilleur)

| graine | base384 wiki_ext | ema099 wiki_ext | delta wiki_ext | base384 wiki_large | ema099 wiki_large | delta wiki_large |
|---|---|---|---|---|---|---|
| 0 | 3,374375 | 3,379322 | +0,004947 | 3,135773 | 3,138759 | +0,002986 |
| 1 | 3,363819 | 3,369914 | +0,006095 | 3,139709 | 3,144235 | +0,004526 |
| 2 | 3,308107 | 3,310414 | +0,002307 | 3,082619 | 3,085196 | +0,002577 |
| 3 | 3,363129 | 3,364699 | +0,001570 | 3,127684 | 3,130229 | +0,002545 |
| 4 | 3,332868 | 3,338627 | +0,005759 | 3,097773 | 3,100605 | +0,002832 |
| 5 | 3,337735 | 3,342270 | +0,004535 | 3,098003 | 3,101391 | +0,003388 |

| banc | delta moyen | erreur-type | t (df=5) | p bilatéral | graines gagnantes | gain relatif |
|---|---|---|---|---|---|---|
| wiki_ext | **+0,004202** | 0,000757 | +5,55 | **0,0026** | **0/6** | +0,126 % (dégradation) |
| wiki_large | **+0,003143** | 0,000304 | +10,34 | **0,0001** | **0/6** | +0,101 % (dégradation) |

## Verdict
**Écarté.** La moyenne exponentielle dégrade les deux bancs, 6 graines sur 6, de façon
significative. Sur une trajectoire encore descendante, la moyenne retarde les poids d'environ
100 pas et perd le progrès récent. Avec une décroissance 0.99, la fenêtre effective est trop
longue pour 400 pas ; une décroissance plus courte n'a pas été testée.

## Reproduction
```bash
cd ajustements-apprentissage/agents/ajustements-apprentissage
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/mesurer.py --arms ema099 --seeds 0,1,2,3,4,5 --workers 1
```
