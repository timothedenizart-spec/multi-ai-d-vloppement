# Piste `rmsnorm` — Normalisation racine-moyenne-carree (RMSNorm) a la place de LayerNorm

**Verdict : écarté (effet nul ou défavorable, non significatif).**

## 1. Idée

Retirer le centrage (soustraction de la moyenne) de la normalisation d'entree du bloc, et garder seulement la normalisation par la racine de la moyenne des carres, avec un gain appris par canal et sans biais. C'est le type de normalisation le plus courant dans les blocs modernes (LLaMA, Gemma).

## 2. Formule

```
LayerNorm: y = (x - mean(x)) / sqrt(var(x) + 1e-5) * g + b  (96 p)
RMSNorm:   y = x / sqrt(mean(x^2) + 1e-5) * g            (48 p)
```

## 3. Coût (chiffré d'avance)

params pont 37 392 (-48 p, -0,13 %) ; total 642 930 (-0,0075 %) ; MACs/jeton total 634 819,5 -> ~634 723,5 (environ -96 operations, -0,015 %). Cout << +10 %.

- Code : `src/mesurer.py (classe RMSNorm, bras rmsnorm)`.

## 4. Prédiction (écrite avant les résultats)

Neutre a tres legerement meilleur. Le centrage coute peu et les activations du socle sont proches de zero apres la normale ; attendu |delta| < 0,002 bpc. Economie de 48 parametres.

## 5. Tableau des 6 graines (bpc, plus bas = mieux)

Contrôle `base384` = mêmes graines, mêmes lots (2801..3200), 400 pas, même lr 3e-3, 1 thread. Delta = bras − base384 (négatif = le bras est meilleur).

| graine | wiki_ext base | wiki_ext bras | delta ext | wiki_large base | wiki_large bras | delta large |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.374375 | 3.374139 | -0.000236 | 3.135773 | 3.135836 | +0.000064 |
| 1 | 3.363819 | 3.364198 | +0.000379 | 3.139709 | 3.141059 | +0.001351 |
| 2 | 3.308107 | 3.307073 | -0.001033 | 3.082619 | 3.082302 | -0.000316 |
| 3 | 3.363129 | 3.363990 | +0.000861 | 3.127684 | 3.128416 | +0.000733 |
| 4 | 3.332868 | 3.334523 | +0.001654 | 3.097773 | 3.099458 | +0.001685 |
| 5 | 3.337735 | 3.338150 | +0.000415 | 3.098003 | 3.098375 | +0.000372 |

## 6. Statistiques appariées (n = 6, ddof = 1, Student bilatérale df = 5)

| banc | delta moyen | SE | t | p | gagnantes | relatif | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| wiki_ext | +0.000340 | 0.000375 | +0.91 | 0.4062 | 2/6 | +0.010 % | ecarte (aucun gain ; tendance defavorable non significative) |
| wiki_large | +0.000648 | 0.000312 | +2.08 | 0.0926 | 1/6 | +0.021 % | ecarte (aucun gain ; tendance defavorable non significative) |

Moyennes absolues : base384 wiki_ext 3.346672, wiki_large 3.113593 ; bras `rmsnorm` wiki_ext 3.347012, wiki_large 3.114241.

## 7. Verdict retenu

**écarté (effet nul ou défavorable, non significatif).**

Aucun des deux bancs n'atteint p < 0,05 avec au moins 5 graines gagnantes. Aucune deuxième passe n'est donc déclenchée pour cette piste ; le chiffre mesuré est reporté tel quel.
