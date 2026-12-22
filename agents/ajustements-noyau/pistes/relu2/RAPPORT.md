# Piste `relu2` — Activation ReLU au carre a la place de GELU

**Verdict : retenu (prometteur, répliqué sur graines 6..9).**

## 1. Idée

Remplacer l'activation lisse GELU par une ReLU suivie d'un carre (ReLU^2), utilisee dans certains petits MLP pour sa parcimonie et son cout reduit (pas d'exp ni d'erf). Aucun parametre ne change.

## 2. Formule

```
Base:  act(x) = GELU(x) = 0,5 * x * (1 + erf(x / sqrt(2)))
relu2: act(x) = max(0, x)^2
```

## 3. Coût (chiffré d'avance)

params pont 37 440 (0) ; total 642 978 (0) ; MACs/jeton total 634 819,5 -> 635 203,5 (+384 multiplications par jeton, +0,060 %). Cout << +10 %.

- Code : `src/mesurer.py (bras relu2, _act)`.

## 4. Prédiction (écrite avant les résultats)

Neutre. ReLU^2 est souvent competitif a petite echelle ; attendu |delta| < 0,002 bpc, avec un leger risque de degradation si la queue negative de GELU compte pour ce bloc.

## 5. Tableau des 6 graines (bpc, plus bas = mieux)

Contrôle `base384` = mêmes graines, mêmes lots (2801..3200), 400 pas, même lr 3e-3, 1 thread. Delta = bras − base384 (négatif = le bras est meilleur).

| graine | wiki_ext base | wiki_ext bras | delta ext | wiki_large base | wiki_large bras | delta large |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.374375 | 3.373017 | -0.001358 | 3.135773 | 3.132010 | -0.003763 |
| 1 | 3.363819 | 3.357540 | -0.006279 | 3.139709 | 3.134036 | -0.005673 |
| 2 | 3.308107 | 3.310781 | +0.002674 | 3.082619 | 3.082927 | +0.000309 |
| 3 | 3.363129 | 3.353415 | -0.009714 | 3.127684 | 3.120833 | -0.006851 |
| 4 | 3.332868 | 3.328164 | -0.004704 | 3.097773 | 3.092520 | -0.005253 |
| 5 | 3.337735 | 3.329526 | -0.008209 | 3.098003 | 3.090321 | -0.007682 |

## 6. Statistiques appariées (n = 6, ddof = 1, Student bilatérale df = 5)

| banc | delta moyen | SE | t | p | gagnantes | relatif | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| wiki_ext | -0.004598 | 0.001875 | -2.45 | 0.0577 | 5/6 | -0.137 % | incertain (tendance favorable non significative) |
| wiki_large | -0.004819 | 0.001164 | -4.14 | 0.0090 | 5/6 | -0.155 % | prometteur (replication requise) |

## 6 bis. Deuxième vérification indépendante (graines 6..9, nouveau contrôle base384)

| graine | wiki_ext base | wiki_ext bras | delta ext | wiki_large base | wiki_large bras | delta large |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 3.363390 | 3.358970 | -0.004419 | 3.113625 | 3.108257 | -0.005368 |
| 7 | 3.333110 | 3.326366 | -0.006744 | 3.110887 | 3.105081 | -0.005806 |
| 8 | 3.326127 | 3.324073 | -0.002053 | 3.099529 | 3.096433 | -0.003096 |
| 9 | 3.352572 | 3.344665 | -0.007908 | 3.119668 | 3.110884 | -0.008785 |

| banc | delta moyen | SE | t | p | gagnantes | relatif |
|---|---:|---:|---:|---:|---:|---:|
| wiki_ext | -0.005281 | 0.001297 | -4.07 | 0.0268 | 4/4 | -0.158 % |
| wiki_large | -0.005763 | 0.001169 | -4.93 | 0.0160 | 4/4 | -0.185 % |


Moyennes absolues : base384 wiki_ext 3.346672, wiki_large 3.113593 ; bras `relu2` wiki_ext 3.342074, wiki_large 3.108774.

## 7. Verdict retenu

**retenu (prometteur, répliqué sur graines 6..9).**

Cette piste remplit le critère de promotion (p < 0,05 et 5/6 ou 6/6 sur un banc) ; elle a donc été vérifiée une deuxième fois sur les deux bancs avec 4 nouvelles graines (6..9) et un nouveau contrôle base384 sur ces mêmes graines. Voir le tableau 6 bis et le verdict ci-dessus.
