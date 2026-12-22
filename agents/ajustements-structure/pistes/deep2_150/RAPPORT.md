# Piste `deep2_150` — profondeur contre largeur à paramètres égaux

## Idée
Garder le même budget de paramètres et de calculs que `base384` (un MLP
`48 → 384 → 48`), mais le dépenser en profondeur : deux couches cachées de
largeur 150 (`48 → 150 → 150 → 48`, GELU entre chaque), au lieu d'une seule
couche de 384. On teste la forme profondeur/largeur, pas la capacité.

## Formule
Pour l'état caché `h` (48 canaux) avant le pont :

```
x     = LayerNorm(h)
a     = GELU(W1 x)        W1 : 48 → 150
b     = GELU(W2 a)        W2 : 150 → 150
delta = W_out b           W_out : 150 → 48, poids × 0.5, biais 0
h'    = h + g ⊙ delta     g ∈ R^48 statique, initialisé à 0.1
```

Largeur 150 choisie pour égaliser les paramètres : `48·150 + 150·150 + 150·48`
= 36 900 multiplications contre 2·48·384 = 36 864 pour `base384`.

## Coût
| | `base384` (contrôle) | `deep2_150` | écart |
|---|---|---|---|
| paramètres du pont | 37 440 | 37 392 | **−48 (−0,13 %)** |
| paramètres totaux | 642 978 | 642 930 | −48 (−0,007 %) |
| MACs/jeton (pont) | 36 864 | 36 900 | **+36 (+0,10 %)** |

Coût quasi constant (moins de paramètres, +0,1 % de MACs). Aucun contrôle
élargi n'est nécessaire.

## Prédiction (avant mesure)
À budget égal, une couche cachée supplémentaire peut donner soit un petit gain
de composition, soit une optimisation plus difficile à 400 pas. Prédiction
incertaine, penchant neutre à légèrement négatif ; si l'écart est net et
négatif, la profondeur est un meilleur usage du budget que la largeur.

## Protocole
Contrôle apparié `base384` : mêmes socles `base_s{seed}.pt` (2800 pas, figés),
mêmes graines 0–5, mêmes lots 2801..3200, 400 pas, lr 3e-3, AdamW wd 0,01,
clip 1,0, batch 8, séquence 128, **1 thread**, garde mémoire 5,80 Gio
(pic RSS observé 0,53 GiB). Banc `bench/wiki_ext.csv` (232 phrases, 10 800
jetons) et `bench/wiki_large.csv` (116 phrases, 4 611 jetons). Script unique :
`src/run_struct.py`.

Le contrôle `base384` est reproduit au bit près par ce script (graine 0 :
3.37437512 / 3.13577277, identique au JSON publié de `freebuff/verification-sprint`) ;
les graines 1–5 du contrôle sont les JSON publiés (mêmes socles, lots, pas, lr).

## Résultats — 6 graines, deux bancs

Delta apparié = `deep2_150 − base384` (bpc, négatif = meilleur).

| graine | wiki_ext base | wiki_ext deep2 | delta ext | wiki_large base | wiki_large deep2 | delta large |
|---|---|---|---|---|---|---|
| 0 | 3,374375 | 3,379347 | +0,004972 | 3,135773 | 3,139368 | +0,003596 |
| 1 | 3,363819 | 3,364079 | +0,000260 | 3,139709 | 3,142139 | +0,002430 |
| 2 | 3,308107 | 3,309168 | +0,001062 | 3,082619 | 3,088116 | +0,005498 |
| 3 | 3,363129 | 3,367137 | +0,004007 | 3,127684 | 3,132525 | +0,004842 |
| 4 | 3,332868 | 3,338876 | +0,006007 | 3,097773 | 3,101720 | +0,003947 |
| 5 | 3,337735 | 3,341382 | +0,003647 | 3,098003 | 3,101775 | +0,003773 |
| **moyenne** | **3,346672** | **3,349998** | **+0,003326** | **3,113593** | **3,117607** | **+0,004014** |

| métrique | delta moyen | SE | gagnantes | t (df=5) | p bilatéral | effet relatif |
|---|---|---|---|---|---|---|
| `wiki_ext` | **+0,003326** | 0,000913 | **0/6** | +3,64 | **0,0148** | **+0,099 %** |
| `wiki_large` | **+0,004014** | 0,000433 | **0/6** | +9,26 | **0,0002** | **+0,129 %** |

## Verdict : **écarté**
- Dégradation nette et cohérente : 0/6 sur les deux bancs, p = 0,015 et
  p = 0,0002. Le signe positif veut dire bpc plus haut = moins bon.
- À budget égal, deux couches cachées de 150 sont clairement pires qu'une
  couche de 384 sur ce protocole (400 pas sur le pont, socle figé). La largeur
  unique est préférable ; ne pas réintroduire cette variante.
- Limite : protocole réduit (pont seul, 400 pas), n = 6 ; l'effet est ici assez
  grand et régulier pour être concluant malgré tout.

## Notes d'exécution
- 3 tâches concurrentes d'autres chantiers saturaient la machine (4 cœurs) :
  chaque run a pris 1 116–1 268 s de temps mural (dont ~1 116–1 228 s
  d'entraînement), au lieu de ~2–3 min seul. Protocole numérique respecté :
  400 pas, graines 0–5, 1 thread par processus, mêmes lots, garde 5,80 Gio
  jamais déclenchée. Le décalage ne vient que de la charge machine, pas du
  calcul (déterministe et apparié).
- Aucun poids commité ; sorties JSON dans `mesures/`.
