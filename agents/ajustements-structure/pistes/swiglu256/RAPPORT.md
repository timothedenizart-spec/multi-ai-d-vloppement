# Piste `swiglu256` — MLP à porte SwiGLU réduit, à coût égal

## Idée
Remplacer le MLP du pont `48 → 384 → 48` avec GELU par un MLP SwiGLU réduit
`48 → 256 → 48` : deux projections (porte et valeur) de largeur 256, produit
élément par élément `SiLU(W_g·x) ⊙ (W_v·x)`, puis projection de sortie 48.
La largeur est réduite de 384 à 256 pour garder exactement le même nombre de
multiplications de matrices et quasi le même nombre de paramètres. On teste
donc la forme de l'activation/porte, pas la capacité.

## Formule
Pour l'état caché `h` (48 canaux) avant le pont :

```
x       = LayerNorm(h)
u       = SiLU(W_g x) ⊙ (W_v x)          W_g, W_v : 48 → 256
delta   = W_out u                          W_out : 256 → 48, poids × 0.5, biais 0
h'      = h + g ⊙ delta                    g ∈ R^48 statique, initialisé à 0.1
```

## Coût
| | `base384` (contrôle) | `swiglu256` | écart |
|---|---|---|---|
| paramètres du pont | 37 440 | 37 568 | **+128 (+0,34 %)** |
| paramètres totaux | 642 978 | 643 106 | +128 (+0,02 %) |
| MACs/jeton (pont) | 36 864 | 36 864 | **0** |
| détail MACs | 2×48×384 | 3×48×256 | — |
| détail paramètres | 48×384+384 + 384×48+48 + LN 96 + porte 48 | 3×(48×256)+2×256+48 + LN 96 + porte 48 | — |

Coût quasi constant : mêmes MACs, +0,02 % de paramètres au total. Aucun
contrôle élargi n'est nécessaire.

## Prédiction (avant mesure)
La porte multiplicative de SwiGLU peut aider sur un MLP étroit, à coût égal.
Effet attendu petit et incertain : de −0,001 à −0,003 bpc, ou neutre. Risque
principal : à 400 pas seulement sur le pont, la dynamique d'init de deux
projections au lieu d'une peut dominer le petit effet de forme.

## Protocole
Contrôle apparié `base384` : mêmes socles `base_s{seed}.pt` (2800 pas, figés),
mêmes graines 0–5, mêmes lots 2801..3200, 400 pas, lr 3e-3, AdamW wd 0,01,
clip 1,0, batch 8, séquence 128, **1 thread**, garde mémoire 5,80 Gio
(pic RSS observé 0,52 GiB). Banc `bench/wiki_ext.csv` (232 phrases, 10 800
jetons) et `bench/wiki_large.csv` (116 phrases, 4 611 jetons), zéro recouvrement
avec train/val. Script unique : `src/run_struct.py`.

Contrôle de fidélité : mon `base384` graine 0, réentraîné par ce script sur le
même socle, donne `wiki_ext 3.37437512` et `wiki_large 3.13577277`, identique
aux 16 décimales au JSON du contrôle publié par `freebuff/verification-sprint`
(3.37437512107676 / 3.13577277285337). Les graines 1–5 du contrôle sont les JSON
publiés, mêmes socles/lots/pas/lr, réutilisés tels quels.

## Résultats — 6 graines, deux bancs

Delta apparié = `swiglu256 − base384` (bpc, négatif = meilleur).

| graine | wiki_ext base | wiki_ext swiglu | delta ext | wiki_large base | wiki_large swiglu | delta large |
|---|---|---|---|---|---|---|
| 0 | 3,374375 | 3,369637 | −0,004738 | 3,135773 | 3,128709 | −0,007063 |
| 1 | 3,363819 | 3,358165 | −0,005654 | 3,139709 | 3,131378 | −0,008330 |
| 2 | 3,308107 | 3,307749 | −0,000358 | 3,082619 | 3,084279 | +0,001660 |
| 3 | 3,363129 | 3,353405 | −0,009724 | 3,127684 | 3,117642 | −0,010042 |
| 4 | 3,332868 | 3,318564 | −0,014305 | 3,097773 | 3,086588 | −0,011185 |
| 5 | 3,337735 | 3,325788 | −0,011947 | 3,098003 | 3,083920 | −0,014083 |
| **moyenne** | **3,346672** | **3,338884** | **−0,007788** | **3,113593** | **3,105419** | **−0,008174** |

| métrique | delta moyen | SE | gagnantes | t (df=5) | p bilatéral | gain relatif |
|---|---|---|---|---|---|---|
| `wiki_ext` | **−0,007788** | 0,002102 | **6/6** | −3,70 | **0,0139** | **−0,233 %** |
| `wiki_large` | **−0,008174** | 0,002202 | **5/6** | −3,71 | **0,0138** | **−0,263 %** |

## Verdict : **retenu** (prometteur, à confirmer en protocole complet)
- Significatif sur les deux bancs (p < 0,05) avec 6/6 sur `wiki_ext` et 5/6 sur
  `wiki_large` ; seul le delta de la graine 2 sur `wiki_large` est opposé de
  +0,0017.
- Gain relatif **−0,23 %** (`wiki_ext`) et **−0,26 %** (`wiki_large`), environ
  20 fois plus grand que le bruit de routage des pistes rejetées, à coût égal
  (+128 p, mêmes MACs).
- Limites : protocole réduit 400 pas sur le pont seul (socle figé), n = 6,
  p non corrigés (2 métriques × 1 piste retenue ici ; un seuil Bonferroni à
  0,025 reste respecté). Bpc absolu Wikipédia ~3,1–3,3 : domaine différent des
  livres. À vérifier en protocole complet (socle dégelé / 600+800 pas) et sur
  d'autres graines avant intégration.

## Notes d'exécution
- Les 3 tâches concurrentes d'autres chantiers sur la même machine (4 cœurs)
  ont allongé chaque run : 1 204–1 242 s de temps machine mesuré (dont
  1 133–1 233 s d'entraînement, 15–28 s d'évaluation) au lieu de ~2–3 min seul.
  Le protocole numérique reste respecté : 400 pas, graines 0–5, 1 thread par
  processus, mêmes lots, garde 5,80 Gio non déclenchée, RSS max 0,52 GiB.
  Les comparaisons appariées restent valides car le calcul est déterministe et
  identique pour toutes les graines ; seul le temps mural est affecté.
- Aucun poids commité ; sorties JSON dans `mesures/`.
