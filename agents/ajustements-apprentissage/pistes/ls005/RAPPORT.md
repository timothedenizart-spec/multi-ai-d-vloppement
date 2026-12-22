# Piste `ls005` — lissage des étiquettes 0,05 (retenue)

## Idée
Remplacer la cible « un chaud » de l'entropie croisée par une cible lissée uniformément
sur le vocabulaire de 1024 jetons.

## Formule
Dans `F.cross_entropy(logits, y, label_smoothing=0.05)` :
`q_c = (1 − ε)·1[c = y] + ε/K`, avec `ε = 0,05`, `K = 1024`.
Même lr 3e-3, mêmes lots (`token_batch`, pas 2801..3200, batch 8, seq 128), mêmes 400 pas,
même AdamW (wd 0.01), même écrêtage (1.0), 1 thread, même modèle `base384` (605 538 p socle
gelé + 37 440 p pont). Seule la perte change.

## Coût
0 paramètre ajouté, aucun changement de forme du réseau. Coût de calcul négligeable.

## Prédiction chiffrée (avant mesure)
Proche de zéro : ±0,0005 bpc sur `wiki_ext` (le modèle est peu entraîné, donc peu de
surconfiance à corriger).

## Résultats — 6 graines principales (0..5), 400 pas, delta = ls005 − base384

| graine | base384 wiki_ext | ls005 wiki_ext | delta wiki_ext | base384 wiki_large | ls005 wiki_large | delta wiki_large |
|---|---|---|---|---|---|---|
| 0 | 3,374375 | 3,366488 | −0,007887 | 3,135773 | 3,129191 | −0,006582 |
| 1 | 3,363819 | 3,355586 | −0,008233 | 3,139709 | 3,133805 | −0,005904 |
| 2 | 3,308107 | 3,295421 | −0,012686 | 3,082619 | 3,073108 | −0,009511 |
| 3 | 3,363129 | 3,356604 | −0,006525 | 3,127684 | 3,122120 | −0,005564 |
| 4 | 3,332868 | 3,327773 | −0,005095 | 3,097773 | 3,094490 | −0,003283 |
| 5 | 3,337735 | 3,327420 | −0,010315 | 3,098003 | 3,091428 | −0,006575 |

| banc | delta moyen | erreur-type | t (df=5) | p bilatéral | graines gagnantes | gain relatif |
|---|---|---|---|---|---|---|
| wiki_ext | **−0,008457** | 0,001107 | −7,64 | **0,0006** | **6/6** | **−0,253 %** |
| wiki_large | **−0,006236** | 0,000821 | −7,59 | **0,0006** | **6/6** | **−0,200 %** |

## Deuxième vérification — nouvelles graines 6..9, contrôle apparié

| graine | base384 wiki_ext | ls005 wiki_ext | delta wiki_ext | base384 wiki_large | ls005 wiki_large | delta wiki_large |
|---|---|---|---|---|---|---|
| 6 | 3,363390 | 3,356454 | −0,006936 | 3,113625 | 3,107605 | −0,006020 |
| 7 | 3,333110 | 3,326489 | −0,006621 | 3,110887 | 3,104999 | −0,005888 |
| 8 | 3,326127 | 3,315721 | −0,010406 | 3,099529 | 3,088622 | −0,010907 |
| 9 | 3,352572 | 3,343090 | −0,009482 | 3,119668 | 3,112977 | −0,006691 |

| banc | delta moyen | erreur-type | t (df=3) | p bilatéral | graines gagnantes | gain relatif |
|---|---|---|---|---|---|---|
| wiki_ext | **−0,008361** | 0,000935 | −8,94 | **0,0030** | **4/4** | **−0,250 %** |
| wiki_large | **−0,007377** | 0,001190 | −6,20 | **0,0085** | **4/4** | **−0,237 %** |

Réunion des 10 graines (0..9) :
- `wiki_ext` : delta **−0,008419**, SE 0,000725, p < 0,0001, **10/10**, −0,252 % relatif.
- `wiki_large` : delta **−0,006692**, SE 0,000670, p < 0,0001, **10/10**, −0,215 % relatif.

## Contrôle « pas juste un lr plus fort déguisé » — lr voisins ±10 %

| bras | lr | delta moyen wiki_ext | SE | p | gagnantes | delta moyen wiki_large | SE | p | gagnantes |
|---|---|---|---|---|---|---|---|---|---|
| `lr270` | 2,7e-3 (−10 %) | **+0,000564** | 0,000131 | 0,0077 | 1/6 | **+0,000476** | 0,000125 | 0,0127 | 1/6 |
| `base384` | 3,0e-3 | — | — | — | — | — | — | — | — |
| `lr330` | 3,3e-3 (+10 %) | **−0,000495** | 0,000124 | 0,0105 | 5/6 | **−0,000400** | 0,000132 | 0,0291 | 5/6 |
| `ls005` (lr 3,0e-3) | 3,0e-3 | **−0,008419** | 0,000725 | < 0,0001 | 10/10 | **−0,006692** | 0,000670 | < 0,0001 | 10/10 |

Détail par graine des lr voisins (graines 0..5, wiki_ext / wiki_large) :

| graine | base384 | lr270 | lr330 |
|---|---|---|---|
| 0 | 3,374375 / 3,135773 | 3,374869 / 3,136112 | 3,373924 / 3,135478 |
| 1 | 3,363819 / 3,139709 | 3,364521 / 3,140548 | 3,363160 / 3,138906 |
| 2 | 3,308107 / 3,082619 | 3,308107 / 3,082584 | 3,308129 / 3,082738 |
| 3 | 3,363129 / 3,127684 | 3,363750 / 3,128105 | 3,362620 / 3,127407 |
| 4 | 3,332868 / 3,097773 | 3,333846 / 3,098421 | 3,331965 / 3,097149 |
| 5 | 3,337735 / 3,098003 | 3,338327 / 3,098645 | 3,337266 / 3,097480 |

Le lr voisin +10 % donne un gain de −0,000495 bpc sur `wiki_ext` et −0,000400 sur
`wiki_large` (soit −0,015 % / −0,013 % relatif). Le lr −10 % dégrade. Le gain de `ls005` à
lr 3e-3 identique est ~17 fois plus grand sur `wiki_ext` et ~17 fois plus grand sur
`wiki_large`, avec 10/10 graines gagnantes. **`ls005` n'est donc pas un lr plus fort
déguisé.**

## Verdict
**Retenu.** Le gain tient sur les 6 graines principales (6/6, p = 0,0006 sur les deux
bancs), sur la réplication sur 4 nouvelles graines 6..9 (4/4, p = 0,0030 / 0,0085), et
après contrôle aux lr voisins ±10 %. Gain chiffré : **−0,252 % relatif sur
`wiki_ext`** et **−0,215 % relatif sur `wiki_large`** (10 graines, −0,0084 et −0,0067 bpc).
L'ampleur reste petite en bpc absolu (moins de 0,01 bpc) mais elle est systématique,
reproductible et non expliquée par le lr. Limite : un seul banc (Wikipédia) et 400 pas
gelés ; à confirmer sur d'autres lots, d'autres budgets et socle dégelé.

## Reproduction
```bash
cd ajustements-apprentissage/agents/ajustements-apprentissage
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/mesurer.py --arms base384,ls005 --seeds 0,1,2,3,4,5,6,7,8,9 --workers 4
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/mesurer.py --arms lr270,lr330 --seeds 0,1,2,3,4,5 --workers 4
```
