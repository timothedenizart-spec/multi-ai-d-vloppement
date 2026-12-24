# Rapport — amélioration de NAB (coût, variantes moins chères, variantes plus fortes)

Branche : `freebuff/amelioration-concepts-calcul` (depuis `00272cb`).
Dossier : `agents/amelioration-concepts-calcul/`.
Concept d'origine : `CONCEPT_NAB.md` (NAB = pool de 512 neurones, top-128 actifs, adresses
apprises). Tous les coûts de ce rapport sont dans `mesures/couts.json`, calculés **avant**
les entraînements.

## 1. Protocole

Socle `base_s{seed}.pt` (2800 pas) gelé, 400 pas pont seul, lots 2801..3200, batch 8,
séquence 128, lr 3e-3, AdamW wd 0,01, clip 1,0, 1 thread. Entraînement CE **lissage 0,05**
(`ls005`, réglage par défaut v7), évaluation **CE non lissée**. Bancs indépendants Wikipedia :
`wiki_ext` (232 phrases, 10 800 jetons) et `wiki_large` (116 phrases, 4 611 jetons).
Contrôle apparié : `base384` (pont dense 48→384→48, 37 440 p, 642 978 p) **réentraîné** avec
le même lissage, mêmes graines, mêmes lots, mêmes pas, même lr (6 graines 0–5).
Contrôle de fidélité : notre `base384` sans lissage, graine 0, redonne exactement les valeurs
publiées de `invention-couche-calcul` (`wiki_ext` 3,374375 / `wiki_large` 3,135773 ; écart
0,0 sur les deux bancs, `mesures/proto_nols_base384_s0.json`).
Δ = bras − contrôle, bpc plus bas = mieux ; SE = écart-type apparié(ddof=1)/√n ; p bilatéral
Student df = n−1 ; graines gagnantes = Δ < 0.

## 2. D'où vient le coût ≈2× de NAB

NAB a **exactement le même nombre de MACs** que `base384` : 36 864 MACs linéaires/jeton
(routeur 48×512 = 24 576, entrée des 128 neurones actifs 128×48 = 6 144, sortie 128×48 = 6 144).
Le surcoût mesuré est un coût **temps/mémoire**, pas un coût MACs :
- `u.weight[idx]` et `v_weight[idx]` matérialisent `(B·L, k, d) = 1024 × 128 × 48 ≈ 6,29 M`
  valeurs (~25 Mo fp32) **par tenseur** et par pas, deux fois (entrée et sortie) ;
- le produit sélectionné est un `bmm` de petits vecteurs (k × d contre d × 1), limité par la
  bande mémoire et peu vectorisable, alors que le pont dense 48×384 est un GEMM BLAS ;
- le backward renvoie les gradients dans les 512 lignes des poids via un `index_select` /
  `scatter`, plus coûteux qu'un GEMM dense ;
- s'ajoute le `topk` sur 512 scores par jeton et la lecture aléatoire des poids.

Chrono de référence `invention-couche-calcul` (200 pas, socle `base_s0`, 1 thread) :
`base384` 272,7 ms/pas de moyenne (médiane 258,2), `dense771` 418,5 ms (médiane 396,3),
NAB 793,4 ms (pollué par charge externe ; **50 premiers pas, au calme : 531 ms contre 252 ms
pour `base384`**, soit ×2,11 ; médiane 524 contre 251 ms). Le coût « iso-MACs » n'est pas un
coût « iso-temps ». Le nouveau chrono dédié de ce dossier est dans `mesures/chrono_*.json`
et résumé au §6.

Conséquence : pour réduire le coût, il faut soit réduire le nombre de neurones actifs ou
partagés par jeton (moins de MACs de routeur/entrée), soit éviter le ramassage (`gather`) en
faisant un calcul dense masqué (plus de MACs mais de vrais GEMM), soit réduire les paramètres
stockés. C'est ce que font les variantes ci-dessous.

## 3. Variantes proposées et coûts chiffrés avant mesure

| bras | idée (axe) | params pont | params total | MACs pont/jeton | MACs total/jeton | ratio vs v7 | Δparams vs base384 |
|---|---|---:|---:|---:|---:|---:|---:|
| `base384` | contrôle | 37 440 | 642 978 | 36 864 | 634 819,5 | ×1,0000 | 0 |
| `nab` | NAB original 512/128 (gather) | 74 944 | 680 482 | 36 864 | 634 819,5 | ×1,0000 | +37 504 |
| `nab_mask` | même math NAB, **calcul dense masqué** (temps) | 74 944 | 680 482 | 73 728 | 671 683,5 | ×1,0581 | +37 504 |
| `nab_256_64` | **largeur** ÷2 : pool 256, top-64 | 37 568 | 643 106 | 18 432 | 616 387,5 | ×0,9710 | +128 |
| `nab_384_96` | **largeur** ×0,75 (chiffré, non mesuré) | 56 256 | 661 794 | 27 648 | 625 603,5 | ×0,9855 | +18 816 |
| `nab_tied` | **partage** : routeur = poids d'entrée `u` | 49 856 | 655 394 | 30 720 | 628 675,5 | ×0,9903 | +12 416 |
| `nab_block` | **arrondi** : 16 blocs de 32, top-4 blocs | 50 640 | 656 178 | 13 056 | 611 011,5 | ×0,9625 | +13 200 |
| `nab_hybrid` | **fusion** : dense 384 + NAB(256,64) résiduel | 75 008 | 680 546 | 55 296 | 653 251,5 | ×1,0290 | +37 568 |
| `nab_late` | **position** : NAB après CTM+raffineur | 74 944 | 680 482 | 36 864 | 634 819,5 | ×1,0000 | +37 504 |
| `nab_512_256` | **plus fort** : même pool 512, top-256 actifs | 74 944 | 680 482 | 49 152 | 647 107,5 | ×1,0194 | +37 504 |
| `nab_wide` | **plus fort** : pool 1024, top-128 (chiffré, non mesuré) | 149 696 | 755 234 | 61 440 | 659 395,5 | ×1,0387 | +112 256 |
| `vital` | NAB + **fatigue** (β, trace U) — voir `RAPPORT_VITAL.md` | 74 945 | 680 483 | 36 864 | 634 819,5 | ×1,0000 | +37 505 |
| `sursaut` | pont dense + 2e passe conditionnelle — voir `RAPPORT_SURSAUT.md` | 39 888 | 645 426 | 50 688 | 648 643,5 | ×1,0218 | +2 448 |

Notes : `nab_mask` fait plus de MACs (3 GEMM de 48×512) mais aucun `gather` de `(BT,k,d)` ;
`nab_tied` supprime le routeur séparé (les scores sont les préactivations `u_j·z`) et n'a plus
qu'un seul `gather` (sortie) ; `nab_block` remplace le routeur 48→512 par 48→16 (768 MACs) et
ramasse 4 blocs contigus de 32 neurones ; `nab_late` garde le même coût et ne change que la
position du pont dans le forward.

Prédictions écrites avant le criblage :
- P1 `nab_mask` : qualité ≈ NAB (même fonction mathématique à l'arrondi flottant près), temps
  mural plus faible (moins de bande mémoire) ;
- P2 `nab_256_64` / `nab_block` : moins de params/MACs, gain attendu plus faible que NAB
  (capacité de routage réduite) ;
- P3 `nab_tied` : paramètres et MACs en dessous de `base384`, qualité attendue proche de NAB
  (adresses = directions d'entrée) ;
- P4 `nab_hybrid` / `nab_late` / `nab_512_256` : plus forts ou égaux à NAB, coût ≥ NAB.

## 4. Criblage à 2 graines (0–1)

Tableau complet par graine : `mesures/RESUME.md` §« Criblage des variantes NAB ».
Agrégats appariés (n = 2, indicatifs) :

| bras | vs base384 `wiki_ext` Δ (SE ; gagnantes ; p) | vs base384 `wiki_large` Δ (SE ; p) | vs nab `wiki_ext` Δ (p) | vs nab `wiki_large` Δ (p) | temps total d'un run (même salve) |
|---|---|---|---|---|---:|
| `nab` (réf.) | −0,001193 (0,000052 ; 2/2 ; 0,011) | −0,006581 (0,000258 ; 0,024) | — | — | 171 s |
| `nab_mask` | −0,000749 (0,000532 ; 2/2 ; 0,39) | −0,006313 (0,000006 ; 2/2 ; 0,0006) | +0,000445 (0,52) | +0,000268 (0,48) | **130 s** |
| `nab_256_64` | −0,000189 (0,003734 ; 1/2 ; 0,97) | −0,004730 (0,003369 ; 2/2 ; 0,39) | +0,001005 (0,83) | +0,001851 (0,70) | 143 s |
| `nab_tied` | **−0,005442** (0,001653 ; 2/2 ; 0,19) | **−0,006360** (0,001085 ; 2/2 ; 0,11) | **−0,004248** (0,23) | +0,000221 (0,83) | 144 s |
| `nab_block` | −0,000186 (0,001820 ; 1/2 ; 0,94) | −0,001980 (0,001169 ; 2/2 ; 0,34) | +0,001008 (0,67) | +0,004600 (0,19) | 151 s |
| `nab_hybrid` | −0,002319 (0,001561 ; 2/2 ; 0,38) | −0,003779 (0,001627 ; 2/2 ; 0,26) | −0,001125 (0,59) | +0,002801 (0,38) | 147 s |
| `nab_late` | −0,002393 (0,001588 ; 2/2 ; 0,37) | −0,004903 (0,001068 ; 2/2 ; 0,14) | −0,001199 (0,58) | +0,001678 (0,29) | 147 s |
| `nab_512_256` | −0,003511 (0,001100 ; 2/2 ; 0,19) | −0,007188 (0,000313 ; 2/2 ; 0,028) | −0,002318 (0,27) | −0,000607 (0,06) | 224 s |

Lecture du criblage :
- **`nab_mask`** reproduit NAB à ~0,0004 bpc près (même fonction, différences d'arrondi) et
  tourne **~24 % plus vite** que NAB dans la même salve (130 s contre 171 s pour 400 pas + éval).
  C'est une optimisation de temps, pas un nouveau gain ; elle coûte 2× plus de MACs (×1,058 v7).
- **`nab_tied`** est la seule variante moins chère qui garde le gain : 49 856 p (−25 088 p vs
  NAB), 30 720 MACs/jeton (**−17 % sous `base384`**), et, sur 2 graines, un gain au moins aussi
  grand que NAB sur `wiki_ext` (−0,00544 contre −0,00119) et égal sur `wiki_large`. Passée en
  confirmation 6 graines (§5).
- **`nab_256_64`** divise params et MACs du pont par 2 (37 568 p, 18 432 MACs, total ×0,971)
  mais perd presque tout le gain sur `wiki_ext` (−0,00019, 1/2) ; non retenu.
- **`nab_block`** (routage arrondi en blocs) divise les MACs du routeur par 32 (13 056 MACs
  au total, ×0,963 v7) mais le gain devient quasi nul (−0,00019 ext, −0,00198 large) : le
  routage fin au neurone porte l'essentiel de l'effet ; non retenu.
- **`nab_hybrid`** (fusion avec le pont dense) et **`nab_late`** (position après
  CTM+raffineur) ne battent pas NAB, en particulier sur `wiki_large` (+0,0028 et +0,0017 bpc
  contre NAB) ; `nab_hybrid` coûte en plus +8,7 % de MACs ; non retenus.
- **`nab_512_256`** (plus fort, top-256 actifs) est le seul plus fort qui tienne sur 2 graines ;
  passé en confirmation 6 graines.

## 5. Confirmation 6 graines (0–5) contre `base384` et contre NAB

| bras | params pont / total | MACs pont/jeton | vs base384 `wiki_ext` Δ (SE ; gagnantes ; p) | vs base384 `wiki_large` Δ (SE ; p) | vs NAB `wiki_ext` Δ (gagnantes ; p) | vs NAB `wiki_large` Δ (p) |
|---|---|---:|---|---|---|---|
| `base384` | 37 440 / 642 978 | 36 864 | — | — | — | — |
| **`nab`** | 74 944 / 680 482 | 36 864 | −0,007539 (0,002849 ; 6/6 ; **0,0456**) | −0,009042 (0,002372 ; **0,0125**) | — | — |
| **`vital`** | 74 945 / 680 483 | 36 864 | **−0,007727** (0,002513 ; 6/6 ; **0,0276**) | **−0,009766** (0,002181 ; **0,0065**) | −0,000188 (4/6 ; 0,82) | −0,000724 (0,35) |
| **`nab_tied`** | 49 856 / 655 394 | 30 720 | −0,007860 (0,003379 ; 5/6 ; **0,0675**) | −0,007986 (0,002702 ; 5/6 ; **0,0317**) | −0,000321 (4/6 ; 0,91) | +0,001055 (0,71) |
| **`nab_512_256`** | 74 944 / 680 482 | 49 152 | **−0,007848** (0,002474 ; 6/6 ; **0,0248**) | **−0,009190** (0,002231 ; 6/6 ; **0,0092**) | −0,000309 (5/6 ; 0,84) | −0,000148 (0,88) |

Deltas par graine (contre `base384`), `wiki_ext` / `wiki_large` :
- `nab` : −0,001141/−0,006839 ; −0,001246/−0,006323 ; −0,001290/−0,000846 ;
  −0,012312/−0,009261 ; −0,015230/−0,013735 ; −0,014014/−0,017246 (6/6 sur les deux bancs).
- `vital` : voir `RAPPORT_VITAL.md` §3 (6/6 sur les deux bancs).
- `nab_tied` : −0,003789/−0,007445 ; −0,007095/−0,005275 ; **+0,001418/+0,000768** ;
  −0,016763/−0,015746 ; −0,019020/−0,015836 ; −0,001911/−0,004384 (5/6 ; seule s2 perd).
- `nab_512_256` : −0,002411/−0,007501 ; −0,004612/−0,006874 ; −0,001510/−0,001024 ;
  −0,013732/−0,012682 ; −0,008726/−0,010027 ; −0,016095/−0,017032 (6/6 sur les deux bancs).

## 6. Application de la règle de rétention (p < 0,05 et ≥ 5/6 graines, sur les deux bancs)

**Contre le contrôle apparié `base384`** :
- `nab` : **passe** (6/6, p = 0,0456 / 0,0125). Avec le lissage 0,05, NAB devient significatif
  sur les deux bancs à 6 graines (l'ancien résultat sans lissage était p = 0,101 sur `wiki_ext`).
- `vital` : **passe** (6/6, p = 0,0276 / 0,0065).
- `nab_512_256` : **passe** (6/6, p = 0,0248 / 0,0092).
- `nab_tied` : **échoue de peu** sur `wiki_ext` (5/6 mais p = 0,0675 > 0,05), passe sur
  `wiki_large` (p = 0,0317). Non retenu par la règle stricte, bien que moins cher.
- `nab_mask`, `nab_256_64`, `nab_block`, `nab_hybrid`, `nab_late` : non retenus (gain absent,
  plus faible ou égal à NAB sans avantage de coût).

**Contre NAB lui-même (est-ce une amélioration de NAB ?)** :
- **aucune variante ne gagne avec p < 0,05 sur les deux bancs**. `vital` (−0,00019 / −0,00072,
  p = 0,82 / 0,35), `nab_tied` (−0,00032 / +0,00106, p = 0,91 / 0,71) et `nab_512_256`
  (−0,00031 / −0,00015, p = 0,84 / 0,88) sont **statistiquement indiscernables de NAB** une
  fois   6 graines mesurées. `nab_512_256` coûte en plus +33 % de MACs de pont et ×1,30 de temps par
  pas (chrono : 525,1 ms contre 403,0 pour NAB) ; `vital` coûte 1 paramètre, ~1 500 opérations
  scalaires par jeton et ×1,02 de temps par pas (411,5 ms), et son gain propre (fatigue) n'est
  pas démontré ; `nab_tied` est le seul qui soit réellement moins cher (−33 % de params de pont,
  −17 % de MACs du pont, chrono 341,3 ms soit ×0,85 de NAB et ×1,19 de `base384`) à qualité
  statistiquement égale.

**Verdict honnête** : la règle stricte contre `base384` retient NAB (déjà), VITAL et
`nab_512_256` ; mais **aucune variante n'améliore NAB de façon démontrée**. Le meilleur
résultat moyen est `vital` (même coût en MACs que `base384`, +1 paramètre vs NAB, meilleur
bpc moyen), mais son avantage sur NAB est dans le bruit. Le meilleur compromis coût/qualité
est `nab_tied` (moins de params et de MACs que `base384`, qualité statistiquement égale à NAB),
qui échoue de peu au seuil p < 0,05 sur `wiki_ext`. `nab_mask` est la version la plus rapide
de NAB à qualité égale (mais 2× plus de MACs que NAB).

## 7. Chiffrage du meilleur résultat (`vital`, 6 graines 0–5)

| grandeur | valeur |
|---|---|
| params pont / total | 74 945 / 680 483 (dont socle gelé 605 538) |
| MACs linéaires pont / jeton | 36 864 (identique à `base384` et NAB) + ~1 500 op. scalaires (log/EMA) |
| MACs total / jeton | 634 819,5, ratio ×1,0000 du v7 |
| bpc `wiki_ext` (moyenne 6 graines) | 3,330488 (contrôle 3,338215, Δ −0,007727 ; 6/6 ; p = 0,0276) |
| bpc `wiki_large` (moyenne 6 graines) | 3,097591 (contrôle 3,107357, Δ −0,009766 ; 6/6 ; p = 0,0065) |
| pic mémoire RSS | ≈0,60 GiB (garde 5,80 Go) |
| temps par run 400 pas + éval | 176–201 s sur machine partagée (1 thread) |
| temps par pas (chrono 200 pas) | 411,5 ms de moyenne (médiane 406,6 ; p90 448,9) |
| ratio temps vs base384 / vs NAB | ×1,43 / ×1,02 (`base384` 286,9 ms ; NAB 403,0 ms) |

Le détail du coût temps comparé (`base384`, `nab`, `nab_mask`, `nab_tied`, `vital`,
`nab_512_256`) est dans `mesures/chrono_*.json` et `RAPPORT.md` §3 : `nab_mask` 306,5 ms
(×1,07 de base), `nab_tied` 341,3 ms (×1,19), `nab_512_256` 525,1 ms (×1,83).

## 8. Repro

```bash
cd agents/amelioration-concepts-calcul
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python src/couts.py
python src/run_all.py --phase controls --workers 2
python src/run_all.py --phase screen --workers 2
python src/run_all.py --phase final --workers 2
python src/run_all.py --phase nab6 --workers 2
python src/run_all.py --phase chrono
python src/resume.py
```
