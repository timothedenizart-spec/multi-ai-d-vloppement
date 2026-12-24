# Rapport — concept SURSAUT (calcul conditionnel par erreur de prédiction interne)

Branche : `freebuff/amelioration-concepts-calcul` (depuis `00272cb`).
Dossier : `agents/amelioration-concepts-calcul/`.
Concept d'origine : `CONCEPT_SURSAUT.md` (prédictions H1–H3 écrites avant mesure, reprises ici).

## 1. Protocole mesuré

- Socle `base_s{seed}.pt` (2800 pas) **gelé**, 605 538 p ; pont seul entraîné 400 pas, lots
  2801..3200, batch 8, séquence 128, lr 3e-3, AdamW wd 0,01, clip 1,0, 1 thread.
- Perte d'entraînement CE avec **lissage 0,05** (`ls005`, réglage par défaut v7) ; évaluation en
  **CE non lissée**. Le contrôle apparié `base384` (pont dense 48→384→48, 37 440 p, 642 978 p
  au total) est réentraîné avec le même lissage, mêmes graines, mêmes lots, mêmes pas, même lr.
- Bancs indépendants Wikipedia (SHA-256 vérifiés) : `wiki_ext` (232 phrases, 10 800 jetons) et
  `wiki_large` (116 phrases, 4 611 jetons). Δ = bras − contrôle, bpc plus bas = mieux ;
  SE = écart-type apparié(ddof=1)/√n ; p bilatéral Student df = n−1 ; graines gagnantes = Δ < 0.

Implémentation (`src/models.py`, classe `SursautBridge`) : pont dense `G` identique au contrôle,
prédicteur causal linéaire `P` 48→48 (2 352 p), `e_step` 48 p, porte `g2` 48 p init 0,1.
`e_t = h_t − P(h_{t−1})`, `s_t = ||e_t||₂/√48` ; top-25 % des jetons par séquence (détaché) ;
2e passe `G(h̃_t + e_step)` avec les mêmes poids `G`. Deux précisions d'implémentation :
1. la perte auto-supervisée est `λ_pred · moyenne(e²)` (moyenne par composante, `λ_pred = 0,1`),
   et non `λ_pred · moyenne(||e||²)` qui vaut ~250 à l'init et écrase la CE ; c'est la même
   quantité à un facteur `d = 48` près ;
2. `h_{t−1}` est détaché (le socle est gelé, donc sans effet sur le gradient du pont).

Coût mesuré (`mesures/couts.json`, avant entraînement) : pont 39 888 p (+2 448 p), total
645 426 p ; **50 688 MACs/jeton** (×1,0218 du v7), dont 36 864 pour `G` + 2 304 pour `P` +
9 216 pour la 2e passe sur 25 % des jetons.

## 2. Prédictions et résultat

| prédiction (écrite avant mesure) | seuil | observé (n = 3) | verdict |
|---|---|---|---|
| H1 : Δ(SURSAUT − base384) sur `wiki_ext` | ≤ −0,0010 en moyenne, ≥ 2/3 | **−0,000456** (2/3, p = 0,28) | **non atteinte** |
| H1 : `wiki_large` | ≈ −0,0010 | **−0,000255** (2/3, p = 0,52) | **non atteinte** |
| H2 : NLL des jetons sélectionnés ≥ +15 % vs non sélectionnés | ≥ +15 % (rejet si < 5 %) | **+14,3 % / +2,6 % / −2,5 %** (s0/s1/s2) | **non atteinte** (moyenne 4,8 %, une graine < 5 %) |
| H3 : `|g2|` final ≥ 0,05 | ≥ 0,05 | 0,158–0,204 (init 0,1) | **confirmée** (la porte s'amplifie) |

## 3. Résultats par graine

| graine | bras | wiki_ext (bpc) | wiki_large (bpc) | Δ ext vs base384 | Δ large vs base384 |
|---:|---|---:|---:|---:|---:|
| 0 | sursaut | 3,365681 | 3,128573 | −0,000807 | −0,000618 |
| 0 | **base384** | 3,366488 | 3,129191 | 0 | 0 |
| 1 | sursaut | 3,354861 | 3,133257 | −0,000725 | −0,000548 |
| 1 | **base384** | 3,355586 | 3,133805 | 0 | 0 |
| 2 | sursaut | 3,295586 | 3,073508 | **+0,000165** | **+0,000400** |
| 2 | **base384** | 3,295421 | 3,073108 | 0 | 0 |

## 4. Agrégats appariés (n = 3)

| comparaison | banc | Δ moyen | SE | t | p | gagnantes | contrôle | bras |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SURSAUT − base384 | wiki_ext | −0,000456 | 0,000311 | −1,46 | 0,2807 | 2/3 | 3,339165 | 3,338709 |
| SURSAUT − base384 | wiki_large | −0,000255 | 0,000328 | −0,78 | 0,5183 | 2/3 | 3,112035 | 3,111779 |

## 5. Diagnostic du signal de surprise (H2, évalué sur `wiki_ext` phrase par phrase)

| graine | NLL sélectionnés | NLL non sélectionnés | écart relatif | jetons sélectionnés |
|---:|---:|---:|---:|---:|
| 0 | 5,8342 | 5,1049 | +14,29 % | 2 696 / 10 800 (24,96 %) |
| 1 | 5,3707 | 5,2370 | +2,55 % | 2 696 / 10 800 (24,96 %) |
| 2 | 5,0806 | 5,2085 | −2,46 % | 2 696 / 10 800 (24,96 %) |

Le signal `||h_t − P(h_{t−1})||` ne sépare pas de façon fiable les jetons difficiles : il est
informatif sur s0, quasi nul sur s1, inversé sur s2. La porte `g2` reste active (le concept
H3 tient), mais la 2e passe ne cible pas les jetons les plus coûteux.

## 6. Verdict honnête

**Rejeté en l'état comme gain de qualité.** Sur 3 graines, l'écart moyen est très petit
(−0,00046 bpc sur `wiki_ext`, −0,00026 sur `wiki_large`), non significatif (p = 0,28 / 0,52),
avec une graine perdante sur les deux bancs (s2), sous le seuil H1 (−0,0010) et sous la
condition H2. Le mécanisme ne casse pas l'entraînement (la porte `|g2|` s'amplifie même de
0,1 à 0,16–0,20) et coûte peu (+2 448 p, ×1,022 MACs, ≈130 s par run de 400 pas, soit ~10 %
de temps en plus que `base384` dans la même salve), mais il n'apporte pas de gain mesurable ici.
Limites : 3 graines, 400 pas gelés, un seul seuil q = 25 %, un seul lr, un seul domaine.
Un test à q différent ou avec seuil appris n'est pas fait ; le concept n'est pas sauvé par
ces données.

## 7. Repro

```bash
cd agents/amelioration-concepts-calcul
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python src/run_all.py --phase controls --workers 2   # contrôle base384 (ls005) + fidélité
python src/run_all.py --phase concepts --workers 2   # sursaut, vital, nab graines 0..2
python src/aggregate.py --arm-dir mesures --arm-pattern "proto_sursaut_s{seed}.json" \
  --ctrl-dir mesures --ctrl-pattern "proto_base384_s{seed}.json" --seeds 0,1,2 \
  --out mesures/synthese_sursaut_vs_base384.json --comparison "sursaut - base384 (ls005)"
```
JSON : `mesures/proto_sursaut_s{0,1,2}.json`, `mesures/synthese_sursaut_vs_base384.json`.
