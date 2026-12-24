# Rapport — amélioration des concepts de calcul (SURSAUT, VITAL, NAB)

Branche : `freebuff/amelioration-concepts-calcul`, créée depuis `00272cb`
(`freebuff/invention-couche-calcul`). Dossier : `agents/amelioration-concepts-calcul/`.
Machine : DESKTOP-K9A2S55, 1 thread par run (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONHASHSEED=0`), torch 2.15.0+cpu, garde mémoire 5,80 Go (pic maximal observé ≈0,77 GiB),
garde interne 5 min par run (tous les runs terminés sous 300 s). Machine partagée : des
processus d'autres agents ont tourné pendant une partie des runs ; chaque run a vérifié la
charge avant de démarrer, aucun processus externe n'a été arrêté ni modifié, et les temps
muraux sont à lire comme des mesures sous charge (voir §3).

## 1. Protocole commun

- Socle P.U.L.S.E. `base_s{seed}.pt` (605 538 p, 2800 pas, BPE 1024, d_model 48, séquence 128)
  **gelé** ; seul le pont est entraîné.
- 400 pas, lots 2801..3200, batch 8, séquence 128, lr 3e-3, AdamW wd 0,01, clip 1,0, 1 thread.
- Perte d'entraînement CE avec **lissage 0,05** (`ls005`, réglage confirmé par
  `confirmation-v7` / `assemblage-v7`) ; **évaluation en CE non lissée**.
- Bancs **indépendants** Wikipedia, SHA-256 vérifiés dans `src/common.py` : `wiki_ext`
  (232 phrases, 10 800 jetons) et `wiki_large` (116 phrases, 4 611 jetons), copiés de
  `freebuff/verification-sprint` (`77dfb35`).
- Contrôle apparié **`base384`** = pont dense 48→384→48 (37 440 p, total 642 978 p, 36 864
  MACs/jeton), **réentraîné** avec le même lissage, mêmes graines, mêmes lots, mêmes pas, même
  lr (6 graines 0–5 ; `mesures/proto_base384_s{0..5}.json`). Contrôle de fidélité : notre
  `base384` sans lissage (graine 0) redonne **exactement** les chiffres publiés de
  `invention-couche-calcul` (`wiki_ext` 3,374375 / `wiki_large` 3,135773 ; écart 0,0 sur les
  deux bancs, `mesures/proto_nols_base384_s0.json`).
- Statistiques : Δ = bras − contrôle (bpc, plus bas = mieux) ; SE = écart-type apparié
  (ddof=1)/√n ; t = Δ/SE ; p bilatéral Student df = n−1 ; graines gagnantes = Δ < 0.

## 2. Verdicts par concept

### SURSAUT — rejeté en l'état (détail : `RAPPORT_SURSAUT.md`)

3 graines, 400 pas, 39 888 p de pont (645 426 p), 50 688 MACs/jeton (×1,022 v7).

| comparaison | wiki_ext | wiki_large |
|---|---|---|
| SURSAUT − base384 | −0,000456 (SE 0,000311 ; 2/3 ; p = 0,2807) | −0,000255 (SE 0,000328 ; 2/3 ; p = 0,5183) |

Les prédictions H1 (≤ −0,0010) et H2 (NLL des jetons sélectionnés ≥ +15 %) ne sont pas
atteintes ; H3 (porte `|g2|` ≥ 0,05) l'est (0,158–0,204). Le signal de surprise ne cible les
jetons difficiles que sur 1 graine sur 3 (écarts relatifs de NLL : +14,3 %, +2,6 %, −2,5 %).
Mécanisme non cassé, coût faible, mais aucun gain mesurable.

### VITAL — passe contre `base384`, non démontré contre NAB (détail : `RAPPORT_VITAL.md`)

6 graines, 400 pas, 74 945 p de pont (680 483 p, +1 paramètre vs NAB), 36 864 MACs/jeton
(×1,0000 v7).

| comparaison | wiki_ext | wiki_large |
|---|---|---|
| VITAL − base384 | **−0,007727** (SE 0,002513 ; **6/6** ; **p = 0,0276**) | **−0,009766** (SE 0,002181 ; **6/6** ; **p = 0,0065**) |
| VITAL − NAB (même protocole, 6 graines) | −0,000188 (SE 0,000799 ; 4/6 ; p = 0,8230) | −0,000724 (SE 0,000698 ; 3/6 ; p = 0,3470) |

Le ré-adressage n'a **jamais** été déclenché (0 neurone dormant sur les 6 graines × 4 fenêtres,
car NAB n'a déjà aucun neurone mort) : seule la fatigue `−β log(U+ε)` agit (`β` final
0,19–0,27), et son effet propre contre NAB statique est dans le bruit. Le concept de
ré-adressage reste **non testé**.

### NAB amélioré — aucune variante ne bat NAB significativement (détail : `RAPPORT_NAB_AMELIORATIONS.md`)

Origine du coût ≈2× malgré 36 864 MACs identiques : ramassage `gather` de `(B·L,k,d)` ≈ 6,3 M
valeurs (~25 Mo par tenseur), `bmm` de petits vecteurs et `scatter` de gradient dans 512 lignes,
au lieu d'un GEMM dense BLAS (détail §2 du rapport NAB).

7 variantes criblées à 2 graines, 3 passées en confirmation 6 graines :

| bras | params pont | MACs pont/jeton | vs base384 ext (6 graines) | vs base384 large (6 graines) | vs NAB ext / large |
|---|---:|---:|---|---|---|
| `base384` | 37 440 | 36 864 | — | — | — |
| **`nab`** | 74 944 | 36 864 | −0,007539 (6/6 ; p = 0,0456) | −0,009042 (6/6 ; p = 0,0125) | — |
| **`vital`** | 74 945 | 36 864 | −0,007727 (6/6 ; p = 0,0276) | −0,009766 (6/6 ; p = 0,0065) | −0,000188 / −0,000724 (p = 0,82 / 0,35) |
| `nab_tied` | 49 856 | 30 720 | −0,007860 (5/6 ; p = **0,0675**) | −0,007986 (5/6 ; p = 0,0317) | −0,000321 / +0,001055 (p = 0,91 / 0,71) |
| `nab_512_256` | 74 944 | 49 152 | −0,007848 (6/6 ; p = 0,0248) | −0,009190 (6/6 ; p = 0,0092) | −0,000309 / −0,000148 (p = 0,84 / 0,88) |

Criblage 2 graines (non retenus) : `nab_mask` = NAB à l'arrondi près (~24 % plus rapide, mais
73 728 MACs) ; `nab_256_64` (18 432 MACs, total ×0,971) perd le gain (−0,00019 ext, 1/2) ;
`nab_block` (routage arrondi en blocs, 13 056 MACs) quasi nul (−0,00019 ext) ; `nab_hybrid`
(fusion dense 384 + NAB 256/64, 55 296 MACs) et `nab_late` (après CTM+raffineur) ne battent
pas NAB (`wiki_large` +0,0028 / +0,0017 vs NAB).

Application de la règle **p < 0,05 et ≥ 5/6 graines sur les deux bancs** :
- contre `base384` : `nab` (déjà), `vital` et `nab_512_256` passent ; `nab_tied` échoue de peu
  sur `wiki_ext` (p = 0,0675) ; les autres non retenus.
- contre NAB : **aucune variante ne passe** (toutes p > 0,3 ; `nab_512_256` coûte +33 % de
  MACs, `vital` +1 paramètre et une boucle scalaire, `nab_tied` est moins cher mais de qualité
  statistiquement égale). **Conclusion honnête : aucune amélioration démontrée de NAB ; NAB
  reste la référence, `nab_tied` est un compromis moins cher à qualité égale (hors seuil strict
  sur un banc), `nab_mask` une optimisation de temps.**

## 3. Meilleur résultat chiffré et coût temps

Meilleur bpc moyen parmi les bras passant la règle stricte contre `base384` avec un coût
minimal : **`vital`** (identique en MACs à `base384` ; `nab_512_256` fait +33 % de MACs pour
un bpc moyen équivalent ; `nab` seul a un bpc très légèrement moins bon).

| grandeur | valeur (`vital`, 6 graines 0–5) |
|---|---|
| params pont / total | 74 945 / 680 483 (socle gelé 605 538 + pont 74 945) |
| MACs linéaires pont / jeton | 36 864 (identique à `base384` et NAB) + ~1 500 op. scalaires (log/EMA) |
| MACs total / jeton | 634 819,5 ; ratio ×1,0000 du v7 |
| bpc `wiki_ext` (moyenne 6 graines) | **3,330488** (contrôle 3,338215 ; Δ −0,007727 ; 6/6 ; p = 0,0276) |
| bpc `wiki_large` (moyenne 6 graines) | **3,097591** (contrôle 3,107357 ; Δ −0,009766 ; 6/6 ; p = 0,0065) |
| pic RSS | ≈0,60 GiB (garde 5,80 Go) |
| temps par run 400 pas + éval | 176–201 s (mesuré sur machine partagée, 1 thread) |

### Chrono mural (200 pas chronométrés par bras, machine partagée)

Même salve séquentielle, `base_s0`, 5 pas d'échauffement + 200 pas chronométrés par bras
(mesures/chrono_*.json) :

| bras | moyenne ms | médiane ms | p90 ms | 50 premiers ms | 50 derniers ms | total 200 pas (s) | ratio vs base384 | ratio vs NAB | RSS pic (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base384` | 286,9 | 281,2 | 311,6 | 283,1 | 288,6 | 57,37 | ×1,00 | ×0,71 | 0,486 |
| `nab` | 403,0 | 397,0 | 442,9 | 427,4 | 395,1 | 80,61 | ×1,40 | ×1,00 | 0,539 |
| **`vital`** | **411,5** | **406,6** | 448,9 | 402,7 | 415,7 | **82,30** | **×1,43** | **×1,02** | 0,539 |
| `nab_512_256` | 525,1 | 522,2 | 564,8 | 544,1 | 506,9 | 105,02 | ×1,83 | ×1,30 | 0,588 |
| `nab_mask` | 306,5 | 304,4 | 329,7 | 301,1 | 316,6 | 61,29 | ×1,07 | ×0,76 | 0,501 |
| `nab_tied` | 341,3 | 337,7 | 367,5 | 344,6 | 336,2 | 68,25 | ×1,19 | ×0,85 | 0,517 |

Lecture : dans cette salve, NAB coûte ×1,40 le temps de `base384` (le chrono de référence
`invention-couche-calcul` avait mesuré ×2,11 sur les 50 premiers pas d'une machine au calme ;
l'écart absolu dépend de la charge, le classement est cohérent). `nab_mask` (dense masqué) est
le plus rapide après `base384` (×1,07, soit ×0,76 de NAB) malgré 2× plus de MACs ; `nab_tied`
est à ×1,19 ; `vital` est à ×1,02 de NAB (la boucle sur 128 positions ajoute ~8 ms/pas) ;
`nab_512_256` est le plus lent (×1,83 de `base384`, ×1,30 de NAB).

Comparaison dans une même salve séquentielle : les ratios entre bras sont plus fiables que
les valeurs absolues, car deux processus d'autres agents tournaient encore pendant le chrono.
Le chrono de référence `invention-couche-calcul` (machine au calme, 200 pas, `base_s0`) donnait
`base384` 272,7 ms/pas (médiane 258,2) et NAB 531,1 ms aux 50 premiers pas (médiane 523,7),
soit ~2× plus lent à MACs identiques.

## 4. Limites

- 400 pas, socle gelé, un seul lr, un seul domaine (Wikipedia), 6 graines au maximum ; les
  p-values de criblage à n = 2 ne sont pas des tests (aucune multiplicité corrigée).
- `ls005` est le réglage par défaut demandé ; les chiffres ne sont pas directement comparables
  aux anciens chiffres sans lissage de `invention-couche-calcul` (NAB y était 5/6, p = 0,10 sur
  `wiki_ext` ; ici avec lissage il passe 6/6, p = 0,0456).
- Les temps sont mesurés sur une machine partagée avec d'autres agents ; aucun processus
  externe n'a été touché.
- SURSAUT : un seul `q = 25 %`, une seule échelle de perte ; VITAL : un seul `γ`, `β` init,
  et le ré-adressage n'a jamais eu l'occasion de s'exécuter ; NAB : `nab_384_96` et `nab_wide`
  sont chiffrés mais non entraînés.
- Aucun poids, aucun `__pycache__` versionné ; les checkpoints de base et le corpus tokenisé
  restent dans le worktree externe `sprint-ponts`.

## 5. Fichiers et repro

Tout est reproductible par un seul script :

```bash
cd agents/amelioration-concepts-calcul
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python src/test_models.py && python src/couts.py
python src/run_all.py --phase all --workers 2
python src/resume.py
```

- `src/run_all.py` : phases `controls`, `concepts`, `screen`, `final`, `nab6`, `chrono`,
  `aggregate` (et `all`).
- `mesures/RESUME.md` : tous les tableaux par graine et agrégats appariés, générés depuis les
  JSON de `mesures/`.
- `RAPPORT_SURSAUT.md`, `RAPPORT_VITAL.md`, `RAPPORT_NAB_AMELIORATIONS.md` : rapports détaillés
  par concept, avec tableaux par graine.
