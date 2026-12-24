# Rapport — amélioration des concepts de calcul (SURSAUT, VITAL, NAB)

Branche : `freebuff/amelioration-concepts-calcul`, créée depuis `00272cb`
(`freebuff/invention-couche-calcul`). Dossier : `agents/amelioration-concepts-calcul/`.
Machine : DESKTOP-K9A2S55, 1 thread par run (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONHASHSEED=0`), torch 2.15.0+cpu, garde mémoire 5,80 Go (pic maximal observé ≈0,77 GiB).
Étude 400 pas : garde interne 5 min par run (tous les runs terminés sous 300 s). Protocole
complet v7 : runs de 689 à 874 s (1 thread), garde interne fixée à 1500 s avant lancement,
aucun dépassement. Machine partagée : des processus d'autres agents ont tourné pendant une
partie des runs ; avant chaque run, le lanceur a attendu qu'aucun autre python ne tourne
(jamais tué), un seul run lourd à la fois, et les temps muraux sont à lire comme des mesures
sous charge (voir §3).

Décisions de Timothée Denizart reprises dans ce rapport : **NAB seul est retenu** (aucune
variante n'est adoptée ; `nab_tied` et `nab_mask` restent documentées comme pistes de coût) ;
**VITAL est arrêtée** (pas de run 4 000 pas, pas de graines 6–9) ; **SURSAUT est clos et
rejeté** ; NAB passe le protocole complet v7 (600 pas conjoints + 800 gelés, graines 0–2) contre
`base384` avec `ls005` — résultat §2.4.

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

### SURSAUT — clos, rejeté (détail : `RAPPORT_SURSAUT.md`)

3 graines, 400 pas, 39 888 p de pont (645 426 p), 50 688 MACs/jeton (×1,022 v7).

| comparaison | wiki_ext | wiki_large |
|---|---|---|
| SURSAUT − base384 | −0,000456 (SE 0,000311 ; 2/3 ; p = 0,2807) | −0,000255 (SE 0,000328 ; 2/3 ; p = 0,5183) |

Les prédictions H1 (≤ −0,0010) et H2 (NLL des jetons sélectionnés ≥ +15 %) ne sont pas
atteintes ; H3 (porte `|g2|` ≥ 0,05) l'est (0,158–0,204). Le signal de surprise ne cible les
jetons difficiles que sur 1 graine sur 3 (écarts relatifs de NLL : +14,3 %, +2,6 %, −2,5 %).
Mécanisme non cassé, coût faible, mais aucun gain mesurable.

### VITAL — arrêtée (détail : `RAPPORT_VITAL.md`)

6 graines, 400 pas, 74 945 p de pont (680 483 p, +1 paramètre vs NAB), 36 864 MACs/jeton
(×1,0000 v7).

| comparaison | wiki_ext | wiki_large |
|---|---|---|
| VITAL − base384 | **−0,007727** (SE 0,002513 ; **6/6** ; **p = 0,0276**) | **−0,009766** (SE 0,002181 ; **6/6** ; **p = 0,0065**) |
| VITAL − NAB (même protocole, 6 graines) | −0,000188 (SE 0,000799 ; 4/6 ; p = 0,8230) | −0,000724 (SE 0,000698 ; 3/6 ; p = 0,3470) |

Le ré-adressage n'a **jamais** été déclenché (0 neurone dormant sur les 6 graines × 4 fenêtres,
car NAB n'a déjà aucun neurone mort) : seule la fatigue `−β log(U+ε)` agit (`β` final
0,19–0,27), et son effet propre contre NAB statique est dans le bruit. Le concept de
ré-adressage reste **non testé**. **Décision : VITAL est arrêtée** ; aucun run à 4 000 pas,
aucune graine 6–9.

### NAB amélioré — NAB seul retenu, aucune variante adoptée (détail : `RAPPORT_NAB_AMELIORATIONS.md`)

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

**Décision : NAB seul est retenu ; aucune variante ne remplace NAB.** `nab_tied` et `nab_mask`
restent documentées comme pistes de coût, non adoptées. **Nota bene** : si le coût devient un
jour le facteur limitant, `nab_tied` est à **×0,85 en chrono** (341,3 ms vs 403,0 ms pour NAB)
à qualité statistiquement égale à NAB (p = 0,91 / 0,71 vs NAB), avec 49 856 p de pont et
30 720 MACs/jeton, mais il échoue de peu au seuil strict contre `base384` sur `wiki_ext`
(p = 0,0675, 5/6). `nab_mask` est à ×0,76 en chrono de NAB mais fait 2× plus de MACs.

### 2.4 NAB en protocole complet v7 — ÉCHOUÉ, non confirmé

Protocole : socle `base_s{seed}.pt` **dégelé** pendant 600 pas conjoints (lots 3601..4200,
lr socle 1,5e-3, lr pont 3e-3), puis **gelé** pendant 800 pas (lots 2801..3600, lr pont 3e-3),
AdamW wd 0,01, clip 1,0, batch 8, séquence 128, 1 thread, CE d'entraînement lissée 0,05,
éval CE non lissée sous `no_grad` (batch 16). NAB ajoute `0,01 × L_aux` dans les deux phases.
Contrôle `base384` avec `ls005` = pont dense GELU 48→384→48.

Contrôle de fidélité : notre run `base384` graine 0 redonne **bit-exactement**
`confirmation-v7` (`v7_ls005_s0`) : `wiki_ext` 3,2754093142874403, `wiki_large`
3,0343013244751886, écart 0,0 sur les deux bancs et pertes finales identiques
(`joint` 3,9589076042175293, `frozen` 4,007864475250244 ; `mesures/full_fidelity.json`).
Les graines 1–2 du contrôle sont donc reprises de `confirmation-v7` (`v7_ls005_s1/s2`,
commit `9e54ea4`), normalisées dans `mesures/full_base384_s1.json` et `s2.json`.

| graine | NAB `wiki_ext` | contrôle `wiki_ext` | Δ `wiki_ext` | NAB `wiki_large` | contrôle `wiki_large` | Δ `wiki_large` | temps NAB (s) | temps contrôle (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3,270295 | 3,275409 | −0,005114 | 3,032396 | 3,034301 | −0,001905 | 689,2 | 502,8 |
| 1 | 3,304295 | 3,306287 | −0,001992 | 3,081711 | 3,084358 | −0,002647 | 698,0 | 495,7 |
| 2 | 3,242070 | 3,245433 | −0,003363 | 3,023847 | 3,022488 | **+0,001359** | 874,2 | 524,6 |

| banc | contrôle moyen | NAB moyen | Δ moyen | SE | t | p bilatéral (df = 2) | graines gagnantes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `wiki_ext` | 3,275710 | 3,272220 | **−0,003490** | 0,000904 | **−3,86** | **0,0610** | **3/3** |
| `wiki_large` | 3,047049 | 3,045985 | −0,001065 | 0,001230 | −0,87 | 0,4781 | **2/3** |

Coûts : NAB 74 944 p de pont, **680 482 p** au total (socle 605 538) ; contrôle 37 440 p de
pont, 642 978 p au total — soit +37 504 p (+100,2 % de pont, +5,8 % du total). MACs linéaires
par jeton : NAB **36 864** de pont (routeur 48×512 + entrée/sortie 2×128×48 = 24 576 + 12 288 =
36 864), **634 819,5** au total, ratio ×1,0000 du v7 — identique à `base384` et v7 par la
convention de comptage. Temps mural moyen : NAB 753,8 s (conjoint 406,7 s + gelé 339,7 s,
+ éval ; max 874,2 s) contre contrôle 507,7 s (s0 mesuré ici 502,8 s ; s1–s2 de
`confirmation-v7`). À charge comparable sur la graine 0 : ×1,37 ; le chrono 400 pas dédié
donnait ×1,40. Pic RSS max 0,613 GiB (garde 5,80 Go). Routeur : 0 neurone mort, entropie de
charge normalisée 0,99983–0,99984, `L_aux` moyen 1,0079–1,0083, porte moyenne 0,114–0,117.

**Verdict : ÉCHOUÉ — NAB n'est pas confirmé en protocole complet.** La condition « favorable
sur les deux bancs, p < 0,05 et ≥ 2/3 graines » n'est remplie sur aucun banc : `wiki_ext` est
favorable et 3/3 mais p = 0,0610 > 0,05 ; `wiki_large` n'est favorable qu'en moyenne (2/3,
une graine perdante) avec p = 0,4781. Le gain de 400 pas (`ls005`, 6 graines : −0,00754 ext
p = 0,0456 ; −0,00904 large p = 0,0125) n'est donc **pas reproduit** au protocole complet
(amplitude réduite et perte de significativité, voire inversion sur une graine large). NAB
reste le bras de référence de l'étude 400 pas, mais **pas candidat à l'intégration** sur la
base de ce protocole complet.

## 3. Meilleur résultat chiffré et coût temps

Bras retenu à la demande de Timothée : **NAB seul** (VITAL arrêtée, variantes non adoptées).
En 400 pas, `vital` avait le meilleur bpc moyen parmi les bras passant la règle stricte contre
`base384`, mais il ne bat pas NAB et n'est pas retenu ; les chiffres 400 pas de `vital`
restent ci-dessous comme archive de l'étude de criblage. En **protocole complet v7**, NAB
n'est pas confirmé (verdict §2.4) : coûts et temps mesurés ci-dessous.

| grandeur | valeur (`vital`, 6 graines 0–5 ; archive 400 pas, non retenue) |
|---|---|
| params pont / total | 74 945 / 680 483 (socle gelé 605 538 + pont 74 945) |
| MACs linéaires pont / jeton | 36 864 (identique à `base384` et NAB) + ~1 500 op. scalaires (log/EMA) |
| MACs total / jeton | 634 819,5 ; ratio ×1,0000 du v7 |
| bpc `wiki_ext` (moyenne 6 graines) | **3,330488** (contrôle 3,338215 ; Δ −0,007727 ; 6/6 ; p = 0,0276) |
| bpc `wiki_large` (moyenne 6 graines) | **3,097591** (contrôle 3,107357 ; Δ −0,009766 ; 6/6 ; p = 0,0065) |
| pic RSS | ≈0,60 GiB (garde 5,80 Go) |
| temps par run 400 pas + éval | 176–201 s (mesuré sur machine partagée, 1 thread) |

Protocole complet v7 (graines 0–2) : NAB 680 482 p, 36 864 MACs de pont / 634 819,5 MACs
total par jeton (×1,0000 v7), temps 689,2 / 698,0 / 874,2 s (moyenne 753,8 s dont 746,3 s
d'entraînement et 3,8 s d'éval ; le reste = chargement/sauvegarde), RSS max 0,613 GiB ; contrôle `base384` 642 978 p, mêmes
MACs, temps 502,8 / 495,7 / 524,6 s (moyenne 507,7 s), RSS max 0,560 GiB. Le protocole complet
dépasse la garde de 5 min de l'étude 400 pas ; la garde interne des runs complets était fixée à
1500 s et aucun run ne l'a dépassée.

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
- Protocole complet : 3 graines seulement (0–2), p-values Student df = 2 fragiles ; le
  contrôle des graines 1–2 est repris de `confirmation-v7` après reproduction bit-exacte de la
  graine 0 par notre harnais ; `wiki_large` ne fait que 116 phrases / 4 611 jetons ; les temps
  complets sont mesurés sur machine partagée et dépassent 5 min (garde 1500 s).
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
- Protocole complet : `src/train_full.py` (600 + 800 pas, garde 1500 s), `src/run_full.sh`
  (attend qu'aucun autre python ne tourne avant de lancer, un run à la fois) et
  `src/full_full.py` (fidélité + agrégat apparié) :

```bash
cd agents/amelioration-concepts-calcul
bash src/run_full.sh base384 0 1500
bash src/run_full.sh nab 0 1500 && bash src/run_full.sh nab 1 1500 && bash src/run_full.sh nab 2 1500
python src/full_full.py
```

- `mesures/full_nab_s{0,1,2}.json`, `mesures/full_base384_s0.json`,
  `mesures/full_base384_s{1,2}.json`, `mesures/ref_confirmation_v7_ls005_s{0,1,2}.json`,
  `mesures/full_fidelity.json`, `mesures/full_synthese_nab_vs_base384.json`.
- `mesures/RESUME.md` : tous les tableaux par graine et agrégats appariés 400 pas.
- `RAPPORT_SURSAUT.md`, `RAPPORT_VITAL.md`, `RAPPORT_NAB_AMELIORATIONS.md` : rapports détaillés
  par concept, avec tableaux par graine.
