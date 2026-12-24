# Rapport — veille de concepts pour augmenter P.U.L.S.E. sans exploser le calcul

Branche `freebuff/veille-concepts` (créée depuis `freebuff/couche-experimentale`,
`d3a46a1`). Dossier `agents/veille-concepts/`. Machine DESKTOP-K9A2S55,
24 décembre 2026. **Aucun processus d'un autre agent touché** ; la mesure
LAWA (§6) a tourné seule, machine libre, 1 thread. Aucun poids ni
`__pycache__` dans le commit.

Fichiers : `CONCEPTS.md` (état réel + candidats), `SELECTION.md` (3 retenus,
plans, protocole apparié, résultats LAWA), `SOURCES.md` (27 références +
sources internes), `RAPPORT.md` (ce document), `src/lawa.py`,
`src/mesurer_lawa.py`, `src/run_lawa_seeds.sh`, `tests/test_lawa.py` (4/4 OK),
`mesures/lawa_s0..2.json`, `mesures/resume_lawa.json`.

## 1. Ce qui a été vérifié dans le code réel

- **Socle 605 538 p** : `emb` 49 152, `memory` 18 772, `ctm` 57 569 (dont
  `readout` 50 176 partagé avec `head`), `refine` 10 226, `adapter` 469 722
  (`ResidualAdapter` 48→4842→48, **77,6 % des params et ~77,7 % des MACs du
  socle**), norm 96, `aux_scale` 1. Pont v7 `DenseBridgeMLP` 48→384→48 GELU
  + porte statique 48 : 37 440 p, 36 864 MACs. **Total 642 978 p,
  634 819,5 MACs/jeton.**
- **`head` ne partage pas `W_embed`.** `tie_output=True` lie `head` à
  `ctm.readout` (50 176 p) ; `emb` (49 152 p) reste distinct.
- **L'« adaptateur étroit » écarté n'était pas un delta à porte** : c'était
  `ResidualAdapter` 48→134→48, sortie init 0, **aucune porte**, comparé à la
  référence 48→4842→48 (+0,2547 bpc, 0/3 ; commit `fbdf110`). Le pont v7 a
  une porte **statique** (48 scalaires). `PORTE-DELTA` (`g(x)` dépendante de
  l'entrée) est donc distinct des deux, mais cousin de `dynamic_gate` (ancien
  banc qui fuitait, neutre) et de `scalargate` (statique, non mesuré).
- **Pas d'attention softmax dans le socle** (`refiner="residual"`). Les seules
  « valeurs V » sont `DeltaNetMemory.v_proj(x)` (2 têtes de 24 dim). GatedV
  s'applique là, concrètement.
- **`ema099` a déjà été mesuré et écarté ici** (`ajustements-apprentissage`,
  +0,0042 / +0,0031 bpc, 0/6 graines). Le premier rapport, fait sans le dépôt,
  ne le savait pas et prédisait −0,008 bpc pour LAWA : ce dossier corrige.

## 2. Concepts retenus (hypothèses écrites avant mesure)

| rôle | concept | coût | prédiction |
|---|---|---|---|
| Architecture | **GatedV** : `v ← SiLU(v_proj(x))` dans DeltaNet | 0 p, ~192 ops/jeton (+0,03 %) | **−0,004 à −0,010 bpc** `wiki_large` |
| Apprentissage | **LAWA** : moyenne uniforme des k derniers checkpoints du pont | 0 p, 0 MAC en inférence | **−0,004 à +0,002 bpc** à 400 pas ; **−0,003 à −0,008** si fin de phase gelée |
| Couche expérimentale | **PORTE-DELTA** : `y = x + g(x)Δ(x)`, `g` init 0 | **6 752 p, 6 536 MACs** (+1,03 %) | **−0,002 à −0,005 bpc** `wiki_large` (400 pas) |

GatedV est déjà en cours de test dans un autre chantier (`gatedv-wt`,
`agents/gatedv/` non commité) ; ce dossier ne le duplique pas et précise où
l'appliquer (`DeltaNetMemory.v_proj`, variantes V1→V4). Le premier rapport
citait GatedV, LAWA et PORTE-DELTA ; ce dossier les vérifie contre le code,
les corrige (LAWA face à `ema099` ; coût exact de PORTE-DELTA) et creuse en
plus ReZero (C4), z-loss/softcap (C5), PDR (C6), partage `emb`/`head` (C7),
Muon (C8), `dropout10`/`init025` (C9), G1/G2 (C10).

## 3. Plans d'amélioration et protocole

- **GatedV** : V1 `SiLU(v)` → V2 porte sigmoïde par tête (`4 p`) ou par canal
  (`48 p`, Bu et al.) → V3 `SiLU(q)` → V4 contrôle `v⊙tanh(v)` → G1/G2 hors
  périmètre sans attention. Il faut réentraîner le bras (la sortie change dès
  le pas 0) ; contrôle = même recette sans SiLU, mêmes graines/lots/init.
- **LAWA — recette exacte** : sauvegarder le `state_dict` du pont tous les
  ν=25 pas pendant la phase gelée (800 pas) ou ν=10 sur 200 pas ; moyenne
  arithmétique des `k` derniers (`k=4, ν=25` ; `k=4, ν=10` ; `k=5, ν=50` ;
  `k=8, ν=25`), tenseurs flottants seulement, pas de stats à recalculer
  (LayerNorm) ; évaluer les poids moyennés directement avec
  `evaluate_phrases_batched` (batch 16, `eval()`, `no_grad`) sur `wiki_ext`
  et `wiki_large` — **aucun réentraînement, aucun gradient**. Contrôle =
  checkpoint final de la même trajectoire. Ne jamais moyenner entre graines.
- **PORTE-DELTA — couche expérimentale** : contrat existant
  `forward(x) -> {"delta": (B,L,48)}`, insertion dans `PulseV7Couche.forward`
  juste après `h = h + v.mlp(h)` ; porte scalaire
  `g(x)=w_out·tanh(W_g·LN(x)+b_g)` avec `w_out=0` → `g=0` exactement →
  logits identiques au bit près à v7 ; 6 752 p / 6 536 MACs pour `h=64, r=8` ;
  9 tests prévus (identité bit à bit, porte non nulle, params/MACs, gradients
  et causalité par position, deux phases, state_dict, surveillance
  `mean|g|`, emplacements).
- **Protocole apparié** : écran 400 pas (socle gelé, lr 3e-3, lissage 0,05) ;
  confirmation 600 pas conjoints (lr socle 1,5e-3) + 800 gelés, ordre B,
  graines 0..5, bancs `wiki_ext.csv` (critère, 232 phrases, 10 800 jetons) et
  `wiki_large.csv` (116 phrases, 4 611 jetons). Δ apparié, SE, p Student,
  gagnantes/6 ; seuils de rétention −0,002 bpc (GatedV, PORTE-DELTA) ou
  −0,003 (LAWA) et ≥5/6.

## 4. Sourcé / hypothèse / mesuré ici
- **Sourcé** : mécanismes et gains publiés (`SOURCES.md`) — GatedV
  (arXiv:2611.02145, préprint récent non répliqué), Gated Attention
  (arXiv:2505.06708), value-state gate (arXiv:2510.09017), LAWA (arXiv:2209.14981),
  early weight averaging (arXiv:2306.03241), Ajroldi 2025, SWA 2018, model
  soups 2022, EMA 2024, ReZero, Review Residuals (préprint), z-loss PaLM,
  softcap Gemma 2, PDR ACL 2019, Press & Wolf / Inan 2017, Muon.
- **Hypothèse** : toutes les prédictions de bpc pour P.U.L.S.E. (aucune
  mesure à 0,6 M n'existe dans la littérature) ; les coûts MACs sont des
  comptages sur le code, pas des temps muraux.
- **Mesuré ici (dépôt)** : socle/bridge/params/MACs ; `ls005` retenu ;
  `ema099` et `cosine` écartés ; NAB ; ANTI/BOURGEON/CONSOLIDE ; adaptateur
  étroit écarté ; `tie` dégrade ; attention ajoutée nulle ; `softcap` non
  mesuré ; **LAWA mesuré ici le 24 décembre 2026 (§6)** : écarté.
- **Mesuré ailleurs** : GatedV (`gatedv-wt`, commit 86bc813) : rejeté, écarté
  de l'intégration.

## 5. Limites et ce qu'il faut de Timothée

- La veille initiale ne contenait aucun chiffre nouveau. La mesure LAWA a été
  faite après (voir §6).
- Les liens 2026 (`GatedV`, `Review Residuals`, `GateSkip`, Muon OptML) sont
  des préprints/résultats très récents, non répliqués.
- **Ce qui reste à décider** : confirmer l'abandon de LAWA/EMA pour v7 après
  le résultat mitigé du §6 ; si la piste est réessayée, elle demande un lr
  décroissant ou un run plus long.

## 6. Mesure LAWA (24 décembre 2026)

Protocole réduit 400 pas (200 joints + 200 gelés), ls005, graines 0..2,
1 thread, garde 5,80 Go ; checkpoints du pont tous les 5 pas pendant la phase
gelée (40 checkpoints, dossier temporaire hors dépôt) ; moyenne uniforme en
float64 (un seul arrondi float32, tests bit-exact 4/4) ; éval CE non lissée,
`evaluate_phrases_batched` batch 16, `wiki_ext` et `wiki_large` (SHA
vérifiés). Contrôle apparié = dernier checkpoint seul, même run.
Référence donnée : 3,275409 / 3,034301 (protocole complet v7, graine 0,
`confirmation-v7`) ; sur le protocole réduit, la moyenne des 3 contrôles est
3,277021 / 3,047025, et la comparaison valable reste l'écart apparié.

| variante | banc | Δ moyen (bpc) | SE | t | p | gagnantes |
|---|---|---|---|---|---|---|
| k2 ν10 | wiki_ext | −0,000106 | 0,000290 | −0,37 | 0,749 | 1/3 |
| k2 ν10 | wiki_large | +0,000150 | 0,000266 | +0,56 | 0,630 | 1/3 |
| k4 ν10 | wiki_ext | −0,000317 | 0,000214 | −1,49 | 0,276 | 2/3 |
| k4 ν10 | wiki_large | +0,000223 | 0,000225 | +0,99 | 0,425 | 1/3 |
| **k8 ν10** | wiki_ext | **−0,000905** | 0,000405 | −2,23 | 0,155 | **3/3** |
| **k8 ν10** | wiki_large | **−0,000288** | 0,000461 | −0,62 | 0,596 | 2/3 |
| k4 ν25 | wiki_ext | −0,000874 | 0,000535 | −1,63 | 0,244 | 2/3 |
| k4 ν25 | wiki_large | −0,000331 | 0,000559 | −0,59 | 0,614 | 2/3 |
| k8 ν25 | wiki_ext | +0,000707 | 0,001177 | +0,60 | 0,609 | 1/3 |
| k8 ν25 | wiki_large | +0,001027 | 0,001349 | +0,76 | 0,526 | 1/3 |

Détail par graine dans `SELECTION.md` §3.5 et `mesures/resume_lawa.json`.
Temps : 157,4 / 154,9 / 154,3 s par run (entraînement ~139 s, éval ~12,4 s),
RSS pic max 0,592 GiB, garde 300 s et garde 5,80 Go respectées.

**Prédiction prudente (−0,004 à +0,002 bpc) : confirmée.** **Verdict : LAWA
échoue** comme concept à adopter — meilleur écart −0,0009 bpc (k8 ν10,
`wiki_ext`, 3/3), p = 0,155 / 0,596, très loin du seuil −0,003 bpc ; les
autres fenêtres sont nulles ou positives. Aucune rétention, ni LAWA ni EMA.

**GatedV rejeté (+0,0023 ext / +0,0025 large, 0/3, p non significatif, commit
86bc813), écarté de l'intégration.** (chiffre repris de `gatedv-wt`, non
refait ici).
