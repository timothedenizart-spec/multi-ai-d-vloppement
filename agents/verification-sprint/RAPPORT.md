# Vérification indépendante — sprint (21/12/2026)

Machine locale, Python 3.12.10, torch 2.15.0+cpu, 1 thread par commande.
Aucune tranche d'entraînement lourde arrêtée ni modifiée. Chaque commande ≤ 5 min.
Tous les chiffres ci-dessous viennent de ma relecture du code, des JSON commités
relus par mes scripts, et de réexécutions réelles. Aucun rapport n'est cru sur parole.

Branches vérifiées, aux commits demandés :
- `freebuff/veille-couches-raisonnement` @ `affb161`
- `freebuff/sprint-ponts` @ `0de584f`
- `freebuff/axone-boucle-mesures` @ `c2da6a6`
- `freebuff/accelerateur-integre` @ `9b70a6a`

---

## 1. MoE fin top-1 sur le pont — **TIENT**

**Verdict : tient.** Les chiffres annoncés sont exacts, le code est bien top-1 dur,
l'entraînement et l'évaluation sont séparés, le contrôle apparié est valide. Le gain
reste majoritairement un effet de capacité, comme le rapport le dit déjà.

### Code relu (`agents/veille-couches-raisonnement/src/proto_moe.py`)
- `MoEBridge` : routeur `Linear(48, 4)` sur `LayerNorm(h)`, `softmax`, `probs.max(dim=-1)`
  = un seul indice par jeton (`top_idx`), sortie = `gate * (shared(h) + p_top1 * expert_top1(h))`.
  Seul l'expert sélectionné est exécuté (`index_select` par groupe), pas un mélange doux.
- 93 700 p exactement ; 37 104 MACs/jeton (partagé 2×48×192 + 1 expert 2×48×192 + routeur 192 + porte 48).
- Entraînement : socle gelé (`requires_grad=False`), optimiseur sur `model.bridge_params()`
  uniquement, `model.train()`, batches `token_batch(data, 8, 128, 2800+step, seed=seed)`.
- Évaluation : `model.eval()` puis `with torch.no_grad()` pour `val_sub256`, `clean_large`,
  `clean_ext`. Séparation nette.
- Contrôle apparié : même `base_s{seed}.pt`, mêmes lots 2801..3200, 400 pas, lr 3e-3,
  AdamW wd 0.01, clip 1.0. Contrôles : `arm_base384_s0..2.json` (sprint-ponts) et
  `proto_base384_400_s3..5.json` (mêmes protocole, base et lots). Comparaison
  `MoE − dense964` à paramètres égaux (93 700 p), mais dense964 a 2,5× plus de MACs :
  c'est bien un contrôle de capacité, pas un contrôle iso-MACs.

### Chiffres relus dans les JSON et recalculés
| Comparaison (n=6) | clean_large | clean_ext | val_sub256 |
|---|---|---|---|
| MoE − base384 | **−0,002252** (6/6, p=0,0006) | **−0,002488** (6/6, p=0,0015) | −0,002666 (6/6) |
| MoE − dense964 | **−0,000843** (5/6, p=0,0357) | **−0,000999** (5/6, p=0,0230) | −0,001317 (6/6, p<0,0001) |

### Tests et réexécution
- `cd veille-couches-raisonnement/agents/veille-couches-raisonnement && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python src/test_moe_arith.py`
  → **6/6 OK** (93 700 p, 37 104 MACs, top-1 dur, gradient uniquement vers l'expert élu, top_k=2 refusé).
- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/proto_moe.py --seed 0 --steps 400`
  → RC=0, 111,8 s. Values obtenues : `val_sub256 1.924674`, `clean_large 1.893553`,
  `clean_ext 2.052190` ; charge routeur [0,249, 0,250, 0,253, 0,249].
  **Identiques aux JSON commités** (aux 6 décimales affichées ; JSON complet relu avant : idem).
- `python src/aggregate_pair.py --arm-pattern proto_moe_s{seed}.json --ctrl-pattern proto_dense964_s{seed}.json --ctrl-dir same --seeds 0,1,2,3,4,5 --out ...`
  → reproduit −0,000843 / −0,000999 / −0,001317, 5/6, 5/6, 6/6.

**Réserve** : le résultat est en protocole réduit (400 pas, socle gelé, un seul pont),
et ~60 % du gain vient de la capacité (+56 260 p). Le rapport le déclare ; rien n'est maquillé.

---

## 2. Pont plus large `mlp480` — **TIENT, mais fragile sur le critère propre**

**Verdict : tient sur les faits ; fragile sur la signification.** Les chiffres sont exacts,
les découpages et le contrôle sont valides. Mais sur le critère propre externe, 4/6 seulement
et p = 0,107 : ce n'est pas significatif. Le gain est réel sur l'ancien externe (6/6), très
petit (~0,00038 bpc, ~0,02 % relatif), et c'est un effet de largeur/capacité.

### Code relu (`agents/sprint-ponts/src/sprint_model.py`, `train_sprint.py`, `aggregate_sprint.py`)
- `mlp480` = `DenseBridgeMLP` unique 48→480→48, 46 752 p de pont, 652 290 p totales.
  `dual` = 384 + 96 en parallèle, 46 944 p. `dual` et `mlp480` sont équivalents à 192 p près.
- Entraînement : socle figé (`requires_grad=False` sur le socle et `model.base`), optimiseur
  uniquement sur `bridge_params()`, `model.train()`, lots 2801..3200, 400 pas, lr 3e-3,
  AdamW wd 0.01, clip 1.0, batch 8, seq 128.
- Évaluation : `model.eval()` et `evaluate_val_batched` / `evaluate_phrases_batched` sous
  `@torch.no_grad()`. Séparation entraînement/évaluation correcte.
- Contrôle `base384` : même classe `DenseBridgeMLP`, même `base_s{seed}.pt`, mêmes lots,
  mêmes pas, même lr, même init de pont (init RNG identique pour un même hidden ; `mlp480`
  change la forme du MLP, c'est le bras testé, pas le contrôle).
- Découpage des métriques : critère = `clean_ext` (232 phrases, 10 818 jetons) ;
  secondaire `clean_large` (116, 4 207) ; anciens bancs `old_ext`/`old_large` ;
  `val_sub256` = 256 fenêtres de `val_ids` (jamais `train_ids`).

### Chiffres relus / agrégat régénéré
`python src/aggregate_sprint.py` régénère exactement le rapport :
| Comparaison (n=6) | propre externe (critère) | propre large | ancien externe | ancien large | val_sub256 |
|---|---|---|---|---|---|
| `mlp480 − base384` | **−0,000381** (SE 0,000194 ; **4/6** ; p=**0,1074**) | −0,000267 (4/6) | **−0,000379** (**6/6** ; p=0,0018) | −0,000348 (5/6) | −0,000369 (5/6) |
| `dual − mlp480` | −0,000054 (4/6 ; p=0,6583) | −0,000147 (5/6) | −0,000051 (5/6 ; p=0,0668) | −0,000043 (3/6) | +0,000039 (3/6) |

### Réexécution
- `cd sprint-ponts/agents/sprint-ponts && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/train_sprint.py --arm mlp480 --seed 0 --steps 400`
  → RC=0, 125,6 s. Valeurs : `clean_ext 2.0542478699923463`, `clean_large 1.896327444473592`,
  `old_ext 1.9421985154403563`, `val_sub256 1.9267253995394291`.
  **Bit-à-bit identiques aux JSON commités.**

**Réserve** : `p = 0,107` sur le critère propre ; à n=6, un effet de cette taille n'est pas
établi sur ce banc. Le rapport le dit dans sa recommandation finale ; l'annonce « −0,00038 bpc »
est un chiffre moyen, pas un effet prouvé sur le critère propre.

---

## 3. Correction AXONE avec ancrage — **TIENT sur le fond, FRAGILE sur la formulation du top-1**

**Verdict : tient** pour la correction contrastive, l'ancrage `anchor_alpha=0.1`, le rollback
bit-exact et les tests. **Fragile / à corriger dans l'annonce** : « top-1 −1,1 % à 10 leçons »
est en réalité **−0,0113 de top-1 absolu = −1,13 point de pourcentage = −4,2 % relatif**.
Écrire « −1,1 % » sous-estime la perte relative d'un facteur ~4.

### Code relu (`feedback.py`, `boucle.py`, `mesurer_ancrage.py`)
- Correction contrastive : `weight * CE(good) − weight * wrong_weight * min(CE(wrong), 8.0)`,
  AdamW lr 1e-3, 1 pas, clip 1.0. `boucle.run_boucle` passe `wrong_answer=answer` si différent.
- `anchor_alpha` : après `opt.step()`, pour chaque paramètre `p ← (1−alpha)·p + alpha·p_départ`.
  Piège relevé : `anchor_sd` est capturé **au début de chaque appel** à `apply_feedback`.
  Dans une série multi-leçons, chaque leçon est un appel séparé : l'ancrage ramène donc vers
  les poids de la leçon précédente, **pas vers les poids v6 d'origine**. Le texte du rapport
  (« vers les poids v6 de départ ») n'est exact que pour la 1re leçon / un appel unique.
  Les mesures restent celles du code réel, mais la description est imprécise.
- `VersionStore.rollback` recharge le `state_dict` sauvegardé et vérifie `state_hash` SHA256 ;
  lève une erreur si le hash diffère.

### Vérification indépendante du rollback (SHA256)
Script exécuté hors du code de mesure : chargement `ref_v6_s0.pt` via `load_boucle_model(0)`,
`state_hash` avant, `apply_feedback(..., correction, anchor_alpha=0.1, wrong_answer=...)` sur
la leçon 0, sauvegarde `VersionStore`, puis `rollback` et comparaison `torch.equal` tenseur par tenseur.
- Bonne réponse : `0.011277456 → 0.017743738` (monte = True).
- Mauvaise réponse : `0.14830142 → 0.09435425` (baisse = True).
- SHA256 initial : `94324e7711d90450a618419ab53ef04913500272c3f77265c52ffc72bc8bcacf`
- SHA256 après correction : `e99416258815234d7b013d1066f040abf0b3f529a836f48caf2f798501e71bd5`
- SHA256 après rollback : `94324e77...bcacf` → **identique**, `rollback_bit_exact = True`.
- Hashes identiques à ceux du JSON `mesures_ancrage.json` (initial et après correction).

Contrôle des 54 exécutions stockées dans `mesures_ancrage.json` :
- **54/54** ont `rollback_bit_exact=True` et `sha256_after_rollback == sha256_initial`.
- Effet dans le bon sens sur bonne + mauvaise réponse : **53/54** (l'exception annoncée
  est la leçon 9 de s0 avec anchor10, mauvaise réponse déjà à ~3e-4). L'annonce résumée
  omet cette exception ; le rapport détaillé la donne.

### 89 % / 92 % recalculés depuis les JSON
Moyenne 3 graines sur la leçon 0, hausse de p(bonne) et baisse de p(mauvaise) :
- correction pleine (`corr1`) : Δgood = 0,007383 ; Δbad = −0,056297.
- `anchor10` : Δgood = 0,006551 ; Δbad = −0,051740.
- Ratio conservé : **88,7 % sur la bonne / 91,9 % sur la mauvaise** → 89 % / 92 % **confirmé**.

### Top-1 à 10 leçons
`anchor10` : top1 val_full moyen 0,268399 (baseline) → 0,257069 (10 leçons)
= **−0,01133 absolu** (−1,13 point), soit **−4,22 % relatif**. Le JSON et le rapport
détaillé donnent bien −0,0113 / −4,2 % ; seule l'annonce résumée « −1,1 % » est à reformuler.

### Tests
`cd axone-boucle/agents/axone-boucle && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python tests/test_axone_boucle.py`
→ **11/11 OK** (dont `test_correction_contrastive_deux_effets`, chargement vrai v6).

---

## 4. Branche `freebuff/accelerateur-integre` — **TIENT**

**Verdict : tient.**
- `cd accelerateur-integre && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tools/valider_integration.py`
  → **EXIT=0, verdict PASS** sur les 3 tests bit-exacts :
  `test_paquets_eval_bits`, `test_mots_bits` (N=1, 5, 20, pas 1020), `test_optimisations_paquets`.
  Tous les champs bit-exacts sont `True`, écart max des pertes `0.0`.
- `LEVIERS = (delta-ctm, gru-fusion, stats, paquets, eval-paquets, mots)`,
  `LEVIERS_PROUVES = (delta-ctm, gru-fusion, stats)`, et `parser_leveaux("tout")`
  renvoie exactement `["delta-ctm", "gru-fusion", "stats"]` (vérifié dans la sortie du test
  et dans `src/optimisations.py`). Les leviers `paquets`/`eval-paquets`/`mots` ne s'activent
  que nommés explicitement.

---

## 5. Fuite de données entraînement / test

Aucune fuite **train → test** trouvée, mais un point à signaler sur le banc « propre ».

- `token_batch` (utilisé par sprint-ponts et le MoE) tire uniquement dans `data.train_ids`.
  `evaluate_val_batched` utilise `data.val_ids` ; les bancs `clean_ext`/`clean_large` sont
  lus dans des CSV séparés. Les poids du socle (`base_s*.pt`) sont au pas final 2800.
- Contrôle direct texte : les 232 phrases de `clean_ext` et les 116 de `clean_large` sont
  **0/232 et 0/116 dans `train.txt`** (aucune correspondance textuelle ni 8-gramme de mots),
  mais **232/232 et 116/116 sont des sous-chaînes verbatim de `val.txt`**.
  Autrement dit, le banc « propre » vit entièrement dans le fichier de validation.
  Ce n'est pas une fuite d'entraînement si `val.txt` n'a pas servi à entraîner ni à choisir
  les checkpoints ; c'est en revanche un banc de test qui n'est pas indépendant de `val.txt`.
  À reconstruire sur un vrai holdout séparé avant de conclure sur de petits écarts.
- AXONE : `predifinies.build_bank` vérifie l'absence de 8-grammes partagés train/test et
  lève une erreur si `shared > 0` ; le test `test_predefinies_bank` confirme `leak.shared == 0`.
  Les corrections portent sur les leçons du split test, ce qui est le protocole annoncé
  (évaluation de l'apprentissage sur une leçon nouvellement corrigée), pas une fuite
  d'entraînement du modèle v6.

---

## 6. Listes finales

### À intégrer tel quel
- **MoE fin top-1 sur le pont** (`proto_moe.py` / `MoEBridge`) : code vérifié, arithmétique
  et routage testés, une graine reproduite exactement. Intégrer avec la réserve assumée :
  protocole réduit 400 pas gelés, gain majoritairement capacité.
- **`freebuff/accelerateur-integre`** : `valider_integration.py` PASS, `tout` = 3 leviers prouvés.
- **Correction contrastive AXONE + `anchor_alpha=0.1` pour séries courtes (1–3 leçons,
  éventuellement 5)** : effet sur bonne/mauvaise réponse vérifié, rollback SHA256 vérifié
  indépendamment, tests 11/11. Corriger l'annonce top-1 : −1,13 point = −4,2 % relatif à 10 leçons.

### À refaire avant intégration définitive
- **MoE** : confirmation sur protocole complet v7 (600 conjoints + 800 gelés), socle dégelé,
  plus de graines ; et contrôle iso-MACs strict si on veut isoler l'architecture.
- **`mlp480`** : 6–10 graines sur le protocole complet ; le critère propre actuel (4/6, p=0,107)
  ne suffit pas. Le gain (~0,0004 bpc) est très petit et vient de la capacité.
- **AXONE ancrage** : ancrage réellement vers les poids v6 sur toute la série (actuellement
  rafraîchi à chaque leçon), mesure du top-1 et de l'exactitude en aval, séries > 10 leçons,
  plus de 3 graines, et autres bancs hors distribution.
- **Banc propre** : le reconstruire sur un holdout totalement séparé de `val.txt`
  (aujourd'hui 100 % des phrases sont dans `val.txt`).

### À jeter
- **`dual` comme architecture séparée** : `dual − mlp480` = −0,000054 (p=0,66), aucun gain
  démontrable ; `mlp480` suffit et fait 192 p de moins.
- **`dual + postnorm`** : sous-additif, interaction +0,000642 (p=0,0002).
- **Correction masquée (`allowed_token_ids`)** et **mise à jour partielle `head` / `vocab_anchor`** :
  ne gardent que 6–16 % de l'effet de correction.
- **L'annonce « top-1 −1,1 % »** telle quelle (confond point absolu et pourcentage relatif).

---

# Mise à jour 2 — banc réellement indépendant et ancrage AXONE (même branche)

## 7. Banc de test indépendant construit depuis Wikipédia

**Constat confirmé** : `clean_ext` et `clean_large` sont des sous-chaînes de `val.txt`
(232/232 et 116/116). Les gains des sections 1 et 2 sont donc mesurés sur un banc qui
n'est pas indépendant de la validation du socle. Je construis un nouveau banc à partir
des pages Wikipédia tenues à l'écart du corpus frwiki du projet.

### Source et construction
- Source : split **val** du corpus frwiki du projet,
  `systeme-deux-phases/agents/systeme-deux-phases/work/shards/frwiki_livres_100m/shards/val/shard_000000`
  (1 000 000 jetons, pages Wikipédia distinctes du train Wikipédia, `page_id % 50 == 0` ;
  licence GFDL + CC BY-SA 4.0, Wikimedia Foundation). Ce texte n'est ni dans `train.txt`
  ni dans `val.txt` du sprint (livres Gutenberg).
- Script : `agents/verification-sprint/src/build_wiki_bench.py`
  (commande : `cd verification-sprint && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/verification-sprint/src/build_wiki_bench.py`).
- Découpage en phrases, filtrage des fragments de métadonnées (fichiers, vignettes,
  portails), puis filtre strict contre `train.txt` + `val.txt` : phrase exacte absente,
  **0 8-gramme de tokens BPE partagé**, **0 8-gramme de mots partagé**.
- Deux bancs de tailles comparables, avec la distribution de longueurs des bancs d'origine :

| banc | phrases | jetons évalués | min / moy / max tokens | sha256 |
|---|---|---|---|---|
| `bench/wiki_ext.csv` | 232 | 10 800 | 17 / 47,6 / 190 | `d9327479e97c8d0b09a0864ab7a3de424f37ea09260b4bea58ebebce41896a67` |
| `bench/wiki_large.csv` | 116 | 4 611 | 23 / 40,8 / 129 | `cfe99caa5f7f12c2d53c99df7a67d870bff69c2bce177a4af2d33244063eeee1` |

Contrôles finaux (dans `bench/meta.json`) :
- `exact_in_train_or_val = 0` pour les deux bancs ;
- `token8_overlap_train_val = 0` ; `word8_overlap_train_val = 0` ;
- recouvrement croisé entre `wiki_ext` et `wiki_large` : 0 phrase, 0 8-gramme token.

### Comparaisons refaites (6 graines, 400 pas, mêmes lots, même lr)
J'ai réévalué les checkpoints 400 pas déjà produits par les rapports (mêmes socles
`base_s0..5.pt`, lots 2801..3200, lr 3e-3, AdamW wd 0.01, clip 1.0), avec le même
évaluateur `evaluate_phrases_batched` (batch 16, `model.eval()`, `torch.no_grad()`, 1 thread).
Contrôle de fidélité : réévaluation de `base384` s0 sur l'ancien `clean_ext` =
**2,0544981848821**, valeur identique au JSON commité. Les checkpoints sont bien ceux des
rapports. Un réentraînement du MoE et de `mlp480` seed 0 avait déjà reproduit les JSON
exactement (section 1 et 2).

Commande :
```bash
cd verification-sprint
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/verification-sprint/src/eval_wiki_bench.py --arms base384,mlp480 --seeds 0,1,2,3,4,5
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/verification-sprint/src/eval_wiki_bench.py --arms moe,dense964 --seeds 0,1,2,3,4,5
python agents/verification-sprint/src/aggregate_wiki_bench.py
```

Moyennes absolues sur le nouveau banc (bpc, plus bas = mieux) :

| bras | wiki_ext | wiki_large |
|---|---|---|
| `base384` | 3,346672 | 3,113593 |
| `mlp480` | 3,346933 | 3,113738 |
| `moe` | 3,345131 | 3,112633 |
| `dense964` | 3,344822 | 3,111854 |

Écarts appariés (n = 6, delta = bras − contrôle, négatif = meilleur) :

| comparaison | métrique | delta moyen | SE | gagnantes | t | p | deltas par graine s0..s5 |
|---|---|---|---|---|---|---|---|
| `moe − base384` | wiki_ext | **−0,001541** | 0,001223 | **3/6** | −1,26 | **0,263** | +0,001445 / −0,000513 / +0,000400 / −0,005745 / +0,000024 / −0,004858 |
| | wiki_large | **−0,000960** | 0,001267 | **4/6** | −0,76 | **0,483** | +0,001517 / −0,001344 / +0,003107 / −0,002234 / −0,000977 / −0,005828 |
| `moe − dense964` | wiki_ext | **+0,000309** | 0,000899 | 2/6 | +0,34 | 0,745 | +0,001961 / +0,003034 / +0,000153 / −0,003070 / +0,000964 / −0,001187 |
| | wiki_large | **+0,000779** | 0,000481 | 2/6 | +1,62 | 0,166 | +0,002192 / −0,000165 / +0,001658 / +0,000426 / +0,001439 / −0,000874 |
| `mlp480 − base384` | wiki_ext | **+0,000261** | 0,000405 | **2/6** | +0,64 | **0,548** | +0,000597 / −0,000914 / +0,000826 / −0,001077 / +0,001186 / +0,000948 |
| | wiki_large | **+0,000145** | 0,000463 | **4/6** | +0,31 | **0,768** | −0,000518 / −0,000475 / +0,002284 / −0,000702 / −0,000266 / +0,000545 |

### Verdict sur banc réellement indépendant
- **MoE top-1 contre `base384` : le gain ne tient pas comme gain démontré.** Le signe
  reste négatif en moyenne, mais l'ampleur tombe de −0,00249 à **−0,00154** sur `wiki_ext`
  et de −0,00225 à **−0,00096** sur `wiki_large` ; ce n'est plus significatif (p = 0,26 et 0,48 ;
  3/6 et 4/6). Sur un banc indépendant, l'effet est dans le bruit.
- **MoE contre `dense964` : tombe.** Le delta change de signe (+0,00031 ext, +0,00078 large,
  2/6). Il n'y a plus d'avantage de routage démontré.
- **`mlp480` contre `base384` : tombe.** Le delta change de signe (+0,00026 ext, +0,00015 large,
  2/6 et 4/6 ; p = 0,55 et 0,77). Aucun gain démontré sur le banc indépendant.
- **Ce qui survit** : la correction du code MoE (top-1 dur, arithmétique) et la méthode
  d'appariement, pas les gains de performance. Les chiffres des sections 1 et 2 sont
  donc à considérer comme **gonflés par le recouvrement avec `val.txt`**.
- Limite : le bpc absolu est plus élevé sur Wikipédia (~3,11–3,35 contre ~1,89–2,05 sur
  les livres), donc le domaine diffère et la puissance est plus faible. Cela ne restaure
  pas les gains ; il faudra un banc indépendant plus grand ou plusieurs domaines pour
  trancher un effet de l'ordre de 0,001 bpc.

---

## 8. AXONE : ancrage recapturé par leçon — vérification empirique

**Code confirmé** : dans `feedback.py`, `anchor_sd` est capturé au début de chaque appel à
`apply_feedback`. Dans `mesurer_ancrage.py`, chaque leçon appelle `apply_feedback` séparément :
l'ancrage ramène donc vers les poids de la leçon précédente, **pas vers les poids v6
d'origine** au-delà de la 1re leçon.

### Test : vrai ancrage aux poids v6 sur 10 leçons, 3 graines
Script : `agents/verification-sprint/src/check_axone_anchor.py` (commande :
`cd verification-sprint && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python agents/verification-sprint/src/check_axone_anchor.py`).
Protocole section 13/14 reproduit : 10 premières leçons de test, mauvaises réponses
préparées depuis le modèle initial, lr 1e-3, 1 pas, `wrong_weight=1.0`,
`alpha = 0.1` ; après le pas AdamW, `p ← (1−alpha)·p + alpha·p_v6_origine` avec les poids
v6 figés. Résultats dans `mesures/axone_anchor_fixed_v6.json`.

Écarts moyens vs baseline (3 graines, delta positif = dégradation BPC) :

| variante | Δ val_full | Δ test_ext | Δ test_large | Δ test40 | Δ top-1 val_full |
|---|---|---|---|---|---|
| **ancrage fixe v6 (`anchor10`)** | **−0,003509** | **−0,001512** | **−0,004682** | −0,012530 | **−0,006794** |
| rapport actuel (ancrage recapturé, `anchor10` k10) | +0,002816 | +0,005418 | +0,001046 | −0,019118 | −0,011330 |

- Effet sur la bonne et la mauvaise réponse : **30/30 leçons** (les 10 leçons des 3 graines :
  la bonne monte et la mauvaise baisse) ; le rapport actuel compte 1 exception sur 30 pour
  `anchor10` k10 (s0, leçon 9).
- Rollback bit-exact : **3/3** graines, SHA256 identique au départ après restauration,
  `torch.equal` vrai sur tous les paramètres.

### Ce que ça change
- **À 1 leçon : rien.** `anchor_sd` est alors déjà égal aux poids v6 ; les 89 % / 92 %
  et les conclusions de courtes séries restent valables.
- **Au-delà d'une leçon : la conclusion change.** Avec le vrai ancrage v6, la dégradation
  BPC à 10 leçons disparaît (`val_full` −0,0035, `test_ext` −0,0015, `test_large` −0,0047 :
  le modèle fait mieux que la baseline) et la perte de top-1 tombe à −0,0068
  (−2,5 % relatif) au lieu de −0,0113 (−4,2 % relatif). Le constat du rapport (« le dégât
  repart à 10 leçons », « il faut passer à `anchor30` au-delà de 5 ») est donc en partie
  un artefact de la recapture. Le top-1 baisse encore de ~0,7 point : à surveiller, mais
  la règle `anchor30` n'est plus justifiée en l'état.
- **Action** : corriger `apply_feedback` pour accepter un `anchor_sd` ou des poids de
  référence fixes, ou capturer les poids v6 une fois dans `mesurer_ancrage.py` / la boucle,
  puis refaire k3, k5, k10 sur 3 graines.

---

## 9. Listes finales mises à jour

### Survit sur un vrai banc / à intégrer
- **`freebuff/accelerateur-integre`** : inchangé, tests bit-exacts PASS, `tout` = 3 leviers.
- **Correction contrastive AXONE + ancrage** : l'effet sur la bonne et la mauvaise réponse
  et le rollback bit-exact tiennent (89 %/92 % à 1 leçon). Pour les séries, intégrer
  seulement après avoir figé l'ancrage aux poids v6 d'origine ; avec ce correctif,
  `anchor_alpha=0.1` protège mieux que ce que le rapport mesurait.

### Tombe / ne doit pas être présenté comme un gain
- **Gain du MoE top-1** : −0,00154/−0,00096 non significatif sur le banc indépendant
  (3/6, 4/6) ; contre `dense964`, delta positif (+0,00031/+0,00078). Le code et le routage
  top-1 restent corrects, mais la performance n'est pas démontrée.
- **Gain de `mlp480`** : delta positif sur le banc indépendant (+0,00026 ext, +0,00015 large),
  2/6 et 4/6 ; il n'apporte rien démontrable.
- **Les chiffres de `clean_ext` / `clean_large` comme preuve d'un gain** : ces bancs sont
  dans `val.txt` ; à remplacer par le banc Wikipédia ou un autre holdout séparé.
- **La règle `anchor30` au-delà de 5 leçons** tant que l'ancrage recapturé n'est pas corrigé.

### À refaire
- Banc indépendant plus grand ou multi-domaines pour trancher des effets < 0,001 bpc.
- MoE / `mlp480` sur protocole complet et socle dégelé, avec le banc indépendant.
- AXONE multi-leçons (k3, k5, k10) avec ancrage v6 fixe, 3 graines minimum, et mesure
  du top-1 / de l'exactitude en aval.
