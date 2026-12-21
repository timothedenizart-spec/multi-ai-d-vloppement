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
