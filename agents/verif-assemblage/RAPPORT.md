# Rapport verif-assemblage — vérification à l'aveugle de `freebuff/assemblage-v6`

Branche `freebuff/verif-assemblage`, créée depuis `freebuff/assemblage-v6` (`6259629`,
lui-même après `freebuff/assemblage-v5` `a0627c6`). Vérification faite sur PC Windows
(8 cœurs logiques, RAM disponible ~7,9 Go au moment des mesures), torch 2.15.0+cpu,
numpy 2.5.5, scipy 1.18.1. Tous les chiffres publiés ont été recalculés depuis les JSON
du dépôt ; la graine 0 des bras `ctrl`, `b`, `d`, `d_mlp` a été réexécutée depuis un clone
neuf de `freebuff/assemblage-v6`.

## Verdict

- **Ce qui tient** : le code fait bien ce que dit le rapport sur les points structurants
  (ponts injectés dans les états cachés avant CTM, pas sur les logits ; contrôle = socle
  seul avec `base(x)` ; gel effectif du socle vérifié ; budget de 600 mises à jour du
  socle par bras ; perte `CE_key` ajoutée en plus de `CE_LM` pour `b`/`d` pendant les
  600 pas conjoints). Les statistiques publiées sont **exactes** : recalcul indépendant
  avec scipy identique à `resume_v6.json` (écart max 3,5e-16), et `aggregate_v6.py`
  réexécuté reproduit `resume_v6.json` octet pour octet. Le test externe est reconstruit
  à l'identique (sha256 publié retrouvé), 462 phrases / 40 620 tokens, sans ligne de
  `train.txt` ; il est bien tiré de `val.txt`, jamais vu à l'entraînement.
  La réexécution graine 0 depuis un clone neuf reproduit les JSON publiés à
  **≤ 4,1e-4 bpc près** (params identiques, `d − b` et `b/d − ctrl` de même signe).
- **Ce qui est faux ou trop optimiste** :
  1. **Fuite résiduelle sur le test élargi (critère principal)** : 12 des 275 lignes
     (140 tokens, **0,56 %** des 24 827 tokens) sont des sous-chaînes exactes de
     `train.txt`, donc potentiellement vues à l'entraînement. Le rapport affirme
     « aucune fuite train→test » et « jamais dans les batchs d'entraînement » : c'est
     vrai pour le test externe, pas pour `test_large_v3`. Ce test recoupe aussi 27/275
     lignes avec les fenêtres `val_sub256`.
  2. **`d_mlp` n'est pas le « meilleur bras »** : le tableau du rapport donne `d_nokey`
     légèrement meilleur en moyenne sur les trois métriques (test élargi 1,931318 vs
     1,931341 ; externe 1,899579 vs 1,899850 ; val_full 1,912038 vs 1,912255 ; écarts
     non significatifs, p = 0,50–0,96). `d_mlp` a seulement une variance entre graines
     plus faible face à `d` (p = 0,0086 contre 0,0366 pour `d_nokey`).
  3. **« Portes à 0 au départ » est faux pour la porte dense** : `key`, `memory` et
     `BridgeMLP` (scalaire) sont à 0, mais `DenseBridgeMLP` initialise sa porte
     vectorielle à **0,1** (48 canaux). Dès l'init, tous les bras denses (`d`, `d_nokey`,
     `d_nomem`, `d_mlp`, `w8`, `w96`, `w384`) diffèrent du socle (écart max logits
     1,7e-2 à 2,6e-2), alors que `b` est identique au socle à l'init (écart 0).
  4. **Confusion sur `CE_key` / initialisation des ablations** : pendant les 600 pas
     conjoints, `CE_key` envoie un gradient non nul dans 14 tenseurs du socle (`emb` et
     `memory`), donc le socle de `b`/`d` n'est pas entraîné avec la même perte que `ctrl`.
     De plus `train_v6.py` ne fixe pas `torch.manual_seed(seed)` juste avant de construire
     `PulseV6`, et `MemoryBridge.__init__` appelle `torch.manual_seed(seed+202)` : l'init
     du MLP de `d_nomem` et `d_mlp` diffère de celle de `d` (écart max 0,288 et 0,285),
     alors que `d_nokey` partage exactement l'init de `d`. Les ablations ne sont donc pas
     des contrastes propres « module retiré, tout le reste identique ».
  5. **Conclusion largeur/porte plus forte que les données** : à 3 graines, `w384 − d`
     n'est pas significatif au seuil 5 % sur le critère principal (p = 0,0742 ; externe
     p = 0,0290) ; `w96 − b` est non significatif (+0,000307, SE 0,000671, p = 0,69,
     et moyenne positive alors que `w96` gagne 2/3 graines). La comparaison `w96` (porte
     vectorielle init 0,1) vs `b` (porte scalaire init 0) change aussi l'init.
     « Le gain vient de la largeur, pas de la porte » est plausible mais pas démontré.
  6. **Comptage de paramètres mal étiqueté** : le rapport écrit « b = clé + mémoire + MLP
     (9 457 p de ponts, 635 255 p totales) » et « d (18 816 p) ». 9 457 et 18 816 sont
     uniquement les paramètres du MLP ; les ponts complets font 29 717 p (`b`) et
     39 076 p (`d`) avec la clé (17 186) et la mémoire (3 074). Les totaux 635 255 /
     644 614 / 627 428 / 641 540 / 624 354 sont exacts.
  7. **`val_full` n'est pas une confirmation indépendante** du test externe : les 462
     phrases du test externe sont incluses dans `val_full` (signalé par le rapport), et
     les 275 phrases du test élargi aussi. `val_full` et test externe partagent donc
     le même échantillon (le test externe en est un sous-ensemble).

## 1. Relecture du code v6 (questions 1 et 5)

- **Lieu d'injection** : `PulseV6.forward` (`src/v6_model.py`) part de
  `h = base.emb(x) ; h = h + base.memory(h)`, ajoute `key` (résidu), `memory` (pont),
  `mlp` dans `h`, puis appelle `base.ctm`, `base.refine`, les branches, l'adaptateur,
  `base.head(base.norm(h))`. Les ponts agissent donc sur les états cachés avant CTM et
  non sur les logits. `ctrl` appelle directement `base(x)`. Vérifié numériquement :
  `ctrl` == `base` (écart max logits 0,0) ; `b` == `base` à l'init (écart 0,0) ;
  `d` diffère à l'init de 2,05e-2 (porte MLP = 0,1).
- **Ordre des additions** : identique à v5 et au socle (`emb` → mémoire du socle →
  clé → mémoire pont → MLP → CTM → refine → branches → adaptateur → norm → tête +
  `aux_scale * ctm_logits.mean`). `v6_model.py` diffère de `v5_model.py` seulement par
  les variantes conditionnelles (`use_key`, `use_memory`, `mlp`) ; `v3_model.py` est
  identique entre v5 et v6 (diff vide).
- **Portes à l'init** (vérifié par instanciation, `mesures/model_checks.json`) :
  `key_gate = 0`, `memory_gate = 0`, `BridgeMLP.gate = 0` (scalaire) ;
  `DenseBridgeMLP.gate = 0,1` (vecteur 48, norme 0,693). Tous les bras `d*`, `w8`,
  `w96`, `w384` ont donc une porte MLP active à l'init.
- **Contrôle `ctrl` loyal** : `PulseV6(ctrl)` retourne `base(x)` sans aucun pont ;
  perte `CE_LM` seule ; 600 pas (batchs 3601..4200, lr socle 1,5e-3, AdamW) ; aucun
  étage gelé (les JSON `arm_ctrl_s5..9` n'ont que l'étage `joint`). Loyal, avec la
  réserve ci-dessous sur `CE_key`.
- **Budget de pas du socle** : égal en nombre de mises à jour (600 pas conjoints dans
  `ctrl`, `b`, `d` et toutes les ablations ; vérifié : `JOINT_STEPS = 600` et
  `start_batch = 3600` → batchs 3601..4200). Pour `b`/`d`, les 800 pas suivants
  (batchs 2801..3600) ne mettent à jour que les ponts : test de gel effectif dans
  `mesures/freeze_checks.json` → gradient socle max 0,0, variation des poids du socle
  max 0,0, variation des ponts 3,0e-3 après un pas. La prolongation (`extend_frozen.py`)
  reprend le même principe sur les batchs frais 8001..9200. Aucun recouvrement de
  batchs : socle 1..2800, gelé 2801..3600, conjoint 3601..4200, prolongation 8001..9200.
- **À noter pendant les 600 pas conjoints** : `b` et `d` (et `d_nokey`, `d_nomem`,
  `w*`, mais pas `ctrl` ni `d_mlp`) calculent
  `loss = CE_LM + 1.0 * CE_key`. Le gradient de `CE_key` remonte dans 14 tenseurs du
  socle (`emb` et `memory` ; normes mesurées 1,9e-3 et 3,7e-3), donc le socle n'est pas
  entraîné avec le même objectif que `ctrl` ; de plus `clip_grad_norm_` porte sur
  socle+ponts dans `b`/`d` contre socle seul dans `ctrl`, et le bras total optimise
  1400 pas de ponts contre 600 pas pour `ctrl`. C'est un choix de protocole, mais le
  contraste `b/d − ctrl` n'est pas « même sociologie d'entraînement, ponts en plus »
  au sens strict ; le rapport l'admet pour `CE_key` dans les limites.
- **Pièges de graine / init** : `MemoryBridge.__init__` fixe le germe global
  `torch.manual_seed(seed + 202)`, ce qui écrase l'état RNG ; `DenseBridgeMLP` ignore
  son argument `seed` ; `BridgeMLP` crée un générateur `g` inutilisé (ses couches
  utilisent le RNG global). Conséquence mesurée : init MLP de `d_nokey` identique à
  `d` (écart 0), mais `d_nomem` et `d_mlp` diffèrent (0,288 / 0,285). Un même seed
  reste reproductible tant que l'ordre de construction et la version de torch sont
  identiques (à confirmer par la réexécution).
- **Compatibilité Windows** : `src/common.py` importe `resource` (Unix) et
  `train_v6.py`/`extend_frozen.py` utilisent `multiprocessing.get_context("fork")` :
  les scripts ne tournent pas tels quels sur Windows. La réexécution a utilisé un shim
  `resource` (psutil) et un lancement un bras par processus, sans modifier le code v6.

## 2. Tests, fuites et recouvrements (questions 2 et 5)

Reconstruction depuis le clone neuf (`mesures/leak_checks.json`) :

- Corpus : `work/train.txt` (13 301 712 octets, sha `1372c826...`) et `work/val.txt`
  (1 480 667 octets, sha `84903d80...`) copiés de `freebuff/socle-e1`
  `data/corpus2` ; tokenisation BPE+repli (`make_tokenized.py`) : 4 603 786 tokens
  train, 527 089 tokens val — identiques aux totaux de `task_labels_v3.json`.
- `src/build_test_ext.py` réexécuté : sha256 du CSV
  `1ee1481996335e327ba8a84088218603fc75c02f763a1427f05c20d96c6fe4c8` = publié ;
  550 candidates → 24 exclues (sous-chaîne de `train.txt`) → 0 dans test_large/e10 →
  64 recoupant `val_sub256` → **462 phrases, 40 620 tokens, 115 610 caractères**.
- `token_batch` tire uniquement dans `data.train_ids` (vérifié dans
  `vendor/socle_e1/pulse/tokenizer.py`) ; `val.txt` n'est jamais utilisé à
  l'entraînement du socle ni des bras.
- `test_ext_v6` : 462/462 lignes dans `val.txt`, 462 uniques, **0** dans `train.txt`
  (sous-chaîne), 0 dans `test_large_v3`, 0 dans `e10`, 0 recoupant les fenêtres
  `val_sub256`. **Propre vis-à-vis de l'entraînement**.
- `test_large_v3` : reconstruit exactement par la règle de `prepare_v3.py`
  (`val.txt`, lignes ≥ 20, `i % 20 == 7`) → 275 phrases, 24 827 tokens, 69 981
  caractères. **12 lignes sur 275 (140 tokens, 0,564 % des tokens) sont des
  sous-chaînes exactes de `train.txt`** ; **27 lignes sur 275 recoupent les fenêtres
  `val_sub256`**.
- `e10_test_phrases.csv` : 40 phrases, 550 tokens, 1 620 caractères, aucune
  recoupe avec train/test large/ext/val_sub256.
- `val.txt` lui-même contient 225 lignes (parmi 5 505 lignes ≥ 20, 5 479 uniques)
  déjà présentes dans `train.txt` : duplication de corpus. Le test externe exclut les
  lignes entières déjà dans train, mais pas d'éventuels fragments ; le test élargi ne
  les exclut pas.
- Recouvrement des tests : test externe ⊂ `val_full` (462/462) et test élargi ⊂
  `val_full` (275/275) ; `val_sub256` recoupe 27 lignes du test élargi et 0 du test
  externe (par construction) ; test élargi et test externe sont disjoints (0 ligne).

## 3. Statistiques publiées (question 4)

Recalcul indépendant (`code/verify_stats.py`, `mesures/stats_recompute.json`) :

- Écart maximal avec `mesures/resume_v6.json` : **3,5e-16** ; toutes les p-valeurs
  Student bilatérales coïncident avec `scipy.stats.ttest_rel` à < 1e-12.
  `src/aggregate_v6.py` réexécuté dans le clone neuf : `resume_v6.json` **identique
  octet pour octet** (sha `d6c1ee047fd7...`). Les formules de `paired_stats` et
  `t_two_sided_p` sont justes. Les `±` des tableaux sont des écarts-types ddof=0 ; les
  SE utilisent ddof=1/√n (précisé dans les notes du JSON).
- **d − b, 10 graines** : test élargi −0,001254, SE 0,000239, 9/10, t = −5,26,
  p = 0,0005215 (annoncé 0,0005) ; test externe −0,001291, SE 0,000209, 10/10,
  t = −6,19, p = 0,0001612 (annoncé 0,0002) ; `val_full` −0,001340 (10/10) ;
  `val_sub256` −0,001414 (10/10) ; test40 −0,002045 (6/10, p = 0,1074).
  Deltas par graine conformes ; seule la graine 2 est positive sur le test élargi
  (+0,000310) ; test externe de −0,002317 à −0,000117 (10/10 négatives).
  Split 0–4 : −0,001004, SE 0,000378, 4/5, p = 0,0566 ; split 5–9 : −0,001505,
  SE 0,000286, 5/5, p = 0,0063. Conforme.
- **b − ctrl / d − ctrl (10 graines)** : test élargi b −0,006101 (10/10, p = 3,8e-7),
  d −0,007355 (10/10, p = 1,5e-7) ; test externe b −0,006000 (SE 0,000409, 10/10),
  d −0,007290 (SE 0,000454, 10/10). Conforme.
- **Tâche 2 (3 graines 0–2)** : `d_nokey − d` −0,002241 (SE 0,000441, 3/3,
  p = 0,03665) ; `d_nomem − d` +0,000144 (1/3, p = 0,4725) ; `d_mlp − d` −0,002219
  (SE 0,000206, 3/3, p = 0,00855) ; w8 +0,005643 (0/3, p = 0,0249) ; w96 +0,001189
  (0/3, p = 0,0326) ; w384 −0,001465 (3/3, p = 0,0742 sur test élargi, 0,0290 sur
  externe) ; w96 − b +0,000307 (SE 0,000671, 2/3, p = 0,6926). Tous conformes aux
  JSON. Réserve : `d_nokey` bat très légèrement `d_mlp` en moyenne sur les 3 métriques
  (test élargi 1,931318 vs 1,931341, Δ = −0,000023, p = 0,96 ; externe −0,000270,
  p = 0,58 ; val_full −0,000217, p = 0,50), donc « `d_mlp` meilleur bras » est faux
  au sens de la bpc moyenne, même si les deux sont indiscernables.
- **Tâche 3 (3 graines 0–2, 2000 pas gelés)** : b `val_full` 1,912014, d 1,909492 ;
  test élargi b 1,930923, d 1,927944 ; d − b = −0,002980 (SE 0,000026, 3/3,
  p = 7,5e-5 ≈ 0,0001), externe −0,002752 (p = 0,0080), val_full −0,002522
  (p = 0,0072). Conforme. Le SE très faible vient de la quasi-identité des deltas
  (3 valeurs : −0,002996, −0,003014, −0,002929) ; n = 3.
- **Mémoire / RSS** : pic maximal publié 1,235462 Gib (garde) dans `arm_b_s5.json`
  (pic `ru_maxrss` proc 1,246758 Gib) ; aucun JSON manquant (56 fichiers : 33 `arm`,
  15 `testext_v5`, 6 `ext`, `resume`, `stats`), donc aucun processus tué par la garde
  n'a laissé de trou. Les logs ont été ignorés par git ; impossible de vérifier
  directement l'absence de déclenchement dans les logs, seulement par complétude.

## 4. Réexécution graine 0 depuis un clone neuf (question 3)

Clone neuf de `freebuff/assemblage-v6`, `work/` reconstruit (section 2), socle
`base_s0` réentraîné 2800 pas puis les 4 bras graine 0 lancés en parallèle (un
processus par bras, 1 thread, shim `resource`). Tous les codes retour sont 0
(`mesures/rerun_seed0/`, `mesures/rerun_comparison.json`). Les JSON publiés de
`ctrl`, `b`, `d` graine 0 viennent de `assemblage-v5` (+ `testext_v5_*`) ; celui de
`d_mlp` graine 0 vient de `assemblage-v6` (sauvegardé puis restauré à l'identique,
sha `93990e72...`).

| Bras | test élargi réexé / publié (Δ) | test externe réexé / publié (Δ) | val_full réexé / publié (Δ) | test40 réexé / publié (Δ) | params | pic RSS réexé / publié (Gib) | temps réexé / publié (s) |
|---|---|---|---|---|---:|---|---|
| ctrl | 1,935791 / 1,935892 (−1,0e-4) | 1,904363 / 1,904400 (−3,8e-5) | 1,919512 / 1,919561 (−4,9e-5) | 2,173857 / 2,173642 (+2,1e-4) | 605 538 | 1,084 / 0,851 | 999,2 / 613,8 |
| b | 1,932395 / 1,932435 (−4,0e-5) | 1,900399 / 1,900370 (+2,9e-5) | 1,914499 / 1,914526 (−2,7e-5) | 2,158798 / 2,158388 (+4,1e-4) | 635 255 | 1,089 / 0,815 | 2 201,4 / 1 365,5 |
| d | 1,931230 / 1,931009 (+2,2e-4) | 1,898956 / 1,898777 (+1,8e-4) | 1,913093 / 1,913015 (+7,7e-5) | 2,152556 / 2,152362 (+1,9e-4) | 644 614 | 1,094 / 0,844 | 2 225,3 / 1 272,0 |
| d_mlp | 1,928349 / 1,928384 (−3,5e-5) | 1,896864 / 1,896897 (−3,3e-5) | 1,910756 / 1,910790 (−3,4e-5) | 2,157990 / 2,157910 (+7,9e-5) | 624 354 | 1,080 / 1,170 | 1 504,7 / 419,6 |

- **Socle** : `base_s0` 2800 pas → val_full **1,972234**, test **2,194007**,
  605 538 params, pic RSS 0,642 Gib, 2 551,5 s ; référence socle-e1 1,972247 /
  2,193953 (écarts 1,3e-5 et 5,4e-5).
- **Écarts** : tous les bpc réexécutés sont à ≤ 4,1e-4 du publié (la plupart
  < 2e-4), avec les mêmes nombres de paramètres. Les contrastes graine 0 gardent le
  même signe : `d − b` test élargi −0,001165 (réexé) vs −0,001426 (publié) ;
  `b − ctrl` −0,003396 vs −0,003457 ; `d − ctrl` −0,004561 vs −0,004883. Les
  petits écarts sont compatibles avec des différences d'arithmétique flottante
  (Windows/CPU, threads) et ne changent aucune conclusion.
- **RSS et temps** : le pic RSS réexécuté (1,080–1,094 Gib) est mesuré via
  `peak_wset` Windows (shim) et n'est pas directement comparable au `ru_maxrss`
  Linux publié (0,815–1,170 Gib) ; il reste du même ordre, sous la garde de 5,80 Go.
  Les temps sont 1,6 à 3,6 fois plus longs que sur la VM Linux publiée : la machine
  était saturée par ~8 autres processus d'entraînement Python d'une autre session
  (8 cœurs logiques à 100 %, 4 cœurs physiques), et le lancement est un processus
  par bras sans `fork`. Les 4 bras ont mis 2 274 s en parallèle après le socle.
- **Conclusion** : la graine 0 est **reproductible** depuis un clone neuf, aux
  arrondis flottants près, pour le socle et les 4 bras utiles. Cela confirme aussi
  que l'ordre de construction des modèles et les graines sont stables sur une autre
  plateforme.

## 5. Comparaison `freebuff/socle-e1`, `freebuff/etapes`

- **socle-e1** : le socle P.U.L.S.E. d48/BPE1024 a bien **605 538 paramètres**
  (compté par instanciation). `make_cfg` v6 reprend d48, 2 têtes, 2 sous-espaces,
  adaptateur 4842, vocab 1024, seq 128, batch 8, lr 3e-3, wd 0,01, clip 1,0.
  Différence de configuration : `make_cfg` déclare `tokenizer="bpe1024_oov"` (repli
  caractère `BPECharFallback`). Malgré cela, le socle graine 0 réentraîné depuis le
  clone neuf reproduit la référence E17 `e17_next2800_d48_s0` de socle-e1
  (`val_bpc 1,972247`, `test_bpc 2,193953`, 2800 pas) à **1,3e-5 bpc en validation
  (1,972234) et 5,4e-5 bpc au test (2,194007)** près, avec les mêmes 605 538
  paramètres ; pic RSS 0,642 Gib, 2 551 s sous forte contention (référence 497,5 s
  seule sur VM Linux). La reconstruction du socle v6 est donc cohérente avec
  socle-e1 sur le plan numérique.
- **etapes** : brique 1 réimplémentée avec un `TinyLM` maison à **605 568 paramètres
  (+30 par rapport à la réf. 605 538)**, sur un autre corpus (5 livres Gutenberg,
  2 725 399 caractères d'entraînement, val 91 977 / test 92 516 tokens), 3000 pas,
  batch 16, lr 3e-3, seed 123 ; val 1,9230 / test 1,8876. Ces chiffres ne sont pas
  comparables à ceux de v6 (corpus, tokenizer, découpe et modèle diffèrent) ; `etapes`
  signale lui-même l'écart de 30 paramètres et l'impossibilité de reproduire le socle
  d'origine sans ses données/code. Rien dans v6 ne vient de `etapes` ; le garde-fou
  5,80 Go et le vocabulaire « exécution par étapes » y sont seulement communs.

## 6. Limites de cette vérification

- Réexécution limitée à la graine 0 et 4 bras (`ctrl`, `b`, `d`, `d_mlp`), à 1 thread,
  sur Windows avec shim `resource` et un processus par bras (pas de `fork`). Les
  temps ne sont pas comparables à ceux de la VM Linux (contention et lancement
  différents). Les tâches 2 (seeds 1–2) et 3 (prolongation) n'ont pas été réentraînées :
  leurs checkpoints v5 ne sont pas commités ; seuls les JSON publiés et le code ont été
  vérifiés pour elles.
- Les tests statistiques sont des tests t appariés sur 3 ou 10 graines, sans correction
  de multiplicité ; les p-valeurs de la tâche 2 (n = 3) sont descriptives, comme le
  rapport l'indique en limites.
- `work/` (corpus tokenisé, checkpoints) n'est pas commité ; reconstruction faite depuis
  `socle-e1/data/corpus2` et les assets de `assemblage-v3`.

## 7. Fichiers de mesures

- `mesures/stats_recompute.json` : recalcul complet des statistiques.
- `mesures/leak_checks.json` : reconstruction test externe, recouvrements, fuites.
- `mesures/model_checks.json` : paramètres, portes initiales, égalités d'init.
- `mesures/freeze_checks.json` : gradient `CE_key` vers le socle, gel effectif.
- `mesures/rerun_seed0/` : JSON de la réexécution graine 0 (base + 4 bras).
- `mesures/rerun_comparison.json` : comparaison réexécuté vs publié.
