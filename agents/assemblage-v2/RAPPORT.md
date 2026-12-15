# P.U.L.S.E. assemblage-v2 — rapport de mesures

Date : 15 décembre 2026. Branche : `freebuff/assemblage-v2`. Dossier : `agents/assemblage-v2/`.
Tous les chiffres ci-dessous sortent de commandes exécutées sur le vrai système (socle réel `socle-e1`,
vrais entraînements, 3 graines 0/1/2, checkpoints sauvegardés) et se retrouvent dans `mesures/*.json`.

## 1. Verdict honnête : PARTIEL

| Question | Réponse mesurée |
|---|---|
| Couches de liaison apprises dans l'état caché (pas les logits) ? | Oui. 4 ponts réels injectés après `base.memory` et avant CTM/refine/adapter/head. |
| Réentraînement conjoint fait cette fois ? | Oui : 400 pas ponts seuls (socle figé) puis 600 pas toutes couches dégelées, 3 graines. |
| Gain vs socle sans réentraînement (v1 : −0,0035 bpc test, sélection 16,94 %) ? | Oui : ponts seuls (socle figé) −0,0091 bpc test / −0,0142 val_full, sélection 17,43 % ; conjoint −0,0293 bpc test / −0,0480 val_full, sélection 18,02 %. |
| « Amélioration massive » ? | **Non.** Le gain est réel et reproductible (3/3 graines), mais modéré : −1,34 % relatif en test, −2,43 % en val_full. |
| Les liaisons expliquent-elles le gain conjoint ? | **Non, très peu.** Le contrôle « socle seul + 600 pas » (sans aucun pont) donne 2,15751 test / 1,92325 val_full, soit 95 % du gain test et 98 % du gain val_full. L'apport propre du système conjoint vs ce contrôle est −0,0015 bpc test (−0,15 pt) et −0,0008 bpc val_full (−0,08 pt), non significatif. |
| Les ablations font-elles tomber le score ? | **Non.** Aucune ablation individuelle ne dégrade le bpc test de façon significative (deltas entre −0,107 et +0,003 pt, pour un écart-type inter-graines de 0,44 pt). Seule la **sélection** chute nettement (18,02 % → 9,6–9,9 %) quand on retire le pont clé, sa condition de tâche ou le routeur appris. |

Conclusion : l'objectif « reconstruire, réentraîner toutes les couches ensemble, mesurer, ablationner, diagnostiquer »
est rempli. L'objectif « amélioration massive » ne l'est pas. La cause mesurée est nette : le gain vient
de l'optimisation supplémentaire du socle réel, pas de la communication apprise entre briques.

## 2. Ce qui a été construit

Socle : `socle-e1` réel, vendoré dans `vendor/socle_e1/pulse/` (PULSE d=48, 2 têtes, 2 sous-espaces,
tie_output, adapter_hidden=4842, vocab=1024, BPE 1024 avec repli OOV, 605 538 paramètres, seq 128, batch 8).
La reproduction du socle est exacte : graine 0 = 1,972247 val_full / 2,193953 test, identique à `socle-e1`.

Ponts (`src/v2_model.py`), tous appris, ajoutés en résidu dans l'état caché **après `base.memory(h)` et avant
CTM → refine → branches → adapter → norm → head**. Aucun ajout aux logits.

Ordre exact des additions (pas de moteur d'étapes utilisé ; ordre aussi écrit dans `order_of_addition`
de chaque `mesures/seed{s}.json` et dans l'en-tête de `src/v2_model.py`) :

1. `h = base.emb(x) ; h = h + base.memory(h)`
2. `h = h + key_bridge(h)` — reconnaissance : 260 clés apprises, attention requête caché → clés, résidu avec porte apprise, et `task_probs` (10 tâches) utilisées par le routeur. Supervisé par une CE auxiliaire de poids 0,1 sur `y % 10` (jamais ajoutée aux logits).
3. `h = h + memory_bridge(h)` — `TitansMemory` saine vendorée de `memoire-titans-ttt` (momentum, d_k=d_v=16) + porte apprise.
4. `h = h + specialist_bridge(h)` — routeur appris 48→16, 350 couches × 4096 neurones, 50 voisins candidats, score `prox_scale*prox + task_scale*log(task_probs[tâche]) + counter_scale*log((s+1)/(n+2))`, top-8 exécutés, 8 liens creux (src,dst,w) + banque dense 512 float32 par neurone + `out_mix` 48×48 (init identité) + porte contexte + `neuron_gain` 1 433 600 paramètres.
5. `h = h + bridge_mlp(h)` — LayerNorm → 48→96→48 GELU + porte apprise.
6. Puis `CTM → refine → branches → adapter → norm → head`, inchangé.

Portes scalaires initialisées à **0** : équivalence stricte à l'init vérifiée, `max|delta logits| = 0.0` sur les 3 graines.
Paramètres : socle 605 538 ; clé 17 186 ; mémoire 3 074 ; MLP 9 457 ; spécialistes 1 439 078 ; **total 2 074 333** (+1 468 795).
État statique : banque dense 2 936 012 800 o (2,936 Go = 2,73 Gio) ; cache compact 3 977 792 enregistrements × 99 o = 393 801 408 o ; compteurs `n`/`s` uint16 2×2 867 200 o = 5 734 400 o par graine ; calibration 32 lots B8 = 32 768 signaux (≈ 26 700–27 200 neurones visités, taux de récompense ≈ 0,119).
Modules écartés conformément aux mesures antérieures : fenêtre 256/512, découplage, JEPA seul, Titans + rejeu seul, croissance sur base saine, dense 4096 liens. Reliés en version saine : Titans momentum (lié), spécialistes compacts + routeur + banque dense, clés de reconnaissance, MLP résiduelle.

## 3. Protocole exécuté

- 3 graines (0,1,2), 1 thread CPU par processus, graines en parallèle par `fork` (banque dense partagée copy-on-write).
- Phase base : 2800 pas, batch 8 × seq 128, AdamW lr 3e-3, wd 0,01, clip 1,0 (reproduction exacte du socle).
- Phase gelée : 400 pas, socle `requires_grad=False`, **ponts seuls** lr 3e-3, batches 2801–3200.
- Phase conjointe : 600 pas, **socle + ponts + briques** dégelés, AdamW lr 1,5e-3, wd 0,01, clip 1,0, batches 3201–3800.
- Contrôle ajouté : `src/control_base.py`, socle seul sans aucun pont, 600 pas supplémentaires aux mêmes batches 3201–3800 et même lr 1,5e-3, 3 graines. (`src/control_base.py` n'existait pas dans le plan initial ; il est indispensable pour séparer « liaisons » de « temps d'entraînement ».)
- Perte : CE LM + 0,1 × CE auxiliaire sur `task_probs` contre `y % 10`. Les logits du modèle ne reçoivent **aucune** correction auxiliaire.
- Mesures : bpc val sur 256 fenêtres fixes (`val_sub256`), bpc val complet (`val_full`, toutes les fenêtres de `val.txt`), bpc test sur les 40 phrases fixes (`e10_test_phrases.csv`, 550 tokens, 1620 caractères cibles), sélection sur 32 fenêtres val = 4096 signaux (`tâche du neurone choisi == jeton suivant % 10`), proximité25 (12 meilleurs voisins sur 50), oracle50.
- Garde mémoire 5,80 Gio active (`MemoryGuard`, kill code 42). Pic observé : **3,672 Gio** en entraînement (3 fils), 3,349 Gio en ablation, 0,728 Gio en base, 0,696 Gio en contrôle. Aucun dépassement.

Convention : 1 point = 0,01 bpc ; delta = ablation − référence (positif = bpc plus haut = score qui tombe).

## 4. Chiffres clés (moyenne ± écart-type sur 3 graines)

| Étape | val_sub256 | val_full | test | test Δ vs base | sélection | prox25 | oracle50 | aux_task_acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (socle 2800 pas) | 1,943720 ± 0,002199 | 1,970424 ± 0,003540 | 2,185345 ± 0,009363 | — | 11,27 % ± 0,45 | 9,92 % | 99,50 % | 11,40 % |
| Gelé (socle figé, ponts seuls 400 pas) | 1,929429 ± 0,002075 | 1,956263 ± 0,003286 | 2,176206 ± 0,011052 | −0,91 pt | 17,43 % ± 0,59 | 10,07 % | 99,52 % | 20,25 % |
| Conjoint (tout dégelé 600 pas) | 1,895020 ± 0,003466 | 1,922473 ± 0,002990 | 2,156034 ± 0,004452 | −2,93 pt | 18,02 % ± 0,28 | 9,95 % | 99,62 % | 21,79 % |
| Contrôle socle seul + 600 pas (sans ponts) | 1,895761 ± 0,003194 | 1,923249 ± 0,002832 | 2,157507 ± 0,004050 | −2,78 pt | n/a | n/a | n/a | n/a |

Comparaisons appariées (moyenne ± écart-type des deltas par graine) :

| Comparaison | val_full | test | points test | sélection |
|---|---:|---:|---:|---:|
| Gelé − base | −0,01416 ± 0,00051 bpc | −0,00914 ± 0,00393 bpc | −0,91 pt | +6,16 ± 0,99 pt |
| Conjoint − base | −0,04795 ± 0,00076 bpc | −0,02931 ± 0,00810 bpc | −2,93 pt | +6,75 ± 0,66 pt |
| Conjoint − gelé (réentraînement conjoint seul) | −0,03379 ± 0,00031 bpc | −0,02017 ± 0,01117 bpc | −2,02 pt | +0,59 pt |
| Contrôle − base | −0,04718 bpc | −0,02784 bpc | −2,78 pt | n/a |
| Conjoint − contrôle (apport propre des ponts + briques) | −0,00078 bpc | −0,00147 bpc | −0,15 pt | n/a |

Détail par graine du test : gelé − base = −0,0041 / −0,0096 / −0,0137 bpc ; conjoint − base = −0,0400 / −0,0204 / −0,0275 bpc.
Val_full : gelé − base = −0,0137 / −0,0149 / −0,0139 ; conjoint − base = −0,0476 / −0,0490 / −0,0472.
Les 3 graines s'améliorent donc à chaque étape, mais le contrôle montre que le saut gelé → conjoint vient du socle
qui reçoit 600 pas de plus, pas des ponts.

### Réponse explicite sur le réentraînement conjoint

- **Sans réentraînement conjoint** (socle figé, liaisons seules) : test −0,0091 bpc (−0,91 pt), val_full −0,0142 bpc
  (−1,42 pt), sélection 17,43 % contre 11,27 % pour le socle. C'est déjà 2,6× le delta test de la v1 (−0,0035 bpc).
- **Avec réentraînement conjoint** : test −0,0293 bpc (−2,93 pt), val_full −0,0480 bpc (−4,80 pt), sélection 18,02 %.
  Soit −2,02 pts de plus en test et −3,38 pts de plus en val_full que la phase gelée.
- **Mais** le contrôle « socle seul, mêmes 600 pas, aucun pont » obtient 2,15751 test / 1,92325 val_full :
  le réentraînement conjoint n'apporte que −0,15 pt test et −0,08 pt val_full au-delà de ce contrôle.
  Autrement dit, réentraîner le socle était nécessaire pour obtenir le gain, mais ce gain n'est pas causé par
  l'apprentissage de la communication avec les briques.

## 5. Ablations une par une (checkpoints conjoints, 3 graines)

Chaque ablation modifie le modèle conjoint au moment de l'évaluation, sans réentraînement.
`delta = ablation − full_joint` en points (1 pt = 0,01 bpc ; positif = le score tombe). Test = 40 phrases / 550 tokens,
écart-type inter-graines du bpc test complet = 0,00445 bpc = 0,445 pt.

| Ablation | bpc test moyen ± σ | Δ bpc | Δ points | val_sub256 (Δ pt) | sélection | Hypothèse causale |
|---|---:|---:|---:|---:|---:|---|
| `full_joint` (référence) | 2,156034 ± 0,004452 | 0 | 0,000 | 1,895020 (0) | 18,02 % | Système complet. |
| `sans_liaisons` (4 ponts court-circuités) | 2,154965 ± 0,004802 | −0,001068 | **−0,107** | 1,896861 (+0,184) | n/a | Retirer tous les ponts améliore un peu le test mais dégrade la val : les liaisons apportent ~0,0018 bpc en val et coûtent ~0,0011 bpc en test ; effet net dans le bruit, dominé par le MLP. |
| `sans_pont_cle` (brique clé désactivée) | 2,156019 ± 0,004422 | −0,000015 | −0,001 | 1,895030 (+0,001) | **9,64 %** | Le pont clé porte la sélection (task_probs) mais quasi rien sur le bpc : porte finale ≈ −0,005 et gradient LM 0,009 (54× moins que le socle). La brique reconnaissance est sous-utilisée pour la prédiction. |
| `sans_residu_cle` (porte du résidu clé mise à 0) | 2,156032 ± 0,004449 | −0,000001 | −0,000 | 1,895018 (−0,000) | 17,99 % | Le vecteur résiduel appris des clés n'est pas utilisé pour le bpc ; la sélection tient uniquement à `task_probs` (condition de tâche), pas au mélange de représentations. |
| `sans_condition_tache` (`task_scale=0`) | 2,156018 ± 0,004426 | −0,000015 | −0,002 | 1,895033 (+0,001) | **9,66 %** | La condition de tâche dans le score du routeur explique tout le gain de sélection (+8,4 pts) : sans elle, le routage retombe au hasard (~10 %), sans conséquence bpc car les spécialistes ne pèsent pas sur la LM. |
| `sans_compteurs` (`counter_scale=0`) | 2,156049 ± 0,004460 | +0,000016 | +0,002 | 1,895020 (0,000) | 18,09 % | Les compteurs n/s calibrés (32 768 signaux) sont non entraînables et n'ont aucun effet mesurable : le routage appris est dominé par la tâche, pas par l'historique de récompense. |
| `sans_routeur` (routeur appris remplacé par projection fixe + proximité pure) | 2,156059 ± 0,004268 | +0,000026 | +0,003 | 1,895125 (+0,010) | **9,91 %** | Le routeur appris ne gagne rien en bpc (+0,003 pt = bruit) mais fait la sélection (18,02 % vs 9,91 %) : la proximité seule ne choisit pas la tâche ; le routeur sert la sélection, pas la modélisation. |
| `sans_specialistes` (brique spécialiste désactivée) | 2,156016 ± 0,004337 | −0,000017 | −0,002 | 1,895023 (+0,000) | n/a | 1,44 M paramètres et 2,9 Go de banque denses n'apportent rien au bpc : porte ≈ 0,003 ± 0,053 (signe instable), gain neuronal moyen 0,0095, gradient 0,000118 (4 200× plus faible que le socle) et 6 713 éléments de gradient non nuls sur 1 433 600 par pas. Brique quasi inerte. |
| `sans_memoire` (brique Titans désactivée) | 2,156044 ± 0,004436 | +0,000011 | +0,001 | 1,895859 (+0,084) | 18,08 % | Seule brique avec un petit gain val cohérent (~0,00084 bpc) : gradient mémoire 0,015 (gelé) → 0,040 (conjoint), mais porte finale faible et de signe variable (−0,078 à +0,073) ; effet test nul (bruit). |
| `sans_melange_mlp` (pont MLP désactivé) | 2,154978 ± 0,004880 | −0,001056 | **−0,106** | 1,895974 (+0,095) | 18,02 % | Seule liaison vraiment active (porte 0,113 ± 0,003) : elle améliore la val de ~0,0010 bpc mais dégrade le test de ~0,0011 bpc (probable sur-ajustement du petit test / mélange non nécessaire) ; comme l'écart-type test est 0,00445, l'effet n'est pas significatif. |

Lecture : aucun Δ test positif notable. Les seuls deltas négatifs notables (−0,106 / −0,107 pt) signifient que
**retirer le MLP, ou tous les ponts, améliore très légèrement le test** ; symétriquement ils dégradent `val_sub256`
de +0,095 / +0,184 pt. Aucune brique ne « fait tomber le score » de façon démontrable ; les seuls effondrements
mesurés sont ceux de la **sélection** (pont clé, condition de tâche, routeur).

## 6. Diagnostic causal : taille, initialisation, gradients, brique ou liaison ?

1. **Taille du modèle — non responsable.** Le système total a 2 074 333 paramètres contre 605 538 pour le socle
   (×3,43 ; +1 468 795, dont 1 433 600 pour `neuron_gain` et 1 439 078 pour les spécialistes). Pourtant :
   la phase gelée avec tous les ponts n'apporte que −0,0091 bpc test / −0,0142 val_full ; le contrôle socle seul
   à 0,606 M paramètres avec 600 pas de plus égale le modèle à 2,07 M (2,15751 vs 2,15603 test ; 1,92325 vs 1,92247
   val_full) ; les 1,44 M de paramètres spécialistes donnent −0,002 pt test. **La capacité ajoutée n'est pas exploitée.**
2. **Initialisation — non bloquante mais mal alignée.** Portes à 0 : logits identiques au socle à l'init
   (`max|delta| = 0.0`). Au pas 1, seules les portes reçoivent du gradient (1 élément non nul pour mémoire,
   MLP, routeur ; 0 pour `neuron_gain`) car la porte nulle coupe le chemin vers l'intérieur des branches ;
   dès le pas 2, tous les internes sont entraînés (mémoire 3 074/3 074, MLP 9 457/9 457, routeur 2 406,
   `neuron_gain` 6 790 éléments). Les portes finales sont : clé −0,005 (plage −0,011 à +0,002), mémoire
   0,018 (−0,078 à +0,073), MLP 0,113 (0,111 à 0,118), spécialistes 0,003 (−0,071 à +0,043). L'init à 0 ne bloque
   donc pas durablement les gradients ; en revanche, avec un résidu initialement nul, la perte LM n'a presque
   aucune raison d'ouvrir les portes clé/mémoire/spécialistes, et le MLP est la seule qui s'ouvre franchement.
3. **Gradients — ils passent, mais le débit est très inégal.** Conjoint pas 600 (norme moyenne 3 graines) :
   socle 0,498 ; clé 0,0091 ; mémoire 0,0401 ; MLP 0,0311 ; routeur/mix 0,0069 ; `neuron_gain` 0,000118.
   Gelé pas 400 : clé 0,0086 ; mémoire 0,0153 ; MLP 0,0660 ; routeur 0,0033 ; `neuron_gain` 0,000132.
   Aucun groupe n'est mort (tous reçoivent du gradient et évoluent entre pas 1 et la fin), mais le socle reçoit
   54× à 4 200× plus de gradient que les ponts internes ; le routage top-8 est discret (les index choisis ne sont
   pas différentiables, seuls les poids softmax des candidats retenus, `out_mix`, le gain et la porte contexte le sont) ;
   par pas, seuls ~6 700 éléments du gain de 1,43 M ont un gradient non nul (routage creux). **Ce n'est pas
   « les gradients ne passent pas », c'est « les gradients des spécialistes/routeur sont trop faibles et trop
   creux pour apprendre une fonction utile »**, et la CE auxiliaire (poids 0,1) ne pousse `task_probs` qu'à 21,8 %
   d'exactitude contre 10 % au hasard.
4. **La brique elle-même — spécialistes inertes, clé utile à la sélection, mémoire légèrement utile en val, MLP actif mais mixte.**
   Les spécialistes (1,44 M paramètres, banque 2,9 Go) : porte ≈ 0,003, gain moyen 0,0095, gradient 1,2e-4,
   ablation −0,002 pt test / 0,000 val. La brique clé : 18,02 % → 9,64 % de sélection sans elle, mais 0,000 pt bpc
   pour son résidu ; sa partie `task_probs` est le vrai mécanisme de sélection. La mémoire Titans : gradient
   réel (0,040) et +0,084 pt de val_sub sans elle, mais test nul et porte de signe instable. Le MLP : seule
   porte stable et forte (0,113) ; +0,095 pt de val_sub sans lui, mais −0,106 pt de test (retirer le MLP
   améliore le test), donc bénéfice non confirmé.
5. **La liaison — elle fonctionne seule sur socle figé, mais est diluée par le réentraînement conjoint.**
   Sur socle figé, les 4 ponts donnent un gain cohérent sur les 3 graines : −0,0142 bpc val_full, −0,0091 bpc test,
   +6,16 pts de sélection. En conjoint, retirer tous les ponts donne +0,184 pt val_sub (les ponts aident encore
   un peu en val) mais −0,107 pt test (les ponts coûtent un peu en test). L'apport propre du couple
   ponts+briques par rapport au contrôle sans ponts est −0,0008 bpc val_full / −0,0015 bpc test, non significatif.
   Hypothèse causale retenue : la liaison n'est pas bloquée par un problème de forme ou d'initialisation
   (les gradients circulent dès le pas 2, le MLP s'ouvre à 0,11), mais par **l'objectif et la dynamique
   d'optimisation** : la LM se minimise très bien en modifiant le socle (0,5 M paramètres, gradient 10–4 000×
   supérieur), rien dans la perte ne récompense le routage ou l'activation des spécialistes, et la perte auxiliaire
   de tâche est trop faible (0,1) et trop peu précise (21,8 %) pour créer une pression de communication.
   Le réentraînement conjoint, tel que configuré (lr 1,5e-3 sur tout, 600 pas), laisse donc le socle absorber le gain.

## 7. Ce qui améliore / ce qui fait tomber le score / ce qui reste à faire

**Ce qui améliore (mesuré) :**
- Les 600 pas supplémentaires sur le socle réel : −0,0278 bpc test / −0,0472 val_full vs base (contrôle sans ponts).
- Les ponts seuls sur socle figé : −0,0091 bpc test / −0,0142 val_full, sélection 11,27 % → 17,43 % (3/3 graines).
- La condition de tâche apprise dans le pont clé + le routeur appris : sélection jusqu'à 18,02 %, mais sans effet bpc.
- La mémoire Titans liée : ~+0,0008 bpc de val_sub (petit, test non significatif).

**Ce qui fait tomber le score (mesuré) :**
- Ne pas faire les 600 pas supplémentaires : c'est le plus grand écart de toute l'étude (+2,78 pts test / +4,72 val_full
  pour le socle de base contre le contrôle ; +2,93 / +4,80 contre le conjoint).
- Ne pas faire la phase conjointe après les ponts : +2,02 pts test / +3,38 val_full par rapport au gelé.
- Garder le MLP en conjoint : +0,106 pt test (mais −0,095 pt val_sub) ; garder tous les ponts : +0,107 pt test
  (mais −0,184 pt val_sub). Effets dans le bruit du test (σ = 0,445 pt).
- Retirer le pont clé, la condition de tâche ou le routeur : la sélection chute de 18,02 % à 9,6–9,9 % (le bpc ne bouge pas).
- Les spécialistes, les compteurs et le résidu clé ne font ni monter ni tomber le bpc de façon mesurable.

**Ce qui reste à faire (priorités pour une vraie amélioration) :**
1. **Donner une pression réelle aux liaisons** : augmenter le poids de la supervision de routage (0,1 → 1,0 ou plus),
   superviser directement la tâche cible du routeur (pas seulement `task_probs` via `y%10`), rendre le top-8
   différentiable (Gumbel/straight-through) pour que `q`, les échelles et les spécialistes reçoivent un gradient utile ;
   sinon le routeur reste à 22 % d'exactitude et les spécialistes ne servent à rien.
2. **Changer la dynamique conjointe** : lr distincts (socle plus lent, ponts plus rapides), ou alterner
   gel/dégel, ou entraîner les ponts plus longtemps (≥ 1 000–2 000 pas) sur socle figé avant d'ouvrir le socle ;
   et toujours comparer au contrôle « socle seul, mêmes pas, mêmes lr » — sans lui, on attribuerait à tort le gain aux ponts.
3. **Réduire/remplacer la brique spécialiste coûteuse** : 1,43 M de gains quasi nuls et 2,9 Go de banque pour
   −0,002 pt test ; tester un mélange dense entraînable de petite taille ou un adaptateur de sortie par spécialiste
   avant de conserver cette architecture.
4. **Agrandir l'évaluation** : le test actuel (40 phrases, 550 tokens) a σ = 0,0045 bpc (0,45 pt), plus grand que
   tous les deltas d'ablation ; passer à un test plus large et évaluer `val_full` pour chaque ablation.
5. **Plus de graines + courbe de validation** : 3 graines suffisent à voir la tendance, pas à trancher des deltas
   de 0,001 bpc ; viser 5–10 graines et le suivi val_full toutes les 100 pas pour voir si les ponts survivent
   au-delà de 600 pas conjoints.
6. Tester le moteur d'étapes (`etapes`) avec l'ordre exact documenté ici si l'on veut automatiser les phases.

## 8. Reproductibilité et fichiers

Tout est dans `agents/assemblage-v2/` (checkpoints, corpus brut et caches sont dans `work/`, ignoré par git) :
- `src/common.py` (chemins, tokenizer, évaluations bpc/test, `MemoryGuard` 5,80 Gio) ; `src/make_tokenized.py` ;
  `src/base_train.py` (socle 2800 pas) ; `src/swarm_v2.py` (état spécialiste compact + banque dense) ;
  `src/v2_model.py` (ponts et ordre exact des additions) ; `src/train_v2.py` (gelé + conjoint, 3 graines en fork) ;
  `src/control_base.py` (contrôle socle + 600 pas sans pont) ; `src/ablate.py` (10 ablations × 3 graines) ;
  `src/aggregate.py` (agrégats, deltas appariés, comparaisons au contrôle).
- `vendor/socle_e1/pulse/` (socle `socle-e1` vendoré) ; `vendor/titans_memory.py` (Titans `memoire-titans-ttt`).
- `assets/e10_bpe1024.json`, `assets/e10_bpe1024_oov.json`, `assets/e10_test_phrases.csv`.
- `mesures/seed{0,1,2}.json` (métriques complètes, gradients par groupe, portes, sélection, RSS, temps) ;
  `mesures/ablations.json` (par graine + agrégats) ; `mesures/controle_socle.json` + `controle_socle_s*.json` ;
  `mesures/resume.json` (synthèse et deltas appariés).
- `launch.sh` : pipeline complet (à adapter au venv local ; sur cette VM le venv a été copié dans tmpfs `/run/lock/venv`
  parce que le disque partagé était saturé par un autre locataire — contournement d'infrastructure, sans effet sur les calculs).

Temps mesurés (1 thread/graine, 3 graines en parallèle par fork) : base ≈ 850 s/graine (RSS 0,73 Gio) ;
gelé ≈ 110 s + conjoint ≈ 223 s par graine (RSS max 3,67 Gio) ; ablations ≈ 60 s (RSS 3,35 Gio) ;
contrôle ≈ 176 s (RSS 0,70 Gio).
