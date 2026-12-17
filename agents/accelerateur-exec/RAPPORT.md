# Accélérateur d'entraînement P.U.L.S.E. — palier 10.1 / style palier 2

## Verdict : **partiel** (vitesse gagnée mesurée, identité bit à bit prouvée, pas de « beaucoup plus rapide »)

- **Identité bit à bit : réussie** sur tout ce qui est mesuré : 50 pas réels complets (pertes, normes de gradient, hash modèle, hash optimiseur, hash gradients), reprise 25+25, 2 pas de la boucle style palier 2 (accumulation 8×8, rejeu 20 %, distillation), évaluations val 512 fenêtres, test40, test_large (24 827 jetons), test_ext (462 phrases, 40 620 jetons).
- **Accélération : 1,24×** en médiane murale et CPU sur 40 pas mesurés en blocs alternés ABBA (665 → 538 ms/pas), **1,24×** en total (27,43 → 22,04 s), **1,27×** sur la boucle style palier 2 (16,87 → 13,30 s pour 2 pas), **1,12×** en évaluation val 512 fenêtres (11,81 → 10,55 s).
- **RAM : pas de hausse significative** (pic ~0,50–0,59 Gio selon les runs, très loin de la garde 5,80 Gio ; pic du processus benchmark A/B 0,516 Gio ; palier 2 : 0,554 → 0,543 Gio).
- **Disque :** aucun poids, corpus, `__pycache__` ni `.so` poussé ; checkpoints identiques avant/après (7 327 613 octets), corpus `e10_tok.pt` 82 096 349 octets non modifié.
- **Pourquoi « partiel » et pas « beaucoup plus rapide » :** ~95 % du temps d'un pas est dans les calculs du modèle (GEMM/GELU de l'adapter, synchronisation CTM, DeltaNet, tête/CE, rétropropagation) ou dans l'optimiseur recette. La règle « aucun compromis sauf la vitesse, résultats identiques au bit près » interdit les fusions qui changent l'ordre des réductions flottantes, `torch.compile`/`trace` (plus lents ici), le chunking de l'adapter (bits différents), les noyaux C (aucun compilateur disponible) et un noyau CTM dédié (exact isolé mais change l'ordre d'accumulation des gradients dans le modèle complet). La couche livrée supprime le surcoût de la boucle DeltaNet (128 pas Python/autograd) et la gestion marginale ; le reste est le calcul du modèle lui-même.

Le run long palier 2 en cours (`work10/agents/etape10-palier2/work/run_palier2/`) n'a **pas** été touché : aucune écriture, arrêt ou modification. Tous les essais ont tourné sur 1 thread (`torch.set_num_threads(1)`), un seul processus lourd à la fois.

---

## 1. Couche ajoutée (séparée, activable par drapeau)

Code : `src/accelerateur.py`. Aucun fichier de `vendor/socle_e1/pulse/` n'est modifié.

- **`DeltaLoop`** : fonction autograd dédiée pour la boucle `DeltaNetMemory` (T = 128). Mêmes formules, mêmes opérations élémentaires, même ordre d'accumulation des gradients que la boucle PyTorch d'origine ; tampons temporaires réutilisés. C'est le seul gain de temps significatif. Activation : `acc.activer_modele(model)` ou le gestionnaire de contexte `Accelerateur(model, delta=True, ctm=True)` (méthodes posées sur l'instance ; `desactiver_modele` restaure l'original).
- **`ctm_forward_accel`** : calcule exactement les mêmes sorties utiles que `CTMCore.forward`, sans construire la pile morte `synchronization` (l'original la calcule puis la retire du dict quand `return_states=False`). Gain de temps non mesurable (dans le bruit), léger gain mémoire ; conservé car bit-exact.
- **`FluxLots`** : arène de lots préallouée remplie en place (indexation groupée), mêmes offsets et mêmes générateurs que `pulse.tokenizer.token_batch`. Mesuré : 0,18 → 0,11 ms/appel (verifier), 0,32 → 0,24 ms dans une autre mesure bruyante — soit ~0,1 ms sur ~540 ms, négligeable mais bit-exact.
- **`evaluer_val` / `evaluer_phrases`** : fenêtres val et phrases préparées une fois (cache), mêmes lots, même ordre de réduction et mêmes métriques que `palier101.evaluate_val_batched` / `evaluate_phrases_batched`. Le gain d'évaluation vient du forward accéléré (`DeltaLoop` sans sauvegarde d'états quand pas de gradient) et du cache (~0,11 s de construction).
- **`sauver_atomique`** : sauvegarde temporaire + `os.replace`, utilisée pour les checkpoints et la reprise.
- **`PicRSS`** : garde 5,80 Gio et mesure du pic RSS.

## 2. Ce qui gagne, ce qui ne gagne pas, ce qui reste

### Gagne (mesuré)
| Élément | Effet mesuré |
|---|---|
| `DeltaLoop` (boucle DeltaNet) | ~50 % du bloc delta, ~100–130 ms/pas gagnés sur le pas complet |
| Lots `FluxLots` | ~0,07–0,07 ms/appel (0,18→0,11 ms ; anecdotique) |
| Évaluation cache + forward accéléré | 11,81 → 10,55 s pour 512 fenêtres (1,12×) ; test_ext 8,55 → 8,04 s |
| Checkpoint atomique | 7,3 Mo, ~36–48 ms sauvegarde, ~48 ms relecture (inchangé) |

### Ne gagne pas / rejeté (avec preuves)
- **`SyncLoop` (noyau custom pour `SynchronizationState`)** : exact isolément (sortie + gradient z identiques, max diff 0,0 sur z/go capturés du modèle), mais **rejeté** car sur le modèle complet il change l'ordre d'accumulation des gradients amont : perte au pas 2 `3.628741979598999` (référence) vs `3.62874174118042`, hash poids `cf0eb68b1a3e54bc` vs `c47db7e45a7fbbce`. Sonde conservée : `src/sondes/probe_sync.py`.
- **AdamW `fused=True`** : plus rapide (4,1–4,9 ms/pas contre ~12,9–15,9 ms en step seul), bit-identique sur 50 pas d'entraînement réel du socle (hash `1efcef0c…` égal) et sur formes réelles à gradients fixes. Mais l'équivalence n'est pas universelle : sur un vecteur 1000 de test, `wd=0` diverge de `3,7e-9` en 50 pas (`mesures/sondes_fused_vecteur1000.json`) ; `wd=0,01` reste exact sur ce test. Gain ~11 ms/pas (~2 %), risque long terme non prouvé → **non retenu**, optimiseur AdamW par défaut conservé (chemin d'origine). `foreach=True` reste bit-exact sur les tests mais gain nul/bruité → non retenu.
- **`torch.compile` / `torch.jit.trace`** : bit-égaux mais plus lents que le mode eager dans les sondes précédentes ; `torch.jit.script` échoue (`Unknown type name 'dict'`). Aucun compilateur C (`cl`, `gcc`, `g++`, `clang` absents, pas de CUDA) → pas de noyau compilé possible.
- **Chunking de l'adapter** (64–512, 1024) : bits différents sur sorties/gradients → rejeté.
- **Kernel CTM dédié** : même limitation d'ordre d'accumulation que `SyncLoop` dans le modèle complet → rejeté.

### Ce qui reste
- **Au modèle (~98 % du pas)** : adapter 4842 (GEMM + GELU), CTM/synchronisation, DeltaNet optimisé, n-gram, refine, head + cross-entropy, rétropropagation. Ventilation de référence (médianes, ms) : lot 0,32 ; `zero_grad` 0,51 ; **avant 197,7** ; perte CE 10,2 ; **arrière 421,7** ; clip 2,1 ; AdamW 11,4 ; total 640,6 (somme des médianes indépendantes 643,9 ; total mesuré du run 659,1 ms/pas). Ventilation accélérée (run séparé non entrelacé, donc indicative et soumise à la charge CPU des autres jobs) : lot 0,24 ; `zero_grad` 1,47 ; avant 186,3 ; CE 5,1 ; arrière 378,0 ; clip 2,5 ; AdamW 14,7 ; total 588,9 ms. La mesure de référence pour le gain est le protocole A/B entrelacé ci-dessous.
- **À la gestion** : lot ~0,1–0,3 ms, `zero_grad` ~0,5 ms, clip ~2 ms, sauvegarde checkpoint ~36–48 ms (à amortir, ex. 1 checkpoint/50 pas ≈ 0,8 ms/pas), construction fenêtres val ~0,11 s par évaluation ; soit ~3–4 ms/pas hors optimiseur/checkpoint (< 0,7 %). L'optimiseur (11–15 ms/pas) est dans la recette (AdamW) et n'est pas changé.

## 3. Référence mesurée (`mesures/reference.json`)

Conditions : base `work/repo/agents/etape10-exec/work/base/base_s0.pt`, lexique `e10_tok.pt`, lot 8, seq 128, lr 3e-3, AdamW wd 0,01, clip 1,0, graine 0, pas réels 1..50, 1 thread, Python 3.12.10 / torch 2.15.0+cpu / 8 CPU logiques visibles.

- Run 50 pas : **33,02 s**, médiane **659,1 ms/pas**, moyenne 660,4 ms ; **pic RSS 0,504 GiB** ; perte début 3,682584047317505, fin 3,7225899696350098 ; hash modèle `1efcef0c5a542da9e21acb3e6ae0119c17eb912798f72a87f6ea622cba4e416f`.
- Ventilation (12 pas, ms médians) : lot 0,32 ; `zero_grad` 0,51 ; avant 197,70 ; CE 10,23 ; arrière 421,66 ; clip 2,07 ; AdamW 11,36 ; total 640,6.
- Checkpoint : 7 327 168 octets ; sauvegarde 36,45 ms ; relecture 48,22 ms.
- Évaluation 512 fenêtres val : 9,93 s (`val_loss` 3,803180009126663, `val_bpc` 1,949645521110649) ; construction des fenêtres ~0,11 s.
- Disque : corpus `e10_tok.pt` 82 096 349 octets ; poids `base_s0.pt` non copié/poussé.

## 4. Preuves d'identité bit à bit (`mesures/verification.json`, `mesures/verification_eval.json`, `mesures/verification_pertes.csv`)

- **DeltaNet isolé** : sortie égale, gradient `x` égal, gradients de tous les paramètres égaux, `max_diff = 0.0`.
- **Lots** : `FluxLots` == `token_batch` (valeurs `x`, `y`, `yl`) sur les pas 1..20, 500, 2800.
- **Modèle complet, 50 pas réels** : les 50 pertes sont égales (`pertes_egales=True`), les 50 normes de gradient égales, hash modèle final identique `1efcef0c…` (même que le run de référence), hash état optimiseur identique, hash gradients finaux identique. Médianes de ce run : 631,5 ms (référence) vs 509,7 ms (accéléré), soit 1,24× ; pics RSS 0,587 vs 0,590 GiB.
- **Reprise** : checkpoint au pas 25 (7 327 428 octets, 30,7 ms), rechargé dans un modèle/optimiseur neuf puis 25 pas repris : pertes et normes des pas 26..50 égales à la suite continue, hashes modèle/optimiseur/gradients égaux ; 13,0 s pour la reprise (chargement inclus).
- **Évaluations** :
  - val 512 fenêtres : métriques bit-à-bit égales (`verification.json`) ; 9,64 s référence vs 9,22 s froid / 9,06 s cache chaud ; autres poids (50 pas) `val_loss` 3,80318… ;
  - test40 (40 phrases) : égal ; 0,13 vs 0,10 s ;
  - test_large (24 827 jetons) : égal ; 5,79 vs 5,40 s ;
  - test_ext (462 phrases, 40 620 jetons) : égal ; 8,55 vs 8,04 s.
  (Les BPC de contrôle `verification_eval.json` portent sur les poids finaux du benchmark A/B : test40 2,2068437078, test_large 1,9863009278, test_ext 1,9607552601, identiques avant/après.)
- **Palier 2** (`mesures/palier2_*.json`) : état initial `socle_r1_s0_init/state.pt` lu en lecture seule, phase conjointe, accumulation 8 micro-lots de 8, rejeu 20 % (pas global 4 frais, pas global 5 rejeu), KD poids 0,5, teacher figé, lr liaison 3e-3 / socle 3e-4, AdamW wd 0,01. Les 2 pas donnent `ce`, `kd`, `loss`, `grad_norm` strictement égaux (pas 4 : 3,6271068155765533 ; pas 5 : ce 3,5998817086219788, kd 0,00013732784827880096, loss 3,599950372546118, g 0,19543816149234772), hashes modèle `e0a10f65…`, optimiseur `e3ea07df…`, teacher `75cedae3…` égaux. Reprise 1 pas + 1 pas : pertes et hashes modèle/optimiseur égaux au run continu de 2 pas. (`hash_grads` est vide `e3b0c442…` dans les deux cas car la boucle palier 2 fait `zero_grad(set_to_none=True)` après le pas, comme dans `stages.py`.)

## 5. Avant / après (`mesures/avant_apres.json`, `mesures/avant_apres_pas.csv`)

Protocole : 2 états partis du même `base_s0.pt`, 2 pas d'échauffement, puis 4 blocs alternés ABBA de 10 pas chacun (40 pas mesurés par mode), même flux de lots/graines, 1 thread.

| Mesure | Référence | Accélérateur | Rapport |
|---|---|---|---|
| Médiane murale | 665,06 ms/pas | 538,15 ms/pas | **1,236×** |
| Médiane CPU | 640,63 ms/pas | 515,63 ms/pas | **1,242×** |
| Total mural (40 pas) | 27,432 s | 22,039 s | **1,245×** |
| Total CPU | 25,625 s | 20,766 s | **1,234×** |
| Pic RSS par bloc | 0,414 GiB | 0,462 GiB (un bloc ; processus 0,516) | stable, << 5,80 |
| Éval 512 fenêtres | 11,81 s | 10,55 s (cache chaud) | **1,119×** |
| Checkpoint final | 7 327 613 o | 7 327 613 o | identique |

Identité : pertes égales, hash modèle égaux (`095f015f…`), hash optimiseur égaux ; métriques val égales (`val_loss` 3,8074938356876373).

Palier 2 (2 pas, `mesures/palier2_ref.json` / `palier2_acc.json`) : 16,87 → 13,30 s (**1,268×**) ; pas 4 8,57 → 6,84 s, pas 5 8,30 → 6,46 s ; pic RSS 0,554 → 0,543 GiB ; checkpoint 11 179 151 octets, 52,6 ms de sauvegarde.

## 6. Commandes de reproduction

Depuis `work/repo/agents/accelerateur-exec` (les sorties de travail restent dans `work/`, ignoré par git) :

```bash
python src/mesurer_reference.py --steps 50 --ventilation-pas 12 --eval-val-windows 512
python src/verifier.py --steps 50 --eval-val-windows 512
python src/bench_avant_apres.py --blocs 4 --pas-par-bloc 10 --eval-val-windows 512
python src/verifier_eval.py
python src/bench_palier2.py --mode ref --steps 2 --ckpt-out work/palier2_bench/ckpt_ref_2.pt --sortie mesures/palier2_ref.json
python src/bench_palier2.py --mode acc --steps 2 --ckpt-out work/palier2_bench/ckpt_acc_2.pt --sortie mesures/palier2_acc.json
python src/bench_palier2.py --mode acc --steps 1 --ckpt-out work/palier2_bench/ckpt_acc_1.pt --sortie work/palier2_bench/acc_1.json
python src/bench_palier2.py --mode acc --steps 1 --ckpt-in work/palier2_bench/ckpt_acc_1.pt --sortie mesures/palier2_acc_reprise.json
python src/mesurer_reference.py --accelere --steps 12 --ventilation-pas 12 --eval-val-windows 128 --sortie mesures/ventilation_accelere.json
python src/sondes/rejets.py
python src/synthese.py
```

`bench_palier2.py` lit l'état `work10/agents/etape10-palier2/work/run_palier2/ckpt/socle_r1_s0_init/state.pt` en lecture seule et n'écrit que sous `work/repo/agents/accelerateur-exec/work/palier2_bench/`. Les scripts supportent nativement la reprise par `--ckpt-in` / `--ckpt-out` (checkpoint atomique) ; les runs de mesure sont courts (< 2 min), la reprise a été vérifiée sur 25+25 pas et 1+1 pas palier 2.

## 7. Limites

- La preuve bit à bit porte sur 50 pas complets + 25 pas de reprise + 2 pas palier 2 + évaluations ; elle n'a pas été rejouée sur les 400/600 pas complets ni sur les 50 h du run long, pour ne pas concurrencer le run en cours sur ce PC.
- Les mesures de temps sont sensibles à la charge des autres jobs ; le protocole A/B entrelacé ABBA limite ce biais, et les temps CPU confirment le ratio mural.
- L'évaluation complète val 4 085 fenêtres (~10 s par 512 fenêtres, donc ~80 s par passe) n'a pas été mesurée en entier ; la preuve porte sur 512 fenêtres régulières.
- Le gain de vitesse est réel mais modeste (1,24–1,27×) car l'essentiel du coût est le calcul du modèle, que la règle bit-exact interdit de réordonner.
