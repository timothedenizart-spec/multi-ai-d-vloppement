# Veille — couches expérimentales pour P.U.L.S.E. (21/12/2026)

**Mission** : trouver dans la littérature 2024–2026 des couches ou mécanismes expérimentaux qui augmentent l'intelligence du petit modèle P.U.L.S.E. (605 538 paramètres, BPE 1024, `d_model` 48, séquence 128) sans dépasser ~2 à 4× le coût par pas, idéalement près du coût actuel.
**Branche** : `freebuff/veille-couches-raisonnement`, créée depuis `freebuff/sprint-reconnaissance` (commit `6dfa134`).
**Méthode** : lecture des `RAPPORT.md` du dépôt (ponts, assemblage v6/v7, socle E1, système deux phases, SG-JEPA, wiki-couches, sprint-reconnaissance), recherche web avec vérification des liens, puis prototypes CPU 1 thread (≤ 5 min chacun) pour un premier signal mesuré. Aucun autre entraînement lourd n'a été lancé ni modifié ; le run lourd `systeme-deux-phases` n'a pas été touché.

**Mise à jour 2 (même jour)** : ajout des deux tests manquants (MoE fin, SDM/PKM jouet), d'un contrôle dédié à 500 pas, d'un test d'entraînement conjoint socle + pont pour l'attention, et d'un test de l'attention à 700 pas en socle gelé. Chaque run dure ≤ 5 min, 1 thread, un seul processus à la fois ; **aucune mesure de temps machine n'est utilisée** (une tranche d'entraînement tournait jusqu'à ~18h05).
**Mise à jour 3 (dernier pas, même jour)** : MoE top-1 porté à **6 graines**, contrôles de capacité (**dense 964** : même nombre de paramètres ; **base384** : même nombre de MACs), vérification d'arithmétique et de routage avec **test exécutable** (`src/test_moe_arith.py`), correction de l'erreur d'arithmétique top-2 signalée par l'évaluateur, liste d'intégration et critère exact pour le protocole complet v7 600 conjoints + 800 gelés (§4.9, §5, §5 bis, §5 ter).

**Convention de preuve** : *mesuré ici* = chiffre produit par nos scripts sur cette machine ; *littérature* = chiffre publié, non reproduit ici ; *estimation* = calcul ou extrapolation non mesurés. Une idée non prouvée reste une hypothèse.

---

## 0. Résumé pour décideur

Cinq propositions retenues (détail §2, classement §5) :

| Rang | Proposition | Effet visé | Params ajoutés | MACs forward | Résultat mesuré (contrôle apparié ; socle gelé sauf mention) |
|---|---|---|---|---|---|
| 1 | **MoE fin sur le pont** (partagé + 4 experts 192, top-1) | capacité à FLOPs constants | +56 260 (93 700 p pour le pont) | ×1,0004 (+240 MACs/jeton vs MLP 384) | **positif, majoritairement capacité** (6 graines, 400 pas) : vs base384 (même MACs) −0,00225 clean_large, −0,00249 clean_ext, −0,00267 val_sub256 (6/6 ; p ≤ 0,0015) ; vs dense964 (même nb de paramètres, 2,5× plus de MACs) encore −0,00084 / −0,00100 / −0,00132 (5/6, 5/6, 6/6 ; p = 0,036 / 0,023 / <0,0001) ; dense964 seul (capacité) vs base384 : −0,00141 / −0,00149 / −0,00135 (6/6) |
| 2 | **Pont d'attention causale multi-tête** | rappel par contenu, copie | +9 312 (+1,4 %) | ×1,034 (+21 552) | **nul** en gelé 400 pas (2 gr.) ; **nul en conjoint** (2 gr., 350 pas) : clean_large +0,00101 (0/2), clean_ext −0,00052 (1/2), val_sub256 −0,00059 (2/2) ; **nul à 700 pas gelés** : clean_large +0,00076 (0/2), clean_ext −0,00015 (2/2), val_sub256 −0,00075 (2/2) |
| 3 | **SDM / PKM jouet** (4 têtes, 256 cases, k=2) | état 12 288 valeurs (21× DeltaNet) | +8 168 | ×1,013 (+8 352 MACs/jeton) | **nul/négatif sur banc propre** (500 pas, 2 gr.) : clean_large +0,00019 (0/2), clean_ext +0,00023 (0/2), val_sub256 −0,00086 (2/2) |
| 4 | **Boucle du mixer + profondeur adaptative** | profondeur sans nouveaux poids | +~50–300 | ×1,017 par passe DeltaNet | **nul** (1 graine, 400 pas, 2e passe gelée) ; non testé au-delà (run > 5 min) |
| 5 | **Auto-distillation born-again** | signal d'entraînement | 0 | ×1,0 inférence ; +49 % entraînement mesuré | **nul** (1 graine, 400 pas) : clean_ext +0,00008, clean_large +0,00022, val_sub256 −0,00031 |

**Constat (MàJ 3)** : le **MoE fin top-1** est le seul gain reproductible du lot. À 6 graines, il bat le pont dense 384 (même nombre de MACs) de −0,00225 / −0,00249 / −0,00267 bpc (clean_large / clean_ext / val_sub256 ; 6/6 ; p ≤ 0,0015). **Mais le contrôle de capacité montre que ~60 % de ce gain vient des 56 260 paramètres ajoutés** : un simple pont dense élargi à 93 700 p (hidden 964, 92 544 MACs) gagne déjà −0,00141 / −0,00149 / −0,00135 vs base384 (6/6). À nombre de paramètres égal, le MoE garde un avantage modeste sur le dense 964 : −0,00084 clean_large, −0,00100 clean_ext (5/6 ; p = 0,036 / 0,023) et −0,00132 val_sub256 (6/6), avec 2,5× moins de MACs (37 104 vs 92 544). C'est donc un **gain réel de routage/architecture, qui s'ajoute à un effet de capacité majoritaire**. L'arithmétique et le routage sont vérifiés par test (`src/test_moe_arith.py`, 6 tests verts) : 93 700 p, 37 104 MACs/jeton, top-1 dur, sortie = partagé + p·expert(argmax), pas un mélange de poids. L'attention reste nulle sur les bancs propres, y compris avec le socle dégelé et entraîné conjointement (350 pas) et à 700 pas en socle gelé : le protocole « socle gelé » et la durée courte n'étaient donc pas les seules causes. Le SDM jouet (N=256) est neutre à légèrement défavorable sur banc propre et légèrement favorable sur `val_sub256` ; la 2e passe du mixer et la distillation restent nulles. Rien n'est testé à l'échelle du protocole complet ni sur 100 M jetons : ces signaux restent préliminaires.

---

## 1. État des lieux mesuré du socle (ce que les candidats doivent améliorer)

Chiffres mesurés dans ce dossier (`mesures/couts.json`, `mesures/profile_temps.json`) :

- **Paramètres** : socle 605 538 (`emb` 49 152, `memory` 18 772, `ctm` 57 569, `refine` 10 226, `norm` 96, `head` 50 176 lié à `ctm.readout`, `adapter` 469 722). Avec le pont dense 384 (`DenseBridgeMLP`, 37 440 p, bras de référence v7) : **642 978 p**.
- **Calcul forward** : 597 955 MACs/jeton pour le socle ; l'`adapter` (48→4842→48) en prend **77,7 %**. Le pont 384 ajoute 36 864 MACs (+6,2 %). L'attention causale à 2 têtes (L=128) ajouterait 21 552 MACs (+3,4 % sur v7).
- **Temps mural mesuré** (forward seul, batch 8×128, 1 thread, 12 répétitions, `profile_temps.json`) : v7 = 171,5 ms ; v7 + attention = 193,5 ms (**×1,13**) ; v7 + 2e passe DeltaNet = 251,2 ms (**×1,46**). Par étage : DeltaNet **58,0 ms** (boucle Python sur 128 pas), `memory` total 68,3 ms, `ctm` 21,0 ms, `adapter` 47,0 ms, n-gram 9,8 ms, pont MLP 4,7 ms, attention 8,6 ms, `refine` 2,6 ms, `head` 3,2 ms.
- **Conséquences** :
  1. Le coût d'ajout d'une couche n'est pas proportionnel au nombre de MACs : **la boucle Python de DeltaNet est le premier poste de temps du forward** (34 %), devant l'adapter (27 %). Boucler le mixer coûte cher en temps mural (+46 % par passe), alors que son coût en MACs est minuscule (+1,8 %). *Leviers gratuits* : algorithmes chunkwise pour DeltaNet (Yang et al., NeurIPS 2024, arXiv:2406.06484 : 5,5× à 13,7× plus rapide que la récurrence sur H100 ; transposable en PyTorch CPU par blocs de 16–32) ; sortie anticipée.
  2. Le socle **n'a aucune attention softmax** : seulement un état DeltaNet de 4 têtes × 12×12 = **576 valeurs** par séquence et un pooling n-gram local. Le rappel en contexte est sa faiblesse mesurée (E1 : 0/200 suites exactes tenues à l'écart, top-1 position 1 de 2,5–6,0 % contre 4,5 % pour un 4-gramme).
  3. Les gains de données sont encore nets sur le run long : `val_bpc_full` 1,8364 à 20k pas → 1,8025 à 40k pas (rapport `systeme-deux-phases`), donc le modèle n'est pas saturé. Le pont 384 donne −0,010748 bpc sur banc propre large et −0,010975 sur banc propre externe (**10/10 graines** sur les deux, rapport `assemblage-v7-propre`) ; élargir à 512 n'ajoute presque rien (−0,0007 large / −0,0003 ext, non significatif, 3 graines) et le gain s'amenuise en prolongeant (4 000 pas contre 800 pas : −0,0086 large / −0,0088 ext, 3/3).

**Implication pour le choix des couches** : viser (a) le rappel par contenu (attention), (b) la capacité de l'état mémoire (SDM/PKM), (c) la profondeur de calcul adaptative (boucle), plutôt que d'élargir encore le MLP dense du pont (déjà poussé à 512).

---

## 2. Cinq propositions retenues

### 2.1 Pont d'attention causale multi-tête (hybride attention + DeltaNet)

**Sources vérifiées**
- Hymba (NVIDIA, 2024, ICLR 2025) : https://arxiv.org/abs/2411.13676 ; code https://github.com/NVlabs/hymba ; article https://developer.nvidia.com/blog/hymba-hybrid-head-architecture-boosts-small-language-model-performance . Architecture à têtes hybrides parallèles (attention + SSM). Ablation à 300 M : le SSM seul obtient 19,23 en rappel contre 49,90 pour la variante hybride parallèle ; à 1,5 B, dépasse SmolLM2-1.7B de +1,02 % en moyenne, avec un cache KV réduit d'un ordre de grandeur et 2,79× de débit (littérature).
- Samba (Ren et al., Microsoft, arXiv:2406.07522) : https://arxiv.org/abs/2406.07522 ; code https://github.com/microsoft/Samba . SSM + attention à fenêtre glissante ; 3,73× de débit à 128k (littérature).
- Zamba2 (Zyphra, arXiv:2411.15242) : https://arxiv.org/abs/2411.15242 . Bloc Mamba2 partagé avec une attention partagée tous les 6 blocs (adaptateurs bas rang), 6× moins de cache KV (littérature).
- Gated DeltaNet (Yang et al., NVIDIA, ICLR 2025, arXiv:2412.06464) : https://arxiv.org/abs/2412.06464 . Les hybrides GDN + attention locale (H1/H2) sont les seules variantes à tenir les tâches de rappel, là où le mixer GDN seul s'effondre (littérature).
- Étude d'hybrides sur BabyLM 2025 : https://aclanthology.org/2025.babylm-main.27.pdf . Au-delà de 430 M jetons, les hybrides battent les non-hybrides ; à contexte court, les architectures séquentielles restent bonnes (littérature).

**Idée en 3 lignes**
1. P.U.L.S.E. n'a pas d'attention softmax : un état DeltaNet de 576 valeurs et un pooling n-gram suffisent au local, pas à la copie/induction sur 128 jetons.
2. Ajouter une couche résiduelle d'attention causale multi-tête (2 têtes × 24, RoPE, porte 48) après le pont dense : chaque jeton lit directement tout le passé par contenu.
3. L'état DeltaNet reste là comme résumé O(1) ; l'attention n'ajoute que 3,4 % de MACs.

**Pourquoi cela pourrait augmenter l'intelligence**
La littérature sur les hybrides est l'un des résultats les plus convergents de 2024–2026 : un mixer d'état (SSM ou DeltaNet) seul est faible sur le rappel par contenu, et l'ajout de quelques têtes d'attention suffit à combler cet écart (Hymba : 19,23 → 49,90 en rappel à 300 M). C'est exactement la faiblesse mesurée de P.U.L.S.E. (0/200 suites recopiées exactement). L'attention est ici le seul mécanisme qui donne un accès direct par contenu sur les 128 jetons, donc la copie et l'induction de motifs.

**Coût estimé par pas**
- Paramètres : **+9 312** (qkv 48→144 sans biais : 6 912 ; sortie 48→48 : 2 352 ; porte 48) → 652 290 p (+1,4 %).
- FLOPs : **+21 552 MACs/jeton à L=128** (proj. 6 912 + QK/AV 12 288 + sortie 2 304 + porte 48) → **×1,034** sur v7 (×1,036 sur socle).
- Temps mural (mesuré, forward batch 8×128, 1 thread) : **+8,6 ms**, soit **×1,13** sur le forward de v7. En entraînement sur 400 pas, temps cumulé identique au contrôle (270,6 s contre 271,5 s, 2 graines : surcoût dans le bruit).
- Mémoire : scores (B, 2, L, L) = 1,05 Mo à B=8, L=128 ; 13,2 Mo à L=455 (phrases longues d'éval), sans gradient ; +37 Ko de poids. Pas de cache KV (recalcul complet à chaque pas d'inférence).

**Intégration concrète au socle**
- Nouveau module `CausalAttnBridge(d_model=48, n_heads=2, RoPE max_len=1024)`, **9 312 p** : `qkv = Linear(48, 144, bias=False)`, reshape `(B, L, 3, 2, 24)`, RoPE sur q et k, `scores = q kᵀ / √24` masqués causalement, softmax, `y = attn · v`, `out = Linear(48, 48)` (poids ×0,5 à l'init), `gate` vecteur 48 initialisé à 0,1.
- Branchement dans le pont, après le MLP dense : `h = h + self.mlp(h); h = h + self.attn(h)` avant `ctm`, `refine`, `adapter`, `head` (variante `attn` de `src/proto_attn.py`). Alternative : dans le tronc entre `memory` et `ctm`.
- Tenseurs : `h (B, L, 48)` → `qkv (B, L, 144)` → `(3, B, 2, L, 24)` → `scores (B, 2, L, L)` → `y (B, L, 48)`.
- Position : RoPE est la seule information de position apprise (le socle n'en a pas d'autre) ; `max_len=1024` couvre les phrases d'éval (jusqu'à 455 jetons).
- À terme : entraîner conjointement le socle et l'attention (le protocole gelé ne laisse apprendre que 9 k p).

**Risques**
- Redondance avec DeltaNet + n-gram : sur 128 jetons, le 4-gramme local capte déjà une partie du contexte immédiat.
- **Résultat mesuré nul en BPC** (§4.1) : l'attention n'apporte rien en 400 pas gelés ; le BPC ne mesure pas la copie, et le protocole ne permet pas au socle d'apprendre à s'en servir.
- Coût quadratique en L pour les phrases longues (négligeable ici : 21k→53k MACs/jeton à L=455).
- Un seul bloc d'attention dans un réseau de 4 modules séquentiels + adapter : l'effet pourrait être noyé.

**Test minimal (≤ 5 min, CPU 1 thread, apparié)**
- Fait : `src/proto_attn.py --variant attn`, 2 graines (0, 1), 400 pas, socle gelé identique, lots 2801..3200, même lr, même init de pont ; contrôle = JSON commités `sprint-ponts/.../arm_base384_s{0,1,2}.json`. Durée : 147 s + 149,5 s ≈ 4,9 min. Critère principal : banc propre externe (232 phrases, 10 818 jetons).
- **MàJ 2 — dégel et plus de pas** : entraînement conjoint socle + pont (2 graines, 350 pas, §4.6) et socle gelé à 700 pas (2 graines, §4.7). Le dégel améliore les deux bras d'environ 0,03 bpc, mais l'attention ne garde aucun avantage sur `clean_large` (+0,00101, 0/2) et reste neutre sur `clean_ext` (−0,00052, 1/2). À 700 pas en socle gelé : `clean_large` +0,00076 (0/2), `clean_ext` −0,00015 (2/2, SE 0,00008), `val_sub256` −0,00075 (2/2) ; la porte d'attention baisse encore (0,043 contre 0,055 à 400 pas, init 0,1). Plus de pas ne change pas le verdict.
- À faire ensuite (plus sensible) : banc de copie/rappel en contexte identique à E1 (suites tenues à l'écart) et entraînement conjoint long (≥ 4 000 pas, 3 graines).

---

### 2.2 Sparse Delta Memory (SDM) / mémoire à clés-produit

**Sources vérifiées**
- Sparse Delta Memory (Meta, NeurIPS 2026) : https://arxiv.org/abs/2607.07386 (HTML : https://arxiv.org/html/2607.07386) ; code officiel https://github.com/facebookresearch/sparse-delta-memory ; article https://lcabannes.github.io/sdm-blogpost/ .
  - À 1,4 B, iso-FLOPs : NLL texte 2,654 vs GDN 2,683 vs FullAttn 2,660 ; RULER moyen 31,2 vs GDN 20,0 vs FullAttn 32,5.
  - À 8 B : NLL 2,253 vs GDN 2,298 vs FullAttn 2,285 ; RULER 50,2 vs 34,2. État ~4 000× plus grand que GDN ; entraînement **1,49× plus lent** que GDN ; effets mixtes selon les tâches (RULER fwe 35,6→12,3 à 1,4 B ; BoolQ 74,98→67,13 à 8 B).
  - **Implémentation** : existe, mais **CUDA/Triton, Linux, GPU NVIDIA uniquement, licence CC-BY-NC 4.0, pas de chemin CPU** → réimplémentation PyTorch CPU nécessaire (non fournie ici).
- Product-Key Memory (Lample et al., NeurIPS 2019) : https://arxiv.org/abs/1907.05242 ; carnet de référence https://github.com/facebookresearch/XLM/blob/main/PKM-layer.ipynb ; version communautaire https://github.com/lucidrains/product-key-memory . Un modèle 12 couches + PKM dépasse le même modèle 24 couches, presque 2× plus rapide à l'inférence (littérature).
- Memory Layers at Scale (Berges et al., Meta, ICML 2025) : https://arxiv.org/abs/2412.09764 ; code https://github.com/facebookresearch/memory . Battent les modèles denses à >2× le calcul et les MoE à calcul et paramètres égaux, surtout sur les tâches factuelles ; jusqu'à 128 B de paramètres mémoire (littérature). Code de recherche orienté GPU/Lingua.

**Idée en 3 lignes**
1. Remplacer (ou doubler) la mémoire DeltaNet du socle — un état dense de 4 têtes × 12×12 = 576 valeurs — par une table explicite de N cases par tête, adressée par clés-produit et mise à jour par la règle delta gated sur les k cases sélectionnées.
2. Exemple à l'échelle P.U.L.S.E. : 4 têtes, N=1024 cases, d_v=12 → **49 152 valeurs d'état** par séquence (0,19 Mo en fp32, ×85), clés-produit 2×32×6 par tête, k=4 cases lues/écrites par jeton.
3. La lecture et l'écriture ne touchent que k cases : le calcul par jeton reste quasi constant, seule la mémoire d'état grandit.

**Pourquoi cela pourrait augmenter l'intelligence**
L'état du socle (576 valeurs) est minuscule (2,5 % de la taille de l'embedding) et le modèle échoue en copie hors échantillon. SDM montre qu'à calcul et paramètres égaux, élargir l'état par adressage épars améliore le rappel long (RULER 20,0 → 31,2 à 1,4 B) et même la NLL de texte court (2,683 → 2,654). PKM/Memory Layers montrent qu'une mémoire à clés-produit ajoute de la capacité factuelle à coût de calcul négligeable. Avec 100 M jetons d'entraînement, la capacité de stockage devient un candidat sérieux au goulot d'étranglement, sans toucher à l'adapter (77,7 % des MACs).

**Coût estimé par pas**
- État : **+48 576 valeurs** (49 152 − 576) par séquence et par couche, soit 0,19 Mo fp32 ; ×B avec gradients (≈ 1,5 Mo pour B=8) ; réinitialisé à chaque séquence (ou M0 appris : +49 152 p, +7,6 %).
- Paramètres appris : clés-produit 1 536 (4 têtes × 2 × 32 × 6), q 2 304, v 2 304, α/β 392, sortie 2 352, porte 48 ≈ **+8 900 p** (+1,4 %), hors M0.
- FLOPs : ~9 000–10 000 MACs/jeton (scores de clés 1 536, lecture/écriture k=4 × 12 × 4 têtes × 2 = 384, projections ~7 000) → **×1,01–1,02** sur v7 ; mais opérations `topk`/`gather`/`scatter` sur 1024 cases → **memory-bound**.
- Temps mural CPU : non mesuré ; la boucle Python existante de DeltaNet coûte déjà 58 ms/forward ; SDM ajouterait l'adressage k cases par pas → **estimation ×1,05–1,2** (à mesurer).
- Mémoire : +0,19 Mo d'état par séquence (négligeable) ; pas de cache.

**Intégration concrète au socle**
- Module `SDMBridge(d_model=48, n_heads=4, d_k=12, d_v=12, n_slots=1024, top_k=4)` : `h (B, L, 48)` → q, v, α, β par tête ; pour chaque pas t (boucle identique à `DeltaNetMemory.forward`) : scores produit `s_i = κ1[i/32]·κ1(q) + κ2[i%32]·κ2(q)` sur les 1024 cases (somme de deux tables de 32 vecteurs de dim 6), `topk(k=4)`, `w = softmax(s_sel)`, lecture `r = Σ w_j M[i_j]`, écriture delta gated `M[i_j] ← λ M[i_j] + β (v − M[i_j])` (avec λ = α), sortie `out(h) + r` projetée et portée 48 init 0,1.
- Branchement : soit `SDMBridge` résiduelle après `memory` (socle gelé, seules clés/projections apprennent), soit remplacement de `memory.delta` dans un nouveau socle entraîné conjointement (recommandé : les clés ont besoin de beaucoup plus que 400 pas pour se répartir).
- Option M0 : matrice 4×1024×12 apprise et initialisée à petite échelle (le papier : NLL code 0,845 → 0,822 et RULER 28,0 → 31,2 à 1,4 B grâce à M0).
- Réimplémentation CPU à écrire (le code officiel ne tourne pas ici) : ~80–120 lignes PyTorch, avec test d'équivalence numérique sur petites tailles (N=16) avant tout entraînement.

**Risques**
- **Pas d'implémentation CPU fournie** ; réimplémentation à valider (le top-k non différentiable ne propage le gradient que vers les cases choisies, comme dans le papier).
- **À contexte 128 jetons, l'avantage long-contexte de SDM ne s'exprime pas** : les gains RULER sont mesurés à 4k–131k jetons. Seul l'effet « capacité d'état » sur 128 jetons est attendu, peut-être modeste.
- Cases mortes / effondrement de l'adressage si les clés ne se diversifient pas (initialisation, taux d'utilisation à surveiller).
- Effets mixtes publiés (RULER fwe −23,2 pts à 1,4 B, BoolQ −7,85 pts à 8 B) ; NLL gagnée à 1,4 B : −0,029 seulement.
- Le protocole gelé à 400 pas est inadapté (les clés n'ont pas le temps d'apprendre) ; il faut un entraînement conjoint plus long, donc hors des 5 min de test.

**Test minimal (≤ 5 min, CPU 1 thread, apparié)**
1. *Test synthétique de rappel associatif* (le plus sensible, ~2–3 min) : 8 paires clé→valeur dans 128 jetons, prédire la valeur quand la clé réapparaît ; comparer `DeltaNetMemory` (576 valeurs) à `SDMBridge` (49 152 valeurs), même d_model, 3 graines, 200 pas, accuracy top-1 sur les positions requête.
2. *Puis* protocole apparié base384 : `SDMBridge` (porte 48) vs `base384`, 2 graines × 400 pas ≈ 5 min (signal probablement sous-estimé car clés gelées).

**Résultat mesuré (MàJ 2)** — SDM jouet CPU (`src/proto_sdm.py`) : 4 têtes, 256 cases/tête (clés-produit 16×16), top_k=2, delta gatee, **12 288 valeurs d'état** (49 152 octets fp32 par séquence, ×21 vs DeltaNet), 8 168 p, **8 352 MACs/jeton** (+1,32 % sur v7 ; `mesures/couts_variantes.json`). 500 pas, socle gelé, 2 graines, contrôle dédié `base384@500` (mêmes 500 pas, même init MLP, lots 2801..3300) : `clean_large` +0,000189 (0/2), `clean_ext` +0,000230 (0/2), `val_sub256` −0,000864 (2/2, p=0,21). Porte SDM |g| moyen 0,088–0,093 (init 0,1), porte MLP ~0,18. Chaque run : 265 s (≤ 5 min). **Verdict : nul/négatif sur banc propre, petit mieux sur val_sub256.** L'état testé (12 288 valeurs) est 4× plus petit que l'exemple N=1024 de la proposition (49 152 valeurs) et le protocole est gelé : le potentiel long contexte de SDM n'est pas évalué ici.

---

### 2.3 Boucle du mixer avec profondeur adaptative (MixerLoop / Ouro)

**Sources vérifiées**
- Huginn (« Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach », Geiping et al., 2025) : https://arxiv.org/abs/2502.05171 ; poids https://huggingface.co/tomg-group-umd/huginn-0125 . Modèle récurrent de 3,5 B, 800 B jetons, jusqu'à 64 pas de récurrence à l'inférence, « jusqu'à un chargement de calcul équivalent à 50 B de paramètres » sur des tâches de raisonnement (littérature).
- Ouro / LoopLM (ByteDance, 2025) : https://arxiv.org/abs/2510.25741 ; code https://github.com/rkstgr/LoopLM ; site https://ouro-llm.github.io/ . Pile partagée appliquée 4×, **porte de sortie apprise par pas** et régularisation d'entropie pour allouer la profondeur ; 1,4 B et 2,6 B, 7,7 T jetons ; le 1,4 B égale ou dépasse Qwen3-4B sur BBH, GSM8K, MATH500 ; le gain augmente avec le nombre de pas à l'inférence (littérature).
- MixerLoop (2026) : https://arxiv.org/abs/2608.18230 . Boucler **le mixer** (DeltaNet gated) et appliquer le FFN une seule fois ; dépasse la boucle complète (FullLoop) en CORE à 15 M et 110 M de paramètres ; à 110 M, conserve **41,5 %** du gain CORE tout en réduisant de **45,9 %** les FLOPs de projections du backbone récurrent (littérature). Pas de code trouvé.
- Iso-depth scaling (Schwethelm et al., NeurIPS 2026 Spotlight) : https://arxiv.org/abs/2604.21106 ; code https://github.com/kschwethelm/looped-lm-scaling . À calcul égal, une couche récurrente vaut ≈ 0,46 couche unique (φ=0,46) ; BPTT tronqué → 0,38 ; hyper-connections → 0,65 (littérature). **Avertissement fort.**
- Loop Before You Leap (BabyLM 2026) : https://arxiv.org/abs/2611.06206 ; https://aclanthology.org/2026.babylm-main.43/ . À budget de 100 M mots, 3 graines, texte seul, une pile de 12 couches répétée 4× dépasse le Transformer standard de 48 couches de **+5,4 points BLiMP** à calcul d'inférence égal (littérature). Régime de données limitées proche de P.U.L.S.E.
- Hyper-Connections : https://arxiv.org/abs/2409.19606 (littérature).

**Idée en 3 lignes**
1. Boucler R = 2 à 4 fois un bloc partagé (mixer DeltaNet, puis pont MLP) avant `ctm`/`refine`/`adapter`, avec un plongement d'étape `e_r ∈ R^48` ajouté à l'entrée de chaque passe et une porte de sortie `λ_r` apprise par jeton.
2. Superviser chaque passe (tête `head` réutilisée sans l'adapter, ou petite tête auxiliaire) et régulariser l'entropie des `λ_r` pour que le modèle alloue la profondeur (Ouro) ; à l'inférence, s'arrêter quand `λ_r` dépasse un seuil.
3. L'adapter (77,7 % des MACs) reste **hors** de la boucle : on boucle le mixer et le pont, pas la partie chère.

**Pourquoi cela pourrait augmenter l'intelligence**
C'est le levier « système 2 » le plus documenté récemment : plus de pas de calcul latents avec les mêmes paramètres, gain croissant avec le nombre de pas à l'inférence (Huginn, Ouro), et les résultats 2026 les plus proches de notre échelle (15 M–110 M pour MixerLoop ; budget de données limité pour Loop Before You Leap) disent que la récurrence du mixer est le bon compromis. Le socle a déjà un CTM 1 tick et un raffineur 1 pas ; l'échec antérieur portait sur un raffineur à attention croisée et la descente des pas du GRU, pas sur un mixer bouclé avec conditionnement d'étape et supervision profonde. L'iso-depth montre que sans ces correctifs la récurrence déçoit ; avec hyper-connections, φ passe de 0,46 à 0,65.

**Coût estimé par pas**
- Paramètres : `e_r` (R × 48), porte λ (48 + 1), tête aux réutilisée → **+~50–300 p** (version minimale 2e passe du mixer : +48 p mesuré).
- FLOPs (par rapport à v7 = 634 819 MACs/jeton) :
  - 2e passe DeltaNet seule : +11 520 MACs/jeton (+1,8 %) ;
  - 2e passe du bloc pont + mixer : +~80 000 (+12,6 %) ;
  - 2e passe de tout le tronc pré-adapter (`memory` + pont + `ctm` + `refine` ≈ 144 k MACs) : +23 % ; boucler ×4 : +~50–70 % ; l'adapter n'est jamais bouclé.
- **Temps mural mesuré** (forward, batch 8×128, 1 thread) : 2e passe DeltaNet gelée après le pont = **251,2 ms contre 171,5 ms, soit ×1,46** ; coût entraînement observé ×1,52 (223,1 s contre 146,9 s pour 400 pas, 1 graine). Boucler aussi le pont ajouterait peu au temps (MLP = 4,7 ms). Une sortie anticipée (arrêt moyen R̄ ≈ 1,5–2) ramènerait le coût moyen vers **×1,1–1,3** (estimation).
- Mémoire : activations de la boucle ×R (quelques Mo pour B=8, L=128) ; aucun état persistant ; si BPTT complet sur R=2–4, conserver les activations des R passes (recommandé, cf. iso-depth : BPTT tronqué → φ 0,38).

**Intégration concrète au socle**
- Dans `PulseV7.forward` (ou un nouveau `PulseLoop`) : `h = emb(x); h = h + memory(h)` puis
  `for r in range(R): h = h + loop_block(h + step_emb[r])` où `loop_block` = `DenseBridgeMLP` partagé (et/ou `memory.delta` partagé), suivi de `ctm`, `refine`, `adapter`, `head`.
- Porte de sortie : `λ_r = σ(w_λ · LayerNorm(h_r) + b_λ)` (w_λ ∈ R^48) ; perte `Σ_r λ_r · CE_r − β · Σ_r H(λ_r)` (β ≈ 0,01–0,05, comme Ouro) ; à l'inférence, arrêt si `λ_r > 0,5` ou `r = R`.
- Supervision profonde : `logits_r = head(norm(projection(h_r)))` sans passer par l'adapter (coût 49 k MACs/jeton par passe supervisée, 0 paramètre de plus) ; la sortie finale passe par l'adapter comme aujourd'hui.
- Conditionnement d'étape : `step_emb` = `nn.Embedding(R, 48)` (48–192 p) initialisé petit ; ajouté à `h` avant chaque passe.
- Hyper-connections optionnelles : 2 voies résiduelles `h^1, h^2` avec matrice de mélange 2×2 par couche (~4–8 p) pour compenser la perte d'expressivité de la récurrence (φ 0,46 → 0,65).

**Risques**
- **Avertissement iso-depth** : à calcul égal, une couche récurrente vaut moins qu'une couche neuve (φ=0,46) ; la récurrence n'est rentable que si les paramètres sont la ressource rare, ou avec hyper-connections et BPTT complet.
- Le socle est déjà une pile de 4 modules + adapter ; ajouter une boucle peut surtout créer un point fixe inutile (les portes mesurées ont d'ailleurs chuté de 0,1 à 0,019 en 400 pas).
- **Mesure faite : aucune gain** (1 graine, mixeur gelé, 400 pas) et surcoût ×1,52 en entraînement. Le protocole gelé ne permet pas au mixer d'apprendre pour une 2e passe : c'est un test conservateur, mais il ne plaide pas pour la version simple.
- Coût mural dominé par la boucle Python de DeltaNet : sans algorithme chunkwise (arXiv:2406.06484), chaque passe coûte cher.
- Deux échecs P.U.L.S.E. antérieurs sur la profondeur imposent de ne pas refaire un simple raffineur : il faut bloc partagé + `e_r` + supervision profonde + porte d'arrêt, et BPTT complet.

**Test minimal (≤ 5 min, CPU 1 thread, apparié)**
- Fait : variante `loopmem` de `src/proto_attn.py` (2e passe du DeltaNet gelé après le pont, porte 48 init 0,1), 1 graine, 400 pas : 223 s + 16 s = **4,0 min** ; contrôle `arm_base384_s0`. Résultat §4.2.
- À faire : bloc partagé (DeltaNet + MLP384) **entraîné** sur 2 passes avec `step_emb`, porte d'arrêt et supervision profonde ; 2 graines × 400 pas ≈ 2 × 4,5 min, ou 4 000 pas après la fin du run lourd.
- **MàJ 2** : non testé au-delà de 400 pas ni en socle dégelé. Un run à 500 pas avec la 2e passe dépasse la limite de 5 min par run (≈ 0,56 s/pas mesuré au tour précédent). Prochaine étape nécessaire : bloc partagé entraîné + `step_emb` + supervision profonde + porte d'arrêt, BPTT complet, et d'abord optimisation chunkwise du DeltaNet.

---

### 2.4 MoE fin à petit budget sur le pont (et MoD = boucle conditionnelle)

**Sources vérifiées**
- DeepSeekMoE (Dai et al., 2024) : https://arxiv.org/abs/2401.06066 ; code https://github.com/deepseek-ai/DeepSeek-MoE . Segmentation fine des experts + experts partagés ; 16,4 B atteint le niveau de DeepSeek 7B / LLaMA2 7B avec ~40 % du calcul (littérature).
- Mixture-of-Depths (Raposo et al., DeepMind, arXiv:2404.02258) : https://arxiv.org/abs/2404.02258 . Routage top-k des jetons avec capacité ; égale la baseline à FLOPs et temps mural égaux, jusqu'à 50 % plus rapide à l'échantillonnage (littérature). Pas de code officiel trouvé (concept simple).
- Memory Layers at Scale (arXiv:2412.09764) : les couches mémoire éparses battent les MoE à calcul **et** paramètres égaux ; à prendre en compte pour l'arbitrage avec §2.2.

**Idée en 3 lignes**
1. Remplacer le pont dense 48→384→48 (37 440 p, 36 864 MACs/jeton) par un expert partagé 48→192→48 (18 672 p, 18 432 MACs) plus E=4 experts 48→192→48 (4 × 18 672 = 74 688 p, mais un seul exécuté par jeton) et un routeur 48→4 (196 p), plus LayerNorm (96 p) et porte 48 : **93 700 p** (+56 260 vs base384, +8,75 % sur v7) pour 37 104 MACs/jeton (+0,65 % du pont, +0,04 % sur v7). (Chiffres exacts, MàJ 3 : l'estimation initiale « ~94 276 p / +56 836 p » comptait mal les biais.)
2. Variante top-2 (2 experts routés actifs par jeton, **non implémentée ici**) : **aucun paramètre en plus** (mêmes 93 700 p) ; +18 432 MACs/jeton (+2,9 % de v7, soit 55 536 MACs pour le pont). Perte auxiliaire d'équilibrage `λ_lb · E · Σ_e f_e · P_e` (λ_lb = 0,01).
3. Remarque MoD : avec un seul pont dans P.U.L.S.E., le Mixture-of-Depths de Raposo et al. revient à un **2e passage conditionnel** du pont partagé pour les 50 % de jetons les plus « utiles » (routeur 48→1) — c'est la version adaptative de la proposition 2.3, pas une couche séparée.

**Pourquoi cela pourrait augmenter l'intelligence**
À FLOPs constants, un MoE fin augmente la capacité stockée (experts spécialisés) et le routeur peut spécialiser les jetons ; sur 100 M jetons, le pont dense 384 peut devenir limitant. DeepSeekMoE montre qu'à grande échelle la segmentation fine + expert partagé est très efficace. C'est aussi la proposition la plus simple à greffer sur le pont existant.

**Résultat mesuré (MàJ 2)** — `src/proto_moe.py` : `MoEBridge` 93 700 p (LayerNorm + expert partagé 48→192→48 + 4 experts 48→192→48 top-1 + routeur 48→4, porte 48 init 0,1, sorties experts ×0,5 ; perte CE_LM + 0,01 × aux Switch), **37 104 MACs/jeton** contre 36 864 pour le pont dense (+0,65 % du pont, +0,04 % du v7 ; `mesures/couts_variantes.json`), total **699 238 p** (+56 260 vs base384). 3 graines (0, 1, 2), 400 pas, socle gelé, contrôle `arm_base384_s{0,1,2}.json` (mêmes socles, mêmes lots) :

| Graine | Δ clean_large | Δ clean_ext | Δ val_sub256 |
|---|---|---|---|
| 0 | −0,002547 | −0,002308 | −0,002219 |
| 1 | −0,001469 | −0,000906 | −0,002302 |
| 2 | −0,002535 | −0,003519 | −0,003159 |
| **Moyenne (n=3)** | **−0,002183** (SE 0,000357 ; 3/3 ; p=0,026) | **−0,002244** (SE 0,000755 ; 3/3 ; p=0,097) | **−0,002560** (SE 0,000301 ; 3/3 ; p=0,014) |

Moyennes contrôle → bras : `clean_large` 1,895779 → 1,893595 ; `clean_ext` 2,052826 → 2,050582 ; `val_sub256` 1,926321 → 1,923761. Routeur : charge par expert 0,24–0,26 sur les 3 graines (aucun effondrement), aux ≈ 1,00, porte |g| moyenne ≈ 0,18 (init 0,1 → amplifiée, contrairement à l'attention et à la 2e passe). **Verdict : premier gain reproductible du lot** (≈ +20 % du gain du pont dense vs socle, à FLOPs égaux, mais avec 2,5× plus de paramètres que le pont dense). Limites : 3 graines, `clean_ext` p=0,097 (pas < 0,05), protocole gelé 400 pas, +56 260 paramètres ; confirmation sur protocole complet à faire.

**Résultat mesuré (MàJ 3)** — 6 graines (0–5), 400 pas gelés, contrôle `arm_base384_s{0..5}.json` (même nombre de MACs : 36 864 vs 37 104) et contrôle de capacité `proto_dense964_s{0..5}.json` (`DenseBridgeMLP` hidden=964 : **93 700 p exactement**, comme le MoE ; 92 544 MACs/jeton, 2,5× le MoE ; `src/proto_attn.py --variant wide --hidden 964`) :
- MoE − base384 (n=6) : `clean_large` **−0,002252** (SE 0,000290 ; 6/6 ; p=0,0006) ; `clean_ext` **−0,002488** (SE 0,000398 ; 6/6 ; p=0,0015) ; `val_sub256` **−0,002666** (SE 0,000168 ; 6/6 ; p<0,0001).
- dense964 − base384 (n=6, effet de capacité seul) : −0,001409 / −0,001490 / −0,001349 (6/6 ; p = 0,0022 / 0,0019 / 0,0003).
- MoE − dense964 (n=6, même nombre de paramètres, MoE 2,5× moins de MACs) : **−0,000843** `clean_large` (SE 0,000295 ; 5/6 ; p=0,036) ; **−0,000999** `clean_ext` (SE 0,000309 ; 5/6 ; p=0,023) ; **−0,001317** `val_sub256` (SE 0,000085 ; 6/6 ; p<0,0001).
- Décomposition du gain MoE vs base384 : ~60 % capacité (dense964) + ~40 % routage/architecture (MoE − dense964). Routeur sur 6 graines : charge 0,240–0,258 par expert, probabilité top-1 moyenne 0,607–0,624, aux 1,0004–1,0061, porte |g| 0,183–0,195.
- **Verdict : gain réel, pas seulement un effet de capacité** — mais la capacité en explique la majorité. Détail, vérification d'arithmétique et test au §4.9.

**Coût estimé par pas**
- Paramètres (MàJ 3, comptés à la main et vérifiés par `src/test_moe_arith.py`) : +56 260 (total 699 238 p, +8,75 % sur v7). Détail : LayerNorm 96 + partagé 18 672 + 4 experts 74 688 + routeur 196 + porte 48 = **93 700 p**. **Correction d'une erreur d'arithmétique signalée par l'évaluateur indépendant** : l'estimation « +131 k (+20 %) en top-2 avec E=4 » était fausse (elle correspond à E=8) ; en top-2 avec E=4, le nombre de paramètres ne change pas, seuls les MACs augmentent (+18 432 MACs/jeton).
- FLOPs : **37 104 MACs/jeton** en top-1 mesuré (partagé 18 432 + 1 expert routé 18 432 + routeur 192 + porte 48) contre 36 864 pour le pont 384 (+240, ×1,0004 sur v7) ; en top-2 (non implémenté) : 55 536 MACs/jeton (+18 432, ×1,0294 sur v7).
- Temps mural CPU : dispatch par experts (`index_select` / `index_add_` ou boucle sur 4 groupes) → **estimation ×1,05–1,2** ; mémoire des poids +0,23 Mo ; activations similaires.
- Mémoire d'état : aucune.

**Intégration concrète au socle**
- Module `MoEBridge(d_model=48, hidden=192, n_experts=4, top_k=1)` en remplacement de `self.mlp` dans `PulseV7` : `logits_r = Linear(48, 4)(LN(h))` → `p = softmax(logits_r)`, `e* = argmax p` (top-1 dur) → `y = expert_partagé(h) + p_{e*} · expert_{e*}(h)` → `h = h + gate_48 ⊙ y` (porte init 0,1). La sortie est une combinaison des **sorties** d'experts (le seul expert routé, multiplié par sa probabilité), pas un mélange de poids.
- Tenseurs : `h (B, L, 48)` ; `logits_r (B, L, 4)` ; indices `(B, L)` ; masque de dispatch. Pour le CPU, trier les 1024 jetons par expert et appliquer chaque expert sur son sous-lot (4 petits GEMM) plutôt qu'un masque dense.
- Perte auxiliaire d'équilibrage ajoutée à la perte LM (poids 0,01) ; journaliser la charge et l'entropie du routeur.
- Alternative MoD : `m = top-50%-mask(routeur 48→1)` ; `h = h + m ⊙ mlp(h)` (2e passage conditionnel).

**Risques**
- À 600 k paramètres, des experts de 192 unités sont tout petits ; DeepSeekMoE est validé à 16 B / 2 T jetons, pas à 0,6 M / 100 M.
- Routage instable ou effondré (un expert reçoit tout) ; sensible au lr et à λ_lb.
- Dans le protocole gelé à 400 pas, routeur + 4 experts partent de zéro : peu de temps pour se spécialiser, gain probablement invisible.
- La littérature (Memory Layers at Scale) suggère que la mémoire éparse PKM/SDM donne plus par paramètre et par FLOP que le MoE à budget égal → si un seul choix, préférer §2.2.
- Ajoute des paramètres (contrairement à §2.3/2.5) : ~+11 % de poids sur disque (négligeable ici, ~0,3 Mo).

**Test minimal (≤ 5 min, CPU 1 thread, apparié)**
- Fait (MàJ 2) : `src/proto_moe.py`, `MoEBridge` top-1 vs `base384`, 3 graines (0, 1, 2) × 400 pas, protocole identique, critère `clean_ext` + charge des experts. Détail §4.4.
- Fait (MàJ 3) : **6 graines** vs base384 (même MACs) et vs dense964 (même nombre de paramètres) ; test d'arithmétique et de routage `src/test_moe_arith.py` ; détail §4.9.
- À faire : top-2 (non implémenté : `MoEBridge` refuse `top_k≠1`) ; variante MoD (2e passage conditionnel top-50 %) ; entraînement conjoint socle dégelé ; contrôle de capacité dense 964 p (fait, §4.9).

---

### 2.5 Auto-distillation progressive / curriculum sans nouveaux paramètres

**Sources vérifiées**
- GKD (Agarwal et al., ICLR 2024) : https://arxiv.org/abs/2306.13649 . Distillation sur politiques (on-policy) ; gains relatifs 2,1× (résumé), 1,7× (traduction), 1,9× (arithmétique) sur la distillation supervisée classique ; l'**auto-distillation** sur GSM8K dépasse l'enseignant (littérature).
- Progressive Distillation (Panigrahi et al., ICLR 2025, oral) : https://arxiv.org/abs/2410.05464 ; code https://github.com/abhishekpanigrahi1996/ProgressiveDistillation . L'élève apprend des checkpoints intermédiaires successifs de l'enseignant : curriculum implicite ; sur parité éparse, un petit modèle atteint la vitesse d'un grand ; améliore aussi des BERT plus petits sur PCFG, Wikipédia, Books (littérature).
- Distillation curriculaire pour petits modèles de raisonnement (EMNLP 2025) : https://aclanthology.org/2025.emnlp-main.376/ . Qwen2-3B : Pass@1 28,38 contre 26,65 pour le meilleur entraînement en une étape (littérature).
- Auto-distillation / reverse distillation à BabyLM 2024 : https://aclanthology.org/2024.conll-babylm.3/ . Ensembles de petits modèles et distillation inverse : gains modestes (littérature).

**Idée en 3 lignes**
1. Ne pas ajouter de couche : améliorer le signal d'entraînement. Deux variantes sur le pipeline existant : (a) **born-again / EMA** — `L = CE(y, p_s) + λ T² KL(p_ema/T ‖ p_s/T)`, T=2, λ=0,5–1,0, enseignant = moyenne exponentielle des poids (0,995) ou copie gelée d'un checkpoint entraîné ;
2. (b) **progressive** — reprendre le checkpoint final d'une première passe sur les 100 M jetons et poursuivre sur les mêmes données avec un enseignant = checkpoint final de la passe 1 (curriculum implicite), ou distiller successivement des checkpoints intermédiaires.
3. Coût à l'inférence : **nul** (mêmes poids, même architecture) ; surcoût uniquement à l'entraînement.

**Pourquoi cela pourrait augmenter l'intelligence**
GKD montre que des cibles douces produites par le modèle lui-même (ou un pair) peuvent surpasser la supervision dure, en particulier sur les tâches de raisonnement et de génération ; la distillation progressive crée un curriculum qui aide les petits modèles à apprendre des dépendances longues. Pour un modèle de 605 k paramètres entraîné de zéro sur 100 M jetons, un meilleur signal par jeton est un levier orthogonal aux couches, sans coût d'inférence.

**Coût estimé par pas**
- Inférence : **×1,00** ; paramètres : 0 ; mémoire : une copie des poids (2,4 Mo fp32) si enseignant séparé.
- Entraînement : variante EMA en ligne = +1 forward enseignant par pas, soit **+30–40 %** du temps par pas (le forward est ≈ 1/3 du pas) ; pré-calcul des logits enseignants impossible à l'échelle du run 100 M (≈ 40k pas × 1024 positions × 1024 classes ≈ 160 Go en fp32) ; variante 2e passe = **×2** temps d'entraînement total.
- Mémoire vive : +1 copie du modèle + pas de gradient enseignant (négligeable, < 0,5 Go).

**Intégration concrète au socle**
- Dans la boucle d'entraînement (`systeme-deux-phases`, après la fin du run en cours) : construire `teacher` (même `PulseV7`), charger le checkpoint enseignant, `teacher.eval()`, geler ; à chaque pas : `with torch.no_grad(): tl = teacher(x)["logits"]` ; `loss = CE(logits, y) + lam * T**2 * KL(log_softmax(logits/T) ‖ softmax(tl/T))`.
- Variante EMA : `for p_t, p_s in zip(teacher.parameters(), model.parameters()): p_t.data.mul_(decay).add_(p_s.data, alpha=1-decay)` après `opt.step()`, `decay = 0,995` (attention : ne pas mettre à jour les buffers BatchNorm/LayerNorm s'ils existent ; ici RMSNorm/LayerNorm sans statistiques).
- Variante progressive : pass 1 = entraînement standard sur tout le corpus ; pass 2 = reprise du checkpoint final comme enseignant gelé, élève ré-initialisé ou checkpoint intermédiaire, même ordre de lots (curriculum) ; journaliser CE et KL séparément.
- Aucun changement de tenseurs ni de module ; compatible avec le harnais bit-à-bit du socle.

**Risques**
- **Auto-distillation d'un modèle à 605 k sous-capacité** : l'enseignant est corrélé à l'élève et n'apporte souvent qu'une calibration ; le gain BPC peut être nul ou négatif.
- Le modèle est encore en sous-apprentissage (val_bpc 1,80 à 40k pas) ; un curriculum aide surtout quand le modèle a la capacité d'exploiter les exemples difficiles.
- KL trop fort lisse les logits et dégrade le BPC ; λ et T à régler (0,5–1,0 ; 2,0).
- Double le temps d'entraînement en variante progressive ; conflit avec le calendrier du sprint en cours.
- Difficile à tester dans le protocole « pont gelé » (400 pas) : un pont seul n'a pas assez de masse pour une auto-distillation utile ; le test ci-dessous mesure surtout si des cibles douces d'un pair aident le pont.

**Test minimal (≤ 5 min, CPU 1 thread, apparié)**
- Born-again sur le pont : enseignant gelé = `sprint_base384_s0.pt` (contrôle entraîné 400 pas, même init, mêmes lots) ; élève = pont neuf (init identique au contrôle) entraîné 400 pas avec CE + 1,0 × 4 × KL(T=2) vers l'enseignant ; contrôle = `arm_base384_s0` commité. 1 graine ≈ 3,7 min (enseignant en ligne, +1 forward par pas). Résultat §4.3. 2 graines ≈ 7,4 min, au-delà des 5 min.
- Pour la variante EMA en situation réelle : prévoir un run dédié de 2 × 4 000 pas après 18h05, 3 graines, contre un contrôle apparié.

---

## 3. Pistes examinées et non retenues

| Piste | Sources vérifiées | Ce que dit la littérature / nos mesures | Pourquoi non retenue (condition de réexamen) |
|---|---|---|---|
| **JEPA latent / world model latent** | LLM-JEPA (ICLR 2026) https://arxiv.org/abs/2509.14252 , code https://github.com/galilai-group/llm-jepa ; Coconut https://github.com/facebookresearch/coconut ; critique EMNLP 2026 https://aclanthology.org/2026.emnlp-main.186.pdf | LLM-JEPA est un **objectif de régularisation** (prédire des plongements de jetons dans l'espace du LLM), pas une couche ; Coconut (raisonnement latent continu) est critiqué (les jetons latents s'effondrent, peu de raisonnement réel) ; sur P.U.L.S.E., SG-JEPA a échoué après correction de la fuite causale (+0,27/+0,31 bpc pire que contrôle) et le raffineur profond à attention croisée a échoué. | Pas une couche bon marché ; coût d'un 2e forward + encodeur cible ; nos deux échecs antérieurs. Réexamen seulement avec une conception causale neuve et un entraînement conjoint. |
| **Fast weights, TTT, Titans, ATLAS, LaCT** | TTT https://arxiv.org/abs/2407.04620 , code https://github.com/test-time-training/ttt-lm-pytorch ; Titans https://arxiv.org/abs/2501.00663 ; ATLAS https://arxiv.org/abs/2505.23735 ; LaCT https://arxiv.org/abs/2505.23884 , code https://github.com/a1600012888/LaCT ; « TTT-KV = linear attention » https://arxiv.org/abs/2602.21204 | TTT-Linear est l'ancêtre direct du DeltaNet déjà présent ; TTT-MLP exige un état de taille d'un MLP par tête (coûteux) ; Titans momentum a été testé dans v6 (MemoryBridge) et est **neutre** (+0,000144 bpc, p=0,47) ; LaCT utilise des blocs de 2k–1M jetons (hors contexte 128) ; ATLAS ajoute une optimisation de second ordre à l'inférence ; TTT-KV avec liaison clé-valeur se réduit à une attention linéaire. | Rien de neuf à coût constant par rapport à DeltaNet ; le seul prolongement intéressant est l'état **épars** de SDM (§2.2). |
| **Pause tokens / s1 / système 2 génératif** | Pause tokens https://arxiv.org/abs/2310.02226 ; s1 https://arxiv.org/abs/2501.19393 , code https://github.com/simplescaling/s1 | Les pause tokens aident surtout après pré-entraînement + fine-tuning avec pauses, et en génération (ajoutés > préfixés) ; s1 = fine-tuning sur 1 000 traces longues + « budget forcing » sur un base 32 B ; P.U.L.S.E. n'a pas de générateur fiable (0/200 suites exactes). | Pas adapté au socle actuel sans générateur ni corpus de traces ; le « système 2 » utile ici est la profondeur adaptative (§2.3), qui agit sur le BPC. Réexamen quand une tête de génération structurée existera. |
| **Brouillon-puis-vérification / décodage spéculatif** | Leviathan et al. https://arxiv.org/abs/2211.17192 ; étude petits modèles EACL 2026 https://aclanthology.org/2026.eacl-long.255.pdf ; LayerSkip https://arxiv.org/abs/2404.16710 , code https://github.com/facebookresearch/LayerSkip | Le décodage spéculatif accélère la génération à distribution égale mais n'augmente pas l'intelligence ; chez les petits modèles le coût du brouillon est le goulot (seul le brouillon par récupération donne un gain constant) ; LayerSkip exige un entraînement avec dropout de couches et sortie anticipée. | N'améliore pas la qualité ; à revoir comme accélérateur seulement quand une génération utile existera. |
| **Décodeur contraint par grammaire** | ACL 2025 industry https://aclanthology.org/2025.acl-industry.34.pdf | Les modèles contraints par grammaire/régex produisent des sorties structurées valides ; les **petits modèles en profitent le plus** (taux exécutable >60 % pour Gemma2-2B en logique du premier ordre contre presque 0 sans contrainte). | Zéro entraînement, zéro couche, mais c'est un échafaudage par tâche (grammaire/vérificateur à écrire) ; sans effet sur le BPC. **Complément recommandé** pour le banc logique/Q&R, pas une proposition retenue. |
| **Mixture-of-Depths autonome** | https://arxiv.org/abs/2404.02258 | Utile surtout avec plusieurs couches ; sur P.U.L.S.E. (un seul pont), revient à un 2e passage conditionnel = variante adaptative de §2.3. | Fusionné avec §2.4 / §2.3. |
| **Nested Learning / HOPE** | https://arxiv.org/abs/2512.24695 (NeurIPS 2025) | Système de mémoire multi-niveaux et optimiseurs imbriqués ; pas d'implémentation petite échelle CPU vérifiée dans cette veille ; coût d'entraînement élevé. | À surveiller ; pas de chemin d'intégration crédible à 5 min / 1 thread aujourd'hui. |
| **Raffineur de profondeur, tête spécialiste, clé de reconnaissance, mémoires neutres, descente des pas du GRU** | Rapports du dépôt (`sprint-ponts`, `socle-e1`, `systeme-deux-phases`, `sg-jepa-verif`) | Déjà testés et échoués (consigne : ne pas reproposer tel quel). | Exclus par consigne ; les propositions §2.3/§2.2 sont conçues pour éviter leurs causes d'échec (poids partagés + `e_r` + supervision profonde + porte d'arrêt ; état épars + clés-produit). |

---

## 4. Prototypes mesurés

**Protocole commun** (identique au contrôle `arm_base384` du sprint-ponts) : socle P.U.L.S.E. gelé (`base_s{seed}.pt`, 2 800 pas), pont dense 384 seul entraîné (init identique au contrôle pour la même graine), 400 pas, lots 2801..3200, batch 8, seq 128, lr 3e-3, AdamW wd 0,01, clip 1,0, 1 thread CPU, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0`. Évaluation : `clean_large` (116 phrases, 4 207 jetons), `clean_ext` (232 phrases, 10 818 jetons, critère principal), `val_sub256`. Contrôle non réentraîné : JSON commités `sprint-ponts/agents/sprint-ponts/mesures/arm_base384_s{0,1,2}.json`. Tous les poids produits sont restés dans `work/` (non versionné).
**MàJ 2** : le protocole est étendu à 500 pas (SDM et son contrôle dédié ; le MoE reste à 400 pas), 700 pas (attention gelée vs contrôle à 700 pas) et 350 pas avec socle dégelé (entraînement conjoint). Chaque run ≤ 5 min, 1 thread, un seul processus à la fois ; aucun temps machine n'est exploité.

### 4.1 Pont d'attention causale — `proto_attn_attn_s{0,1}.json`, `synthese_proto_attn.json`

- Bras : `DenseBridgeMLP 384` + `CausalAttnBridge` (2 têtes, d_head 24, RoPE, porte 48 init 0,1), **9 312 p**, total 652 290 p. 2 graines (0, 1), 400 pas. Durée : 147,0 s et 149,5 s (**≈ 4,9 min**).
- Contrôle de validité : première perte sans attention identique au contrôle commité (3,588551) ; la 1re perte avec attention diffère légèrement (3,589059) car la porte n'est pas nulle à l'init.

| Graine | banc | base384 | attn | Δ (attn − ctrl) |
|---|---|---|---|---|
| 0 | clean_large | 1,896100 | 1,896434 | +0,000334 |
| 0 | clean_ext | 2,054498 | 2,053970 | −0,000528 |
| 0 | val_sub256 | 1,926893 | 1,926208 | −0,000684 |
| 1 | clean_large | 1,899824 | 1,901000 | +0,001176 |
| 1 | clean_ext | 2,057376 | 2,057428 | +0,000052 |
| 1 | val_sub256 | 1,928467 | 1,928021 | −0,000446 |

- Agrégat (n=2) : `clean_ext` Δ = **−0,000238** (SE 0,000290, p=0,56, 1/2 victoires) ; `clean_large` Δ = **+0,000755** (0/2) ; `val_sub256` Δ = **−0,000565** (2/2, p=0,13).
- Porte d'attention après 400 pas (graine 0) : |g| moyen 0,055 (init 0,1) → l'optimiseur a **réduit** la contribution de l'attention.
- **Lecture** : aucun gain démontré sur le critère principal ; les deltas sont du niveau du bruit entre graines (±0,002). Temps d'entraînement identique en pratique (270,6 s cumulés contre 271,5 s). Ce test ne mesure pas la copie et ne laisse pas le socle s'adapter : il ne condamne pas l'idée (Hymba, Samba), il dit que l'ajout d'attention à un socle gelé **ne suffit pas à améliorer le BPC en 400 pas**. (MàJ 2 : le dégel et 700 pas sont testés aux §4.6 et §4.7 ; conclusion inchangée sur banc propre.)

### 4.2 2e passe du mixer DeltaNet — `proto_attn_loopmem_s0.json`, `synthese_proto_loopmem.json`

- Bras : `DenseBridgeMLP 384` + `h += loop_gate ⊙ memory.delta(h)` (DeltaNet gelé, poids partagés, porte vectorielle 48 init 0,1), +48 p, total 643 026 p. **1 graine** (0), 400 pas. Durée : 223,1 s + 16,4 s = **4,0 min**.
- Résultat (graine 0) : `clean_large` 1,896017 contre 1,896100 (**−0,000083**) ; `clean_ext` 2,054356 contre 2,054498 (**−0,000142**) ; `val_sub256` 1,926901 contre 1,926893 (**+0,000008**).
- Porte apprise : |g| moyen **0,019** (init 0,1) → l'optimiseur a réduit la 2e passe à ~1/5 de son amplitude initiale.
- **Lecture** : effet nul (deltas ≤ 0,00015 bpc, très inférieurs à l'écart entre graines du contrôle, ±0,002–0,003), pour un coût entraînement ×1,52 (223,1 s contre 146,9 s) et forward ×1,46 (profil). 1 seule graine, mixer gelé non entraîné pour une 2e passe : test conservateur, mais aucun signal.

### 4.3 Auto-distillation born-again — `proto_distill_s0.json`

- Bras : élève = pont neuf (init identique au contrôle), entraîné 400 pas avec `CE + 1,0 × 4 × KL(T=2)` vers l'enseignant gelé `sprint_base384_s0.pt` (contrôle entraîné sur les mêmes lots, même init, même architecture ; forward enseignant sous `torch.no_grad()`). **1 graine** (0), 400 pas. Durée : 218,4 s + 13,1 s = **3,9 min** (contre 146,9 s pour le contrôle : **+49 %** de temps d'entraînement).
- Contrôle de validité : `kl.requires_grad` vérifié à chaque pas ; KL moyen journalisé 0,0412 au pas 1 → 0,0017 au pas 400 (l'élève rejoint l'enseignant) ; CE au pas 400 : 3,4594 contre 3,4597 pour le contrôle.
- Résultat (graine 0) : `clean_large` 1,896324 contre 1,896100 (**+0,000224**) ; `clean_ext` 2,054582 contre 2,054498 (**+0,000084**) ; `val_sub256` 1,926580 contre 1,926893 (**−0,000313**).
- **Lecture** : aucun gain sur les deux bancs propres (deltas ≤ 0,0003 bpc, dans le bruit) ; léger mieux sur `val_sub256` (−0,0003, non testé à n=1) ; surcoût d'entraînement +49 %. Un enseignant de même taille entraîné sur les mêmes 400 lots n'apporte presque rien de plus que la cible dure : cohérent avec un modèle de 643 k limité par la capacité et les données plutôt que par le signal d'optimisation. 1 graine : non concluant.
- Note de méthode : un premier lancement calculait la KL sous `torch.no_grad()` (donc sans gradient) ; ses métriques étaient exactement celles du contrôle, ce qui l'a révélé. Corrigé, vérifié (`kl.requires_grad`) et relancé ; seuls les chiffres du lancement corrigé sont reportés ici.
- **MàJ 2** : non testé au-delà de 400 pas (un run à 500 pas prend ≈ 4,8 min, trop proche de la limite de 5 min). Prochaine étape nécessaire : run dédié de 2 × 4 000 pas (EMA ou 2e passe), 3 graines, contre contrôle apparié.

### 4.4 MoE fin sur le pont — `proto_moe_s{0,1,2}.json`, `synthese_proto_moe.json` (MàJ 2)

- Bras : `MoEBridge` 48→192→48 partagé + 4 experts 48→192→48 top-1 + routeur 48→4, **93 700 p**, total **699 238 p** ; perte `CE + 0,01 × aux` (Switch). 3 graines (0, 1, 2), 400 pas, socle gelé, lots 2801..3200, lr 3e-3, init MLP/experts propre au bras (la 1re perte diffère donc légèrement du contrôle : 3,5987 / 3,6642 / 3,5408). Contrôle : `arm_base384_s{0,1,2}.json`.
- Coût mesuré : **37 104 MACs/jeton** vs 36 864 pour le pont dense (+240 ; `mesures/couts_variantes.json`) → ×1,0004 sur v7 ; +56 260 paramètres.
- Résultats : voir le tableau du §2.4. 3/3 graines gagnantes sur les trois bancs ; agrégat `clean_large` −0,00218 (p=0,026), `clean_ext` −0,00224 (p=0,097), `val_sub256` −0,00256 (p=0,014).
- Routeur : charge [0,249 / 0,250 / 0,253 / 0,249], [0,257 / 0,244 / 0,246 / 0,254], [0,258 / 0,240 / 0,245 / 0,257] (graines 0, 1, 2) ; aux 1,001–1,002 ; porte |g| 0,183 / 0,190 / 0,187 (init 0,1).
- **Lecture** : premier gain reproductible ; à FLOPs constants, le MoE fin bat le MLP dense 384 sur les trois bancs. Le gain reste modeste (−0,0022 bpc, ≈ 20 % du gain du pont dense vs socle) et vient avec 2,5× plus de paramètres pour le pont ; ni le dégel ni le protocole complet ni 100 M jetons ne sont testés.

### 4.5 SDM jouet CPU — `proto_sdm_s{0,1}.json`, `synthese_proto_sdm.json` (MàJ 2)

- Bras : `ProductKeySparseDelta` (4 têtes, d_head 12, 256 cases/tête par clés-produit 16×16, top_k=2, delta gatee α/β init 0,88/0,12, **12 288 valeurs d'état** = 49 152 octets fp32 par séquence, 8 168 p) + pont dense 384 ; total 651 146 p. Greffe résiduelle après `memory` (porte 48 init 0,1). **500 pas**, 2 graines, socle gelé, lots 2801..3300 ; contrôle dédié `proto_base384_500_s{0,1}.json` (500 pas, même init MLP). Chaque run : 265 s ≤ 5 min.
- Coût mesuré (`mesures/couts_variantes.json`) : 7 296 MACs linéaires + 1 056 non-linéaires = **8 352 MACs/jeton** (+1,32 % sur v7) ; état 12 288 valeurs (×21 vs DeltaNet).
- Résultats (bras − contrôle) : `clean_large` +0,000189 (0/2 ; graines +0,000025 / +0,000352), `clean_ext` +0,000230 (0/2 ; +0,000104 / +0,000357), `val_sub256` −0,000864 (2/2 ; −0,001158 / −0,000570 ; p=0,21). Porte SDM |g| 0,088–0,093 (init 0,1), porte MLP 0,179–0,188.
- **Lecture** : le SDM jouet n'améliore pas les bancs propres (légèrement défavorable, 0/2) et améliore un peu `val_sub256` (2/2). L'état testé est petit (12 288 valeurs) et le contexte est de 128 jetons : le régime où SDM excelle (rappel à long contexte, 4k–131k dans le papier) n'est pas testé. Le seul test « plus de pas » n'a pas été fait pour SDM.

### 4.6 Entraînement conjoint socle + pont : attention vs contrôle — `proto_joint_{base384,attn}_s{0,1}.json`, `synthese_proto_joint.json` (MàJ 2)

- Question : le résultat nul de l'attention vient-il du gel du socle ? Bras : socle `base_s{seed}.pt` **dégelé** + pont dense 384 (contrôle) ou pont + `CausalAttnBridge` 9 312 p (bras), même init ; **350 pas**, lots 2801..3150, 2 groupes de lr (socle 1e-3, pont/attention 3e-3), AdamW wd 0,01, clip 1,0, 1 thread. 2 graines, contrôle et bras réentraînés par paire (4 runs ; 226–238 s chacun ≤ 5 min).
- Effet du dégel seul (contrôle conjoint vs `base_s0` gelé 400 pas) : `clean_ext` 2,0545 → 2,0275, `clean_large` 1,8961 → 1,8696 : le socle dégelé gagne ~0,028–0,030 bpc en 350 pas. Les portes du pont sont plus petites qu'en gelé (MLP |g| ≈ 0,011–0,014 contre 0,17).
- Résultats (attn − base384, n=2) : `clean_large` **+0,001014** (SE 0,000205 ; 0/2 ; p=0,13) ; `clean_ext` **−0,000521** (SE 0,000881 ; 1/2 ; p=0,66) ; `val_sub256` **−0,000586** (SE 0,000178 ; 2/2 ; p=0,19). Porte attention |g| 0,041–0,049 (init 0,1).
- Détail : graine 0 → `clean_large` 1,868773 vs 1,867964 (+0,000809) ; `clean_ext` 2,020473 vs 2,021874 (−0,001401) ; `val_sub256` 1,893415 vs 1,893823 (−0,000408). Graine 1 → 1,872538 vs 1,871319 (+0,001219) ; 2,033560 vs 2,033199 (+0,000361) ; 1,897217 vs 1,897981 (−0,000764).
- **Lecture** : dégeler le socle ne change pas la conclusion sur `clean_large` (l'attention est même légèrement défavorable, 0/2) ; `clean_ext` reste nul (1/2) ; `val_sub256` reste légèrement favorable (2/2, −0,0006). Le choix des lr (1e-3 / 3e-3) est arbitraire et 350 pas suffisent à peine au socle pour s'adapter : ce test ne remplace pas un entraînement conjoint long.

### 4.7 Attention à 700 pas en socle gelé — `proto_attn700_attn_s{0,1}.json` vs `proto_attn700_base384_s{0,1}.json`, `synthese_proto_attn700.json` (MàJ 2)

- Bras : `attn` (pont dense 384 + `CausalAttnBridge` 9 312 p) vs contrôle `base384` (pont dense 384 seul), **700 pas** (lots 2801..3500), socle gelé, 2 graines, lr 3e-3, AdamW wd 0,01, clip 1,0, 1 thread. Chaque run est resté sous la limite de 5 min (le plus long : 256 s). Fichiers renommés `proto_attn700_*` après run (voir §7).
- Résultats :

| Graine | banc | base384@700 | attn@700 | Δ (attn − ctrl) |
|---|---|---|---|---|
| 0 | clean_large | 1,891300 | 1,891551 | +0,000251 |
| 0 | clean_ext | 2,049675 | 2,049605 | −0,000070 |
| 0 | val_sub256 | 1,922508 | 1,922292 | −0,000216 |
| 1 | clean_large | 1,895170 | 1,896441 | +0,001271 |
| 1 | clean_ext | 2,053418 | 2,053196 | −0,000222 |
| 1 | val_sub256 | 1,924003 | 1,922715 | −0,001288 |

- Agrégat (n=2) : `clean_large` **+0,000761** (SE 0,000510 ; 0/2 ; p=0,38) ; `clean_ext` **−0,000146** (SE 0,000076 ; 2/2 ; p=0,31) ; `val_sub256` **−0,000752** (SE 0,000536 ; 2/2 ; p=0,39). Porte d'attention |g| 0,042–0,045 (init 0,1 ; 0,055 à 400 pas) ; porte MLP |g| 0,19–0,20.
- Comparaison 400 → 700 pas (mêmes paires) : l'écart moyen attn − ctrl passe de (+0,000755 ; −0,000238 ; −0,000565) à (+0,000761 ; −0,000146 ; −0,000752). Les deux bras progressent avec 300 pas de plus (contrôle `clean_ext` : 2,054498 → 2,049675 graine 0 ; 2,057376 → 2,053418 graine 1), mais **l'écart entre les deux bras ne bouge quasiment pas** : l'attention reste sans gain sur `clean_large`, négligeable sur `clean_ext` (2/2 mais −0,00015) et très légèrement favorable sur `val_sub256`. La porte d'attention continue de diminuer (0,055 → 0,043).
- **Verdict** : plus de pas ne change pas la conclusion pour l'attention dans le protocole gelé.

### 4.8 Limites communes des prototypes

- Tailles d'échantillon : attention 2 graines (400 pas), MoE 6 graines (400 pas), dense964 6 graines (400 pas), SDM 2 graines (500 pas), boucle 1 graine, distillation 1 graine, conjoint 2 graines par bras, 700 pas 2 graines ; un seul banc propre large de 116 phrases (4 207 jetons) ; un delta < 0,001 bpc y est indiscernable du bruit de graine. Ce sont des **premiers signaux**, pas des preuves.
- Socle gelé (sauf §4.6) : seuls le pont et la greffe apprennent, 350–700 pas, lots fixes. Les techniques qui exigent un entraînement conjoint long (SDM, mixer bouclé, MoE, curriculum) sont structurellement désavantagées ; à l'inverse, un résultat positif en gelé (MoE) est un signal fort mais demande confirmation.
- Aucun des bancs utilisés ne mesure la copie/le rappel en contexte (la cible affichée de l'attention) ; le banc E1 (0/200 suites exactes) serait plus sensible.
- Les scores d'attention pour les phrases > 128 jetons n'ont pas été mesurés en entraînement (RoPE étendu à 1024 pour l'éval seulement).
- Les tests « plus de pas » et « socle dégelé » ne couvrent que l'attention : la boucle et la distillation dépasseraient la limite de 5 min par run au-delà de 400 pas ; le SDM n'a pas été testé au-delà de 500 pas.

### 4.9 MàJ 3 — MoE top-1 à 6 graines, contrôles de capacité, arithmétique du routage

**a) 6 graines (0–5), 400 pas gelés, socle gelé.** Bras `proto_moe_s{0..5}.json` (s3–5 : 200–201 s par run en parallèle de 2 autres, ≤ 5 min). Contrôle même nombre de MACs : `arm_base384_s{0..5}.json` (sprint-ponts ; nos réentraînements indépendants `proto_base384_400_s{3,4,5}.json` donnent les **mêmes valeurs au bit près** que `arm_base384_s{3,4,5}.json` : 1,902986 / 1,881071 / 1,884102 sur `clean_large`, etc. — vérification de reproductibilité du harnais).

| Graine | Δ clean_large | Δ clean_ext | Δ val_sub256 |
|---|---|---|---|
| 0 | −0,002547 | −0,002308 | −0,002219 |
| 1 | −0,001469 | −0,000906 | −0,002302 |
| 2 | −0,002535 | −0,003519 | −0,003160 |
| 3 | −0,002086 | −0,003070 | −0,002954 |
| 4 | −0,001532 | −0,001934 | −0,002372 |
| 5 | −0,003345 | −0,003194 | −0,002989 |
| **Moyenne (n=6)** | **−0,002252** (SE 0,000290 ; 6/6 ; p=0,0006) | **−0,002488** (SE 0,000398 ; 6/6 ; p=0,0015) | **−0,002666** (SE 0,000168 ; 6/6 ; p<0,0001) |

Moyennes contrôle → bras : `clean_large` 1,892583 → 1,890330 ; `clean_ext` 2,049473 → 2,046984 ; `val_sub256` 1,928205 → 1,925539. `synthese_proto_moe.json` (p-values = t apparié à 5 ddl, indicatifs, normalité non testée).

**b) Contrôles de capacité (n=6, mêmes socles, mêmes lots, mêmes évals).**

| Comparaison | Params pont | MACs/jeton | Δ clean_large | Δ clean_ext | Δ val_sub256 |
|---|---|---|---|---|---|
| dense964 − base384 (capacité seule) | 93 700 vs 37 440 | 92 544 vs 36 864 | −0,001409 (SE 0,000243 ; 6/6 ; p=0,0022) | −0,001490 (SE 0,000251 ; 6/6 ; p=0,0019) | −0,001349 (SE 0,000152 ; 6/6 ; p=0,0003) |
| MoE − dense964 (routage, à params égaux) | 93 700 = 93 700 | 37 104 vs 92 544 | −0,000843 (SE 0,000295 ; 5/6 ; p=0,036) | −0,000999 (SE 0,000309 ; 5/6 ; p=0,023) | −0,001317 (SE 0,000085 ; 6/6 ; p<0,0001) |
| MoE − base384 (total, même MACs) | 93 700 vs 37 440 | 37 104 vs 36 864 | −0,002252 | −0,002488 | −0,002666 |

- `dense964` = `DenseBridgeMLP(hidden=964)` : 97×964 + 192 = **93 700 p**, exactement le compte du MoE ; 2×48×964 = 92 544 MACs/jeton ; porte |g| apprise 0,122–0,131. Fichiers `proto_dense964_s{0..5}.json` (`proto_attn.py --variant wide --hidden 964`).
- **Décomposition** : sur `clean_ext`, −0,002488 = −0,001490 (capacité, 60 %) + −0,000999 (routage, 40 %) ; sur `clean_large` : −0,002252 = −0,001409 (63 %) + −0,000843 (37 %) ; sur `val_sub256` : −0,002666 = −0,001349 (51 %) + −0,001317 (49 %).
- **Verdict** : le gain du MoE **n'est pas uniquement de la capacité**. La majorité (~60 % sur banc propre) vient bien des 56 260 paramètres ajoutés (le dense 964, avec 2,5× plus de MACs, capte −0,0014) ; mais à nombre de paramètres égal et avec 2,5× moins de MACs, le MoE top-1 reste devant le dense 964 de −0,00084 à −0,00132 bpc (5/6 à 6/6 ; p = 0,036 / 0,023 / <0,0001). Le routage top-1 apporte donc un supplément réel mais modeste.

**c) Arithmétique et routage (vérifiés, `src/test_moe_arith.py`, 6 tests verts).**
- **Paramètres** : LayerNorm 96 + partagé (48×192+192 + 192×48+48 = 18 672) + 4 experts (4 × 18 672 = 74 688) + routeur (48×4+4 = 196) + porte 48 = **93 700 p** ; total 605 538 + 93 700 = 699 238 p (+56 260 vs base384). Compté à la main et par `named_parameters()`.
- **MACs/jeton** : partagé 2×48×192 = 18 432 + **un seul** expert routé 18 432 + routeur 192 + porte 48 = **37 104** (hooks sur les `Linear` sur un forward réel : la somme des 4 experts exécutés vaut exactement 18 432 MACs/jeton, un jeton = un expert). Contrôles : base384 36 864 (+48 porte) ; dense964 92 544 (+48 porte).
- **Routage** : `probs = softmax(router(norm(h)))`, `top_probs, top_idx = probs.max(-1)` (argmax dur, un indice par jeton, `top_k=1` imposé — `top_k=2` lève `ValueError`). 4 experts + 1 partagé. La sortie est recalculée à la main et comparée : `delta = gate ⊙ (shared_out(gelu(shared_inp(x))) + p_top1 · experts_out[e*](gelu(experts_inp[e*](x))))` avec `e* = top_idx` — égal à 1e-6 près. **Ce n'est pas un mélange doux** (la somme des 4 experts pondérés par `probs` diffère de plus de 1e-3) **ni une moyenne de poids** (un MLP dense avec `W_moy = Σ_k p_k W_k` diffère aussi de plus de 1e-3).
- **Experts non sélectionnés** : modifier le biais d'entrée ou de sortie d'un expert non choisi ne change **pas** la sortie du jeton considéré (égalité exacte) ; le gradient d'un scalaire pris à ce jeton est nul pour les 3 experts non sélectionnés et non nul pour l'expert choisi.
- **Porte et aux** : `gate = 0` ⇒ `delta = 0` ; `aux = E · Σ_e f_e P_e ≥ 1`, égal à 1 quand charge et probabilités sont uniformes. Sur les 6 graines : charge 0,240–0,258 par expert, `top_prob` moyen 0,607–0,624, aux 1,0004–1,0061, porte |g| 0,183–0,195.
- **Correction top-2** : l'erreur d'arithmétique relevée par l'évaluateur (« +131 k p en top-2 avec E=4 », en réalité E=8) est corrigée au §2.4 ; le top-2 n'est pas implémenté ici (mêmes 93 700 p, +18 432 MACs/jeton).

---

## 5. Classement final gain / coût (MàJ 3)

| Rang | Proposition | Coût | Gain mesuré (MàJ 2) | Confiance | Pourquoi ce rang |
|---|---|---|---|---|---|
| 1 | **MoE fin sur le pont** (§2.4, §4.4, §4.9) | +56 260 p ; +0,04 % MACs vs v7 (×1,0004) ; top-1, FLOPs constants | vs base384, n=6 : **−0,00225** large, **−0,00249** ext, **−0,00267** val (6/6 ; p ≤ 0,0015) ; vs dense964 (même params, 2,5× MACs) : −0,00084 / −0,00100 / −0,00132 (5/6, 5/6, 6/6 ; p = 0,036 / 0,023 / <0,0001) | moyenne | Seul dispositif mesuré positif ; **~60 % du gain vs base384 est de la capacité** (dense964 seul : −0,0014), ~40 % du routage/archi à params égaux avec 2,5× moins de MACs ; routeur équilibré (0,24–0,26), porte 0,18–0,20 ; réserves : 400 pas gelés, un seul lr, pas de test long ni conjoint |
| 2 | **Pont d'attention causale** (§2.1, §4.1, §4.6, §4.7) | +9 312 p ; +3,4 % MACs (×1,034) | nul en gelé 400 pas (2 gr.) ; nul en conjoint 350 pas (`clean_large` +0,00101, 0/2 ; `clean_ext` −0,00052, 1/2) ; nul en gelé 700 pas (`clean_large` +0,00076, 0/2 ; `clean_ext` −0,00015, 2/2) | faible-moyenne | Coût marginal le plus faible, cible un manque structurel (aucune attention), littérature large ; mais aucun gain BPC mesuré, ni avec le dégel ni avec plus de pas. Reste pertinent seulement si un critère de copie/rappel est ajouté |
| 3 | **SDM / PKM jouet** (§2.2, §4.5) | +8 168 p ; +1,3 % MACs ; état 12 288 valeurs (×21) | `clean_large` +0,00019, `clean_ext` +0,00023 (0/2) ; `val_sub256` −0,00086 (2/2) ; 500 pas | faible-moyenne | Neutre/défavorable sur banc propre dans le SDM jouet N=256 gelé ; potentiel de capacité non testé (N=1024, contexte long, entraînement conjoint) |
| 4 | **Boucle du mixer + profondeur adaptative** (§2.3, §4.2) | +~50–300 p ; +1,7 % MACs par passe ; ×1,46 de temps forward par passe DeltaNet | nul (1 graine, 400 pas, 2e passe gelée) ; non testé au-delà (run > 5 min) | faible | Coût mural élevé, avertissement iso-depth, test le plus limité (1 graine, mixer gelé) |
| 5 | **Auto-distillation born-again** (§2.5, §4.3) | 0 à l'inférence ; +49 % de temps d'entraînement mesuré | nul (1 graine, 400 pas : `clean_ext` +0,00008, `clean_large` +0,00022) ; non testé au-delà | faible | Signal d'optimisation sans effet mesurable dans ce protocole ; validation coûteuse (2 passes ou 4 000 pas) |

**Note sur le classement** : un seul dispositif (MoE) a un gain mesuré positif (n=6, 400 pas, socle gelé), dont ~60 % est un effet de capacité chiffré par le contrôle dense964 ; les rangs 2 et 3 sont nuls sur banc propre mais gardent un intérêt structurel ; les rangs 4 et 5 sont nuls avec un seul essai. Le classement est une **priorisation d'effort**, pas un palmarès de gains prouvés.

---

## 5 bis. Recommandation finale : 2 idées à tester avec le protocole complet

1. **MoE fin top-1 sur le pont** (expert partagé 192 + 4 experts 192, routeur 48→4, top-1, perte aux 0,01 ; 93 700 p pour le pont ; 37 104 MACs/jeton contre 36 864 pour le pont dense). Seul dispositif mesuré positif sur 6 graines (400 pas gelés) : vs pont dense 384, −0,00225 `clean_large`, −0,00249 `clean_ext`, −0,00267 `val_sub256` (6/6 ; p ≤ 0,0015) ; mais ~60 % du gain est de la capacité (+56 260 p) : le contrôle dense964 (mêmes 93 700 p, 2,5× plus de MACs) capte −0,0014, et le MoE garde −0,00084 / −0,00100 / −0,00132 sur dense964 (p = 0,036 / 0,023 / <0,0001). À tester sur le protocole complet v7 600 conjoints + 800 gelés, contre `d_mlp384` **et** `d_mlp964`, avec le critère exact du §5 ter.
2. **Pont d'attention causale multi-tête** (2 têtes × 24, RoPE, 9 312 p, 21 552 MACs/jeton, +3,4 % sur v7). Coût marginal le plus faible du lot ; sur le BPC pur il est nul dans tous nos tests (gelé 400 pas, gelé 700 pas, conjoint 350 pas : `clean_ext` −0,00015 à −0,00052 ; `clean_large` +0,0008 à +0,0010) ; il ne se justifie que si le protocole complet juge aussi la copie / le rappel en contexte (banc E1) ou la tenue en contexte long, cibles que la littérature hybride (Hymba, Samba, Zamba2, GDN) associe à l'attention. À intégrer dans le pont (ou le tronc) et entraîner conjointement ; prévoir un critère de copie, sinon ne pas le retenir.

---

## 5 ter. Liste d'intégration et critère exact — protocole complet v7 (600 conjoints + 800 gelés)

**Liste d'intégration (MoE top-1, l'idée n°1)**
1. **Module** : reprendre `MoEBridge` de `src/proto_moe.py` (LayerNorm 48 → routeur `Linear(48, 4)` ; partagé `Linear(48, 192)` + `Linear(192, 48)` ; 4 experts `Linear(48, 192)` + `Linear(192, 48)` ; GELU ; porte 48 init 0,1 ; sorties experts × 0,5 à l'init) dans le modèle v7, en remplacement de `DenseBridgeMLP` à la même position (après `h = h + base.memory(h)`, avant `ctm`), sous le nom de bras `d_moe`. 93 700 p pour le pont, total 699 238 p (+56 260 vs `d_mlp384`).
2. **Forward** : identique à `d_mlp384` ; le wrapper (comme `PulseSprint` / `PulseMoE`) retourne `logits`, `aux` (Switch : `E · Σ_e f_e · P_e`, avec `f` = fraction de jetons routés vers e, `P` = probabilité moyenne du routeur) et `top_idx` pour la charge.
3. **Perte** : `loss = CE_LM + 0,01 · aux` dans les deux phases (600 conjoints puis 800 gelés) ; ne pas ajouter le terme aux au contrôle `ctrl` (socle seul).
4. **Journalisation** (à chaque éval) : `expert_load` (4 fractions), `top_prob_mean`, `gate_abs_mean`, `aux` ; alerte si une charge sort de [0,15 ; 0,35] ou si `aux > 1,10`.
5. **Contrôles à entraîner dans le même protocole** : `ctrl` (socle seul, 600 conjoints) et `d_mlp384` (déjà dans v7) ; **ajouter `d_mlp964`** = `DenseBridgeMLP(hidden=964)` (93 700 p, 92 544 MACs/jeton, porte 48 init 0,1) comme contrôle de capacité.
6. **Tests à porter** : `src/test_moe_arith.py` (6 tests verts : 93 700 p, 37 104 MACs, top-1 dur, sortie = partagé + p·expert(argmax), experts non sélectionnés sans effet ni gradient, porte/aux, refus de `top_k ≠ 1`).
7. **Graines** : 3 graines (0–2) pour un premier verdict ; 10 si l'effet attendu est < 0,005 bpc (règle de l'évaluateur).
8. **Fichiers à reprendre de cette veille** : `src/proto_moe.py` (module + wrapper), `src/test_moe_arith.py`, `src/proto_attn.py` (variante `wide`), `mesures/couts_variantes.json`, `mesures/synthese_proto_moe.json`, `synthese_proto_moe_vs_dense964.json`, `synthese_proto_dense964.json`.

**Critère exact (protocole v7, ordre B)**
- **Entraînement** : 600 pas conjoints (lots 3601..4200, lr socle 1,5e-3, lr ponts 3e-3) puis 800 pas ponts seuls (lots 2801..3600, socle figé, lr ponts 3e-3) ; AdamW wd 0,01, clip 1,0, batch 8, séquence 128 (référence : `repo/agents/assemblage-v7-propre`, `evaluation-chercheurs` P2).
- **Mesures** : `val_full` tous les 100 pas (6 points conjoints, 8 gelés) ; évaluation finale `clean_large` et `clean_ext` (bpc, plus bas = mieux) ; journaliser routeur, porte, aux.
- **Décision, appariée par graine, Δ = MoE − `d_mlp384`** :
  1. **Gain vs `d_mlp384`** : `clean_ext` Δ ≤ −0,002 bpc **et** ≥ 2/3 graines négatives (à 10 graines : ≥ 7/10 et p < 0,05) **et** `clean_large` Δ ≤ 0.
  2. **Pas de dégât en phase conjointe** : `val_full` final Δ ≤ +0,001 bpc.
  3. **Contrôle capacité** : si Δ(MoE − `d_mlp964`) > −0,0005 bpc sur `clean_ext` (moins de 2/3 graines négatives), le gain est attribué à la capacité et non au routage → retenir `d_mlp964` (ou un pont dense élargi) et rejeter le MoE comme gain de routage. Le MoE n'est retenu comme gain propre que si Δ(MoE − `d_mlp964`) ≤ −0,0005 bpc avec ≥ 2/3 graines négatives (seuil aligné sur le signal mesuré ici : −0,00100, 5/6, p=0,023).
  4. **Coût** : temps par pas du bras MoE ≤ 1,10× celui de `d_mlp384` (MACs +0,65 % + dispatch) ; sinon arrêter. À mesurer pendant le run v7 (aucune mesure de temps machine dans cette veille).
- **Lecture** : à 3 graines, le bruit inter-graines observé ici est SD ≈ 0,001 bpc sur `clean_ext` (n=6) ; un Δ de −0,002 est détectable à 3 graines, un Δ < 0,001 ne l'est pas.

---

## 6. Ce qui reste incertain

1. **Validité à 600 k** : toutes les preuves fortes (Hymba 300 M–1,5 B, Samba 3,8 B, Ouro 1,4 B, SDM 1,4–8 B, MixerLoop 15–110 M) sont à des échelles 25× à 10 000× plus grandes que P.U.L.S.E. Aucun résultat ici ne garantit un gain à 643 k sur 128 jetons.
2. **BPC vs rappel** : le BPC mesure la prédiction locale ; l'attention, SDM et le MoE visent surtout la copie et la capacité. Le banc E1 (suites tenues à l'écart, ExactMatch) dirait plus que `clean_ext`.
3. **Protocole gelé** : 400 pas sur le pont seul sous-estime probablement les greffes qui demandent un entraînement conjoint (surtout SDM, MoE, boucle). À l'inverse, 400 pas ne suffisent pas pour conclure qu'une idée est mauvaise.
4. **Puissance statistique** : n=2 (attn 400, attn 700, conjoint, SDM), n=6 (MoE, dense964), n=1 (loopmem, distill) ; bruit inter-graines ~0,002–0,003 bpc sur `clean_large` (SD des deltas MoE−base384 : 0,0007) ; deltas mesurés < 0,001 bpc sur `clean_large` non interprétables sans plus de graines.
5. **Coûts muraux** : seuls le profil de forward de la veille (§1, sans MoE, SDM, conjoint ni 700 pas) et les durées totales des runs (bornées à 5 min) existent ; aucun temps par étage n'a été mesuré pour les nouvelles variantes.
6. **Interaction avec le run 100 M jetons** : au moment de cette veille, `val_bpc_full` baisse encore (1,8364 à 20k pas → 1,8025 à 40k pas). Quelle couche devient limitante à 100 M jetons (pont, état, profondeur) n'est pas connu.
7. **Effets mixtes publiés** : SDM perd sur certaines tâches (RULER fwe, BoolQ) ; la distillation auto peut être neutre ; la récurrence est moins efficace qu'une couche neuve à calcul égal (φ=0,46).
8. **Implémentations** : SDM n'a pas de chemin CPU ; MixerLoop et MoD n'ont pas de code officiel trouvé ; une réimplémentation CPU doit être validée numériquement avant tout entraînement.
9. **MàJ 2 — MoE** : le gain repose sur 3 graines, 400 pas gelés, `clean_ext` p=0,097 ; il vient avec +56 260 paramètres et n'a été testé ni en socle dégelé, ni sur 100 M jetons, ni contre un pont dense élargi de même nombre de paramètres : on ne sait pas quelle part revient à la capacité ajoutée, au routage ou à l'initialisation. → **Résolu en MàJ 3** : sur 6 graines, capacité ≈ 60 %, routage/architecture ≈ 40 % (§4.9).
10. **MàJ 2 — autres tests** : l'entraînement conjoint n'a été fait que pour l'attention (socle lr 1e-3, pont lr 3e-3, 350 pas, 2 graines) ; ces lr sont arbitraires. Le SDM jouet utilise N=256 (12 288 valeurs) et non N=1024. Le test « plus de pas » ne couvre que l'attention (700 pas) ; la boucle et la distillation dépasseraient 5 min par run au-delà de 400 pas et n'ont pas été testées au-delà.
11. **MàJ 2 — temps machine** : aucune mesure de temps n'a été faite dans cette mise à jour ; les seuls coûts muraux cités sont ceux du profil de la veille (§1), et les MACs mesurés dans `mesures/couts_variantes.json` (forward, hors coût du backward).
12. **MàJ 3 — portée des contrôles de capacité** : `dense964` a 2,5× plus de MACs que le MoE, et le MoE garde 56 260 p de plus que `base384`. L'avantage résiduel du MoE sur `dense964` (−0,00084 à −0,00132 bpc, 5/6 à 6/6) est mesuré à 400 pas gelés, un seul lr, 6 graines ; les p-values sont indicatives (t apparié, normalité non testée). Ni le dégel, ni 100 M jetons, ni le top-2, ni MoD, ni le coût mural du dispatch ne sont testés ; l'initialisation du MoE diffère de celle du dense 964 (pas d'init commune possible entre architectures différentes).

---

## 7. Repro

Depuis `agents/veille-couches-raisonnement/` (worktree), avec le worktree local `sprint-ponts` (socle vendorisé, `work/base/base_s*.pt`, `work/full/sprint_base384_s0.pt`, `work/clean/*.csv` — **non versionnés**) :

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
SR="C:/Users/Camille/.config/freebuff-desktop/local-projects/434ac42d-4e9e-44b4-bd3d-5d35b5ceee3f/sprint-ponts/agents/sprint-ponts"

# Veille 1
python src/couts.py                 # mesures/couts.json (params, MACs)
python src/profile_temps.py         # mesures/profile_temps.json (temps muraux par étage)
python src/proto_attn.py --sprint-root "$SR" --variant attn --seed 0 --steps 400     # -> proto_attn400_attn_s0.json
python src/proto_attn.py --sprint-root "$SR" --variant attn --seed 1 --steps 400     # -> proto_attn400_attn_s1.json
python src/proto_attn.py --sprint-root "$SR" --variant loopmem --seed 0 --steps 400  # -> proto_attn_loopmem_s0.json
python src/proto_distill.py --sprint-root "$SR" --seed 0 --steps 400                  # -> proto_distill_s0.json
python src/aggregate_proto.py --variant attn
python src/aggregate_proto.py --variant loopmem

# Mise à jour 2 (chaque run ≤ 5 min, 1 thread, un seul processus à la fois)
python src/couts_variantes.py       # mesures/couts_variantes.json (params, MACs des variantes)
for s in 0 1 2; do python src/proto_moe.py --sprint-root "$SR" --seed $s --steps 400; done   # proto_moe_s*.json
python src/aggregate_pair.py --arm-pattern "proto_moe_s{seed}.json" \
  --ctrl-pattern "arm_base384_s{seed}.json" --seeds 0,1,2 --out synthese_proto_moe.json \
  --comparison "proto_moe − base384"
for s in 0 1; do python src/proto_attn.py --sprint-root "$SR" --variant base384 --seed $s --steps 500; done   # -> proto_base384_500_s*.json
for s in 0 1; do python src/proto_sdm.py --sprint-root "$SR" --seed $s --steps 500; done                      # proto_sdm_s*.json
python src/aggregate_pair.py --arm-pattern "proto_sdm_s{seed}.json" \
  --ctrl-pattern "proto_base384_500_s{seed}.json" --ctrl-dir same --seeds 0,1 --out synthese_proto_sdm.json \
  --comparison "proto_sdm − base384@500"
# entraînement conjoint socle + pont (socle dégelé, 350 pas)
for s in 0 1; do for v in base384 attn; do python src/proto_joint.py --sprint-root "$SR" --variant $v --seed $s --steps 350; done; done
python src/aggregate_pair.py --arm-pattern "proto_joint_attn_s{seed}.json" \
  --ctrl-pattern "proto_joint_base384_s{seed}.json" --ctrl-dir same --seeds 0,1 --out synthese_proto_joint.json \
  --comparison "conjoint : attn − base384"
# attention gelée à 700 pas vs contrôle à 700 pas (fichiers renommés proto_attn700_* après le run)
for s in 0 1; do python src/proto_attn.py --sprint-root "$SR" --variant attn --seed $s --steps 700; done
for s in 0 1; do python src/proto_attn.py --sprint-root "$SR" --variant base384 --seed $s --steps 700; done
python src/aggregate_pair.py --arm-pattern "proto_attn700_attn_s{seed}.json" \
  --ctrl-pattern "proto_attn700_base384_s{seed}.json" --ctrl-dir same --seeds 0,1 --out synthese_proto_attn700.json \
  --comparison "attn@700 − base384@700"

# Mise à jour 3 : 6 graines MoE, contrôles de capacité, test d'arithmétique et de routage
python src/test_moe_arith.py                                   # 6 tests verts (params, MACs, top-1 dur, sorties d'experts, porte, aux)
for s in 3 4 5; do python src/proto_moe.py --sprint-root "$SR" --seed $s --steps 400; done      # proto_moe_s3..5.json
for s in 0 1 2 3 4 5; do python src/proto_attn.py --sprint-root "$SR" --variant wide --hidden 964 --seed $s --steps 400; done  # -> proto_dense964_s*.json
python src/aggregate_pair.py --arm-pattern "proto_moe_s{seed}.json" --ctrl-pattern "arm_base384_s{seed}.json" \
  --seeds 0,1,2,3,4,5 --out synthese_proto_moe.json --comparison "proto_moe − base384 (6 graines)"
python src/aggregate_pair.py --arm-pattern "proto_moe_s{seed}.json" --ctrl-pattern "proto_dense964_s{seed}.json" --ctrl-dir same \
  --seeds 0,1,2,3,4,5 --out synthese_proto_moe_vs_dense964.json --comparison "proto_moe − dense964 (6 graines)"
python src/aggregate_pair.py --arm-pattern "proto_dense964_s{seed}.json" --ctrl-pattern "arm_base384_s{seed}.json" \
  --seeds 0,1,2,3,4,5 --out synthese_proto_dense964.json --comparison "dense964 − base384 (6 graines)"
```

Note : `proto_attn.py` écrit toujours `proto_attn_{variant}_s{seed}.json`. Après chaque série, les fichiers ont été renommés avec le nombre de pas (`proto_attn400_*`, `proto_base384_500_*`, `proto_attn700_*`) pour ne pas se recouvrir ; le JSON brut 400 pas de l'attention graine 0 a été écrasé par le run 700 pas avant le renommage et a été reconstruit depuis `synthese_proto_attn.json` (`reconstructed_from`). Pour la MàJ 3, `--variant wide --hidden 964` écrit `proto_attn_wide_s*.json`, renommés `proto_dense964_s*.json`. Le contrôle `arm_base384_s0..5.json` vient du worktree sprint-ponts (les graines 3–5 y ont été produites par l'équipe sprint à 16h41–16h46) ; nos réentraînements indépendants `proto_base384_400_s3..5.json` redonnent exactement les mêmes valeurs (reproductibilité au bit près).

Fichiers de ce dossier :
- `RAPPORT.md` — ce rapport.
- `src/proto_attn.py` — socle gelé + pont 384 + variantes `attn` (attention causale 2 têtes RoPE, 9 312 p), `loopmem` (2e passe DeltaNet, 48 p), `base384`, `wide` (contrôle de capacité : pont dense élargi, `--hidden 964` → 93 700 p).
- `src/test_moe_arith.py` — tests d'arithmétique et de routage du `MoEBridge` (6 tests : 93 700 p, 37 104 MACs, top-1 dur, sorties d'experts, gradient des experts non sélectionnés, porte/aux, refus top_k ≠ 1).
- `src/proto_distill.py` — auto-distillation born-again (enseignant gelé `sprint_base384_s0.pt`, CE + KL, T=2, λ=1).
- `src/proto_moe.py` — pont MoE fin top-1 (expert partagé + 4 experts 192, routeur 48→4, perte aux Switch) ; `src/proto_sdm.py` — SDM jouet CPU (clés-produit 16×16, 256 cases/tête, top_k=2, delta gatee) ; `src/proto_joint.py` — entraînement conjoint socle dégelé + pont (contrôle vs attention).
- `src/aggregate_proto.py`, `src/aggregate_pair.py` — agrégats appariés (moyenne, écart-type, SE, t, p indicatif).
- `src/couts.py`, `src/couts_variantes.py`, `src/profile_temps.py` — coûts en paramètres/MACs (socle et variantes) et temps muraux (veille 1 seulement).
- `mesures/*.json` — résultats bruts et synthèses : `couts.json`, `couts_variantes.json`, `profile_temps.json`, `proto_attn400_attn_s{0,1}.json`, `proto_attn_loopmem_s0.json`, `proto_distill_s0.json`, `proto_moe_s{0..5}.json`, `proto_base384_400_s{3,4,5}.json`, `proto_dense964_s{0..5}.json`, `proto_base384_500_s{0,1}.json`, `proto_sdm_s{0,1}.json`, `proto_joint_{base384,attn}_s{0,1}.json`, `proto_attn700_{attn,base384}_s{0,1}.json` et les synthèses `synthese_proto_{attn,loopmem,moe,sdm,joint,attn700,dense964,moe_vs_dense964}.json`.
- `work/` — logs, checkpoints et fichiers temporaires, **ignoré par git** (poids jamais commités).

---

## 8. Sources (vérifiées le 21/12/2026)

**Hybrides attention + état**
- Hymba : https://arxiv.org/abs/2411.13676 ; https://github.com/NVlabs/hymba ; https://developer.nvidia.com/blog/hymba-hybrid-head-architecture-boosts-small-language-model-performance
- Samba : https://arxiv.org/abs/2406.07522 ; https://github.com/microsoft/Samba
- Zamba2 : https://arxiv.org/abs/2411.15242
- Gated DeltaNet : https://arxiv.org/abs/2412.06464
- Hybrides BabyLM 2025 : https://aclanthology.org/2025.babylm-main.27.pdf
- Parallelizing Linear Transformers with the Delta Rule over Sequence Length : https://arxiv.org/abs/2406.06484 ; https://github.com/sustcsonglin/flash-linear-attention

**Mémoire et clés-produit**
- Sparse Delta Memory : https://arxiv.org/abs/2607.07386 ; https://github.com/facebookresearch/sparse-delta-memory ; https://lcabannes.github.io/sdm-blogpost/
- Product-Key Memory : https://arxiv.org/abs/1907.05242 ; https://github.com/facebookresearch/XLM/blob/main/PKM-layer.ipynb ; https://github.com/lucidrains/product-key-memory
- Memory Layers at Scale : https://arxiv.org/abs/2412.09764 ; https://github.com/facebookresearch/memory

**Profondeur récurrente**
- Huginn : https://arxiv.org/abs/2502.05171 ; https://huggingface.co/tomg-group-umd/huginn-0125
- Ouro / LoopLM : https://arxiv.org/abs/2510.25741 ; https://github.com/rkstgr/LoopLM ; https://ouro-llm.github.io/
- MixerLoop : https://arxiv.org/abs/2608.18230
- Iso-depth scaling : https://arxiv.org/abs/2604.21106 ; https://github.com/kschwethelm/looped-lm-scaling
- Loop Before You Leap : https://arxiv.org/abs/2611.06206 ; https://aclanthology.org/2026.babylm-main.43/
- Hyper-Connections : https://arxiv.org/abs/2409.19606

**Calcul adaptatif / MoE**
- DeepSeekMoE : https://arxiv.org/abs/2401.06066 ; https://github.com/deepseek-ai/DeepSeek-MoE
- Mixture-of-Depths : https://arxiv.org/abs/2404.02258
- Pause tokens : https://arxiv.org/abs/2310.02226

**Entraînement / inférence**
- GKD : https://arxiv.org/abs/2306.13649
- Progressive distillation : https://arxiv.org/abs/2410.05464 ; https://github.com/abhishekpanigrahi1996/ProgressiveDistillation
- Curriculum distillation : https://aclanthology.org/2025.emnlp-main.376/
- Auto-distillation BabyLM 2024 : https://aclanthology.org/2024.conll-babylm.3/
- s1 : https://arxiv.org/abs/2501.19393 ; https://github.com/simplescaling/s1
- LayerSkip : https://arxiv.org/abs/2404.16710 ; https://github.com/facebookresearch/LayerSkip
- Décodage spéculatif : https://arxiv.org/abs/2211.17192 ; https://aclanthology.org/2026.eacl-long.255.pdf
- Décodage contraint : https://aclanthology.org/2025.acl-industry.34.pdf

**Pistes écartées / contexte**
- LLM-JEPA : https://arxiv.org/abs/2509.14252 ; https://github.com/galilai-group/llm-jepa
- Coconut : https://github.com/facebookresearch/coconut ; critique https://aclanthology.org/2026.emnlp-main.186.pdf
- TTT : https://arxiv.org/abs/2407.04620 ; https://github.com/test-time-training/ttt-lm-pytorch
- Titans : https://arxiv.org/abs/2501.00663
- ATLAS : https://arxiv.org/abs/2505.23735
- LaCT : https://arxiv.org/abs/2505.23884 ; https://github.com/a1600012888/LaCT
- TTT-KV = linear attention : https://arxiv.org/abs/2602.21204
- Nested Learning : https://arxiv.org/abs/2512.24695
