# Concept 1 — NAB : pont à neurones adressés (routage au niveau du neurone)

**Statut** : prototype mesuré (voir `RAPPORT.md` et `mesures/proto_nab_s*.json`).
**Prédictions ci-dessous : écrites avant le premier run.**

## 1. Problème visé

Le pont dense du socle v7 (`DenseBridgeMLP` 48→384→48) applique les **mêmes 384 neurones**
à chaque jeton. Les résultats antérieurs montrent que :
- le pont dense 384 apporte l'essentiel du gain v7 (−0,0107 bpc sur banc propre vs socle seul) ;
- le contrôle de capacité `dense964` (mêmes 93 700 p que le MoE, 2,5× plus de MACs) capture
  ~60 % du gain du MoE fin top-1 : une grande partie de l'effet venait de la **capacité** ;
- l'attention causale, la SDM jouet, la boucle du mixer et la distillation n'ont rien apporté
  sur le BPC à 400 pas gelés.

Question : peut-on obtenir la capacité d'un pont **2× plus large** (512 neurones) tout en
gardant le **même calcul** que le pont 384, en routant chaque jeton vers un sous-ensemble
de neurones individuels plutôt que vers des blocs « experts » entiers ? Le routage au niveau
du neurone donne 2^k combinaisons possibles d'unités actives par jeton, au lieu de E choix
d'experts ; c'est une hypothèse sur la **granularité du routage**, pas sur la taille des blocs.

## 2. Mécanisme exact

Soit `h_t ∈ R^48` l'état pré-pont du jeton `t` (`emb(x_t) + memory(h_t)` du socle gelé),
`z_t = LayerNorm(h_t)`.

Un pool de `N = 512` neurones possède chacun :
- des poids d'entrée `u_j ∈ R^48` et un biais `b_j` ;
- des poids de sortie `v_j ∈ R^48` ;
- une **adresse de routage** `a_j ∈ R^48` et un biais de routage `c_j` (indépendants de `u_j`).

Pour chaque jeton :
```
s_{t,j} = a_j^T z_t + c_j                       (score de routage, j = 1..512)
J_t     = TopK_k(s_t),  k = 128                  (128 neurones actifs sur 512, 25 %)
w_{t,j} = k * softmax_{l ∈ J_t}(s_{t,l})         (poids de sortie, moyenne ≈ 1)
φ_{t,j} = GELU(u_j^T z_t + b_j)                  (calculés SEULEMENT pour j ∈ J_t)
δ_t     = g ⊙ ( Σ_{j ∈ J_t} w_{t,j} φ_{t,j} v_j + b_v )
h_t     ← h_t + δ_t
```
`g ∈ R^48` est la porte vectorielle initialisée à 0,1 (comme le contrôle), `b_v = 0`.
Le reste du socle (CTM, raffineur, branches, adaptateur, norme, tête) est **inchangé et gelé**.
Seul le pont est entraîné.

Initialisation : `u` et routeur comme `nn.Linear(48, 512)` standard ; `v_j` tiré uniformément
dans `[-0,5/√k, +0,5/√k]` pour retrouver l'échelle de sortie du pont dense 384 (387 unités ×
poids initiaux `0,5/√384`) ; biais de sortie nul.

Perte auxiliaire d'équilibrage (pour éviter que quelques neurones accaparent tout le trafic) :
```
f_j = (# sélections de j) / (B·L·k)              (fraction des sélections, Σ_j f_j = 1)
P_j = moyenne_{t} softmax_{l=1..N}(s_{t,l})_j    (probabilité moyenne, Σ_j P_j = 1)
L_aux = N · Σ_j f_j P_j                          (= 1 si charge uniforme)
L = CE_LM + 0,01 · L_aux
```

## 3. Pourquoi cela pourrait augmenter l'intelligence sans coût explosif

- **Capacité à calcul constant** : 512 neurones stockés (74 944 p, ~2× le pont 384), mais
  seulement 128 activés par jeton. Le routage coûte 24 576 MACs/jeton, l'entrée et la sortie
  des 128 neurones sélectionnés coûtent 2 × 6 144 MACs : total **36 864 MACs/jeton**, soit
  exactement le coût du pont dense 384 (36 864 MACs/jeton). Le sac adaptateur (77,7 % des MACs
  du socle) n'est pas touché : le coût total v7 reste ≈ ×1,0000.
- **Routage plus fin que le MoE** : au lieu de choisir 1 bloc de 192 neurones parmi 4 (+ un
  expert partagé), chaque jeton choisit 128 neurones parmi 512. Chaque neurone porte sa propre
  adresse et sa propre sortie ; les combinaisons actives sont beaucoup plus nombreuses.
- **Spécialisation par adresse** : le routeur apprend une géométrie d'adresses où des jetons
  proches (même contexte local, même classe de fréquence) recrutent les mêmes neurones. C'est
  une forme de calcul conditionné par le contenu du jeton, sans attention ni état récurrent
  supplémentaire.

## 4. Coût estimé

| bras | params pont | params total | MACs linéaires / jeton (pont) | ratio vs v7 (634 819,5 MACs) |
|---|---:|---:|---:|---:|
| contrôle `base384` (dense 48→384→48) | 37 440 | 642 978 | 36 864 | ×1,0000 |
| **NAB (N=512, k=128)** | **74 944** | **680 482** | **36 864** | **×1,0000** |
| contrôle capacité `dense771` (mêmes params) | 74 979 | 680 517 | 74 016 | ×1,0585 |
| référence `dense964` (veille, 6 graines) | 93 700 | 699 238 | 92 544 | ×1,0877 |

Détail NAB : norme 96 + routeur 25 088 + entrées neurones 25 088 + sorties neurones 24 624
+ porte 48 = 74 944 p. MACs : routeur 24 576 + entrée sélectionnée 6 144 + sortie sélectionnée
6 144 = 36 864. (Biais, LayerNorm, GELU et porte non comptés, même convention que la veille.)
Mémoire d'activations : `B·L·k·d` = 1024×128×48 ≈ 6,3 M valeurs (~25 Mo fp32) par tenseur
ramassé, soit quelques centaines de Mo au pic avec le graphe — très en dessous de la garde 5,80 Go.
Le backward coûte ≈ 2× le forward, comme pour le contrôle.

## 5. Ce qui est falsifiable (prédiction chiffrée avant mesure)

Protocole apparié : socle `base_s{seed}.pt` gelé (2800 pas), 400 pas pont seul, lots
2801..3200, batch 8, séquence 128, lr 3e-3, AdamW wd 0,01, clip 1,0, 1 thread, graines 0–2.
Contrôle : JSON `controles/arm_base384_s*.json` (mêmes socles, mêmes lots, même lr).
Critère principal : **banc propre externe `clean_ext`** (232 phrases, 10 818 jetons, bpc plus
bas = mieux). Contrôle de capacité : `dense771` (mêmes paramètres, 2× MACs du pont), entraîné
dans le même protocole.

Prédictions :
1. **H1 (capacité + routage vs contrôle)** : Δ(N − base384) sur `clean_ext` ≤ **−0,0015 bpc**
   en moyenne à 3 graines (attendu ≈ −0,0020 ± 0,0007), avec au moins 2/3 graines négatives.
   Prédictions par banc : `clean_large` ≈ −0,0016 ; `val_sub256` ≈ −0,0012.
2. **H2 (routage vs capacité à paramètres égaux)** : Δ(N − dense771) sur `clean_ext` ≤
   **−0,0003 bpc** en moyenne (NAB utilise 2× moins de MACs du pont que dense771).
   Si H2 échoue (Δ ≥ −0,0003), le gain est attribué à la capacité seule, pas au routage neuronal.
3. **H3 (santé du routage)** : à la fin de l'entraînement, la fraction de neurones jamais
   sélectionnés sur les 400 pas est ≤ 2 %, l'entropie normalisée de charge ≥ 0,85, et `L_aux`
   moyen ≤ 1,05. Si la fraction morte > 20 % ou la charge s'effondre sur < 32 neurones, le
   mécanisme est rejeté comme routage.
4. **Décision** : Go seulement si H1 **et** H2 **et** H3 ; « capacité seule » si H1 sans H2 ;
   rejet si H1 échoue (Δ > −0,0005 ou < 2/3 graines gagnantes).

## 6. Risques

- **Effondrement du routage** : le routeur 512 voies est plus difficile à entraîner que 4 experts ;
  la perte auxiliaire peut être trop faible ou trop forte à 400 pas. Un neurone jamais choisi ne
  reçoit aucun gradient de tâche (seulement le gradient d'équilibrage via `P_j`).
- **Bruit du top-k dur** : les indices sélectionnés ne sont pas différentiables ; seuls `w` et les
  neurones choisis reçoivent le gradient de tâche. À 400 pas, le routeur peut rester proche de
  l'aléatoire.
- **Granularité excessive** : un neurone seul est une feature scalaire ; 128 features actives
  peuvent être moins expressives que 384 unités denses, même avec 512 adresses stockées.
- **Confusion capacité / routage** : sans `dense771`, un gain vs `base384` ne prouverait rien
  sur le routage. Le contrôle de capacité est donc indispensable.
- **Implémentation** : le ramassage (`gather`) des poids sélectionnés est plus lourd en bande
  mémoire qu'un GEMM dense ; le coût théorique en MACs ne garantit pas le temps mural.
- **Portée** : 400 pas gelés, un seul lr, 3 graines, banc propre externe de 10 818 jetons ;
  tout effet < ~0,001–0,002 bpc est sous la puissance statistique.

## 7. Résultats mesurés (ajout après mesure — les prédictions du §5 sont inchangées)

> **Avertissement (22/12/2026) :** les chiffres de ce §7 portent sur l'ancien banc `clean_*`,
> qui est entièrement contenu dans `val.txt` (232/232 et 116/116). Ils sont gonflés en
> significativité. La mesure qui fait foi est celle du banc indépendant Wikipédia, 6 graines,
> dans `RAPPORT.md` §7 : NAB − base384 = −0,005782 sur `wiki_ext` (5/6, p = 0,101) et
> −0,006879 sur `wiki_large` (5/6, p = 0,035) ; NAB − dense771 = −0,004534 (5/6, p = 0,105)
> et −0,005718 (5/6, p = 0,021).

Voir `RAPPORT.md` et `mesures/synthese_nab_vs_base384.json`, `synthese_nab_vs_dense771.json`,
`synthese_dense771_vs_base384.json`.

- **NAB − base384** (n=3) : `clean_ext` **−0,004886** (SE 0,000995 ; 3/3 ; p=0,039) ;
  `clean_large` −0,005234 (3/3 ; p=0,0097) ; `val_sub256` −0,006016 (3/3 ; p=0,0035).
- **NAB − dense771** (mêmes params, 2× moins de MACs du pont, n=3) : `clean_ext` **−0,003845**
  (SE 0,000738 ; 3/3 ; p=0,035) ; `clean_large` −0,004204 ; `val_sub256` −0,004904.
- **dense771 − base384** (capacité seule, n=3) : `clean_ext` −0,001041 (3/3 ; p=0,057).
- **H1, H2, H3 : confirmées** ; 0 neurone mort, entropie normalisée 0,9987–0,9989,
  `L_aux` moyen 1,0175–1,0201 ; porte `g` 0,1 → 0,158–0,166.
- **Ablation aux=0 (graine 0)** : `clean_ext` 2,048735 contre 2,048927 (λ=0,01), 0 neurone mort,
  entropie 0,9944 → le gain ne vient pas de la perte d'équilibrage (n=1, indicatif).
- Limites : 3 graines, 400 pas gelés, pas de test mural (tranche lourde en cours), pas de
  dégel du socle ni de run long. Détail complet dans `RAPPORT.md` §4.
