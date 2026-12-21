# Rapport — invention d'une couche de calcul : NAB (neurones adressés, routage top-k)

Branche : `freebuff/invention-couche-calcul`, créée depuis `freebuff/sprint-ponts` (`0de584f`).
Dossier : `agents/invention-couche-calcul/`.
Machine : DESKTOP-K9A2S55, 1 thread (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0`),
torch 2.15.0+cpu, un seul processus à la fois. Une tranche d'entraînement `systeme-deux-phases`
tournait sur le PC : elle n'a pas été touchée et **aucun chiffre de temps machine n'est rapporté**
(les champs de durée des JSON de contrôle copiés ont été retirés pour la même raison). Tous les
runs ont passé la garde mémoire 5,80 Go (pic maximal observé ≈ 0,63 GiB) et la garde interne des
5 min par run (`wall_guard_ok=true` dans chaque JSON).

## 1. Ce qui a été lu et ce qui n'est pas refait

Rapports lus : `evaluation-chercheurs/SYNTHESE.md`, `veille-couches-raisonnement/RAPPORT.md`,
`sprint-ponts/RAPPORT.md`, `veille-couches-plasticite/RAPPORT.md`,
`sprint-reconnaissance/RAPPORT.md`, `assemblage-v7/RAPPORT.md`, `assemblage-v7-propre/RAPPORT.md`.

Déjà écartés (non reproposés tels quels) : JEPA/SG-JEPA, TTT/poids rapides/Titans, tête
spécialiste, raffineur de profondeur, PKM, MoE top-1 sur le pont (gain ~60 % capacité),
attention causale sur banc BPC, boucle mixer, distillation born-again, adaptateur étroit.
Socle : P.U.L.S.E. 605 538 p, BPE 1024, d_model 48, séquence 128 ; contrôle v7 = pont dense
48→384→48 (`DenseBridgeMLP`), 642 978 p, 634 819,5 MACs/jeton.

## 2. Idées produites

| idée | document | statut |
|---|---|---|
| **NAB** — pont à neurones adressés, routage top-k au niveau du neurone | `CONCEPT_NAB.md` | **prototypé et mesuré** (3 graines, contrôle apparié + contrôle de capacité) |
| **SURSAUT** — calcul conditionnel par erreur de prédiction interne | `CONCEPT_SURSAUT.md` | concept seul, **non testé** dans cette campagne |
| **VITAL** — neurones à vitalité et ré-adressage dynamique | `CONCEPT_VITAL.md` | concept seul, **non testé** dans cette campagne |

NAB est la seule idée mesurée ici ; les deux autres restent des propositions falsifiables avec
prédictions écrites, sans chiffre mesuré. Aucun résultat négatif mesuré dans cette campagne :
le résultat principal est positif sur ce protocole, avec les limites du §5.

## 3. Prototype NAB et résultat mesuré

Mécanisme (détail et formules dans `CONCEPT_NAB.md`) : pool de 512 neurones ; chaque neurone
a une adresse de routage `a_j`, une entrée `u_j` et une sortie `v_j`. Pour chaque jeton,
`J_t = top128(a_j·LN(h_t) + c_j)` ; seuls ces 128 neurones sont calculés (ramassage `gather`),
avec poids `w = 128·softmax(s_J)` et sortie résiduelle `g ⊙ Σ_{j∈J} w_j GELU(u_j·z + b_j) v_j`,
porte `g` init 0,1. Perte `CE_LM + 0,01·L_aux`, `L_aux = 512·Σ_j f_j P_j` (équilibrage).
Socle, CTM, raffineur, adaptateur et tête inchangés et gelés.

Coût exact (`mesures/couts.json`) :

| bras | params pont | params total | MACs pont / jeton | MACs total / jeton | ratio vs v7 |
|---|---:|---:|---:|---:|---:|
| contrôle `base384` | 37 440 | 642 978 | 36 864 | 634 819,5 | ×1,0000 |
| **NAB (N=512, k=128)** | **74 944** | **680 482** | **36 864** | **634 819,5** | **×1,0000** |
| contrôle capacité `dense771` (mêmes params) | 74 979 | 680 517 | 74 016 | 671 971,5 | ×1,0585 |
| référence veille `dense964` | 93 700 | 699 238 | 92 544 | 690 499,5 | ×1,0877 |
| référence veille `MoE fin top-1` | 93 700 | 699 238 | 37 104 | 635 059,5 | ×1,0004 |

NAB double la capacité du pont (+37 504 p, +5,8 % des paramètres totaux du modèle) **au même
coût en MACs** que le pont dense 384 ; le coût total v7 est inchangé (×1,0000).

### Protocole apparié

Socle `base_s{seed}.pt` (2800 pas) gelé, graines 0–2, 400 pas pont seul, lots 2801..3200,
batch 8, séquence 128, lr 3e-3, AdamW wd 0,01, clip 1,0, 1 thread. Bancs : `clean_large`
(116 phrases, 4 207 jetons), `clean_ext` (232 phrases, 10 818 jetons, critère principal),
`val_sub256` (256 fenêtres). Contrôle : `controles/arm_base384_s{0..2}.json`. Contrôle de
capacité `dense771` entraîné ici, mêmes graines/socle/lots/lr. Delta = bras − contrôle (bpc,
plus bas = mieux ; négatif = bras meilleur) ; SE = écart-type apparié(ddof=1)/√n ; p bilatéral
Student df = n−1.

**Contrôle de harnais** : notre bras `dense384` graine 0 (`mesures/proto_dense384_s0.json`)
redonne exactement le contrôle commité (`arm_base384_s0.json`) : écart 0,0 sur `clean_large`,
`clean_ext` et `val_sub256`. Le premier pas du contrôle donne 3,588551 identique au rapport
précédent.

### Résultats par graine

| graine | bras | clean_large | clean_ext | val_sub256 |
|---:|---|---:|---:|---:|
| 0 | base384 | 1,896100 | 2,054498 | 1,926893 |
| 0 | dense771 | 1,895060 | 2,053338 | 1,925988 |
| 0 | **NAB** | **1,891775** | **2,048927** | **1,920909** |
| 1 | base384 | 1,899824 | 2,057376 | 1,928467 |
| 1 | dense771 | 1,899038 | 2,056832 | 1,927515 |
| 1 | **NAB** | **1,893702** | **2,054451** | **1,923050** |
| 2 | base384 | 1,891412 | 2,046605 | 1,923603 |
| 2 | dense771 | 1,890148 | 2,045185 | 1,922124 |
| 2 | **NAB** | **1,886158** | **2,040443** | **1,916956** |

### Agrégats appariés (n = 3)

| comparaison | métrique | Δ moyen | SE | graines gagnantes | t | p |
|---|---|---:|---:|---:|---:|---:|
| **NAB − base384** | clean_large | **−0,005234** | 0,000519 | 3/3 | −10,09 | 0,0097 |
| | **clean_ext (critère)** | **−0,004886** | 0,000995 | **3/3** | −4,91 | **0,0391** |
| | val_sub256 | −0,006016 | 0,000355 | 3/3 | −16,93 | 0,0035 |
| **NAB − dense771** (mêmes params, NAB 2× moins de MACs du pont) | clean_large | **−0,004204** | 0,000602 | 3/3 | −6,99 | 0,0199 |
| | **clean_ext (critère)** | **−0,003845** | 0,000738 | **3/3** | −5,21 | **0,0350** |
| | val_sub256 | −0,004904 | 0,000221 | 3/3 | −22,21 | 0,0020 |
| **dense771 − base384** (effet capacité seul) | clean_large | −0,001030 | 0,000138 | 3/3 | −7,44 | 0,0176 |
| | clean_ext | −0,001041 | 0,000260 | 3/3 | −4,01 | 0,0569 |
| | val_sub256 | −0,001112 | 0,000184 | 3/3 | −6,04 | 0,0263 |
| **NAB − MoE fin** (réf. veille, mêmes seeds ; 74 944 p vs 93 700 p) | clean_ext | −0,002642 | 0,000359 | 3/3 | −7,35 | 0,0180 |
| | val_sub256 | −0,003456 | 0,000188 | 3/3 | −18,37 | 0,0030 |
| **NAB − dense964** (réf. veille, mêmes seeds ; 2,5× moins de MACs, 20 % moins de params) | clean_ext | −0,003305 | 0,000810 | 3/3 | −4,08 | 0,0552 |
| | val_sub256 | −0,004591 | 0,000171 | 3/3 | −26,82 | 0,0014 |

Lecture : le gain de NAB vs base384 (−0,00489 sur `clean_ext`) n'est pas qu'un effet de
capacité. À paramètres égaux, `dense771` ne gagne que −0,00104 vs base384, alors que NAB gagne
−0,00385 de plus que `dense771` avec 2× moins de MACs du pont. Le routage neuronal top-k
apporte donc ≈ 79 % du gain total (décomposition grossière : capacité ≈ −0,0010, routage ≈
−0,0038). NAB bat aussi le MoE fin de la veille (−0,00264 sur `clean_ext`) avec 20 % de
paramètres en moins et des MACs équivalents, et `dense964` avec 20 % de paramètres et 2,5×
moins de MACs de pont.

### Vérification des prédictions de `CONCEPT_NAB.md`

| prédiction (écrite avant mesure) | seuil | observé | verdict |
|---|---|---|---|
| H1 : NAB − base384 sur `clean_ext` | ≤ −0,0015 | −0,004886 (3/3, p=0,039) | **confirmée, dépassée** |
| H2 : NAB − dense771 sur `clean_ext` | ≤ −0,0003 | −0,003845 (3/3, p=0,035) | **confirmée, dépassée** |
| H3 : neurones morts ≤ 2 %, entropie ≥ 0,85, `L_aux` ≤ 1,05 | seuils | 0 % mort, entropie 0,9987–0,9989, aux 1,0175–1,0201 | **confirmée** |

Routeur (3 graines) : aucun neurone mort sur 52 428 800 sélections, charge minimale
0,00125–0,00135, charge maximale 0,00269–0,00279 (uniforme 1/512 = 0,001953), entropie
normalisée ≥ 0,9987. La porte `g` a **augmenté** de 0,1 (init) à 0,158–0,166 : l'optimiseur
amplifie le pont, contrairement aux portes d'attention/boucle/SDM qui shrinkaient.

### Ablation de la perte auxiliaire (1 graine, indicative)

Graine 0, `--aux-weight 0` (`mesures/ablations_aux0/proto_nab_s0.json`) : `clean_ext` 2,048735
contre 2,048927 avec λ=0,01 (écart −0,00019, favorable sans aux) ; `clean_large` 1,889980
contre 1,891775 (favorable sans aux) ; `val_sub256` 1,921081 contre 1,920909 (écart +0,00017).
Routeur toujours sain sans aux : 0 neurone mort, entropie 0,9944, charge max 0,00363,
`L_aux` moyen 1,0494. Le gain ne vient donc pas de la régularisation d'équilibrage ; celle-ci
reste utile comme garde-fou (elle borne la charge max) mais n'explique pas l'effet. n=1 :
signal indicatif, pas une preuve.

## 4. Verdict honnête

**Ce qui marche (sur ce protocole) :** NAB, le routage top-k au niveau du neurone avec
adresses apprises. À coût en MACs identique au pont dense 384 (et au coût total v7), il
améliore les trois bancs de façon cohérente : −0,00489 bpc sur le critère `clean_ext`
(3/3 graines, p=0,039), −0,00523 sur `clean_large`, −0,00602 sur `val_sub256`. Le contrôle de
capacité montre qu'environ 80 % de ce gain vient du routage neuronal lui-même et non des
37 504 paramètres ajoutés. Le routeur ne s'effondre pas (0 neurone mort, entropie 0,999) et
la porte du pont s'amplifie. L'ablation sans perte auxiliaire (1 graine) donne le même gain.

**Ce qui ne marche pas / n'est pas démontré :**
- **SURSAUT** et **VITAL** ne sont **pas testés** ici ; ce sont des concepts avec prédictions,
  pas des résultats. Aucune affirmation de gain ne les concerne.
- Le gain est **petit en absolu** : 0,00489 bpc, soit 0,24 % relatif sur `clean_ext`
  (2,0528 → 2,0479). Il ne démontre pas une augmentation « considérable » d'intelligence
  générale ; c'est un gain reproductible à coût constant sur un petit modèle et un banc BPC.
- **3 graines seulement**, un seul lr, 400 pas gelés, socle gelé, aucun test de copie/rappel,
  aucun entraînement conjoint, aucun run long (100 M jetons). `clean_ext` p=0,039 est
  marginal ; les p-values à n=3 sont indicatives (normalité non testée).
- **Coût mural non mesuré** (consigne : tranche lourde en cours). Le ramassage `gather` de
  NAB est plus gourmand en bande mémoire qu'un GEMM dense ; il pourrait être plus lent en
  temps mural que `dense771` malgré moins de MACs. À vérifier quand la tranche lourde sera finie.
- **Confusion capacité partielle** : NAB a 74 944 p contre 37 440 p pour base384. Le contrôle
  `dense771` (74 979 p) isole l'effet du routage à paramètres égaux, mais il a 2× plus de MACs
  du pont ; il n'existe pas de contrôle « mêmes params ET mêmes MACs » (impossible sans
  changer la taille du pool ou la largeur active).
- **Ablation aux n=1** ; pas de balayage de `k`, `N`, de l'échelle d'init de `v_j`, ni de la
  température du routeur.
- **Implémentation** : le `gather` de `(BT, k, d)` = 6,3 M valeurs par tenseur pour B=8,
  L=128 ; le pic RSS mesuré reste ≈ 0,63 GiB, très loin de la garde 5,80 Go.

## 5. Recommandations

1. **Retenir NAB** comme pont candidat et le tester sur le protocole v7 complet (600 pas
   conjoints + 800 pas gelés, 6–10 graines, `clean_large`/`clean_ext`) avant toute intégration.
2. **Dégeler le socle et prolonger** (≥ 4 000 pas, puis run long) : le routeur et les adresses
   ont été appris en 400 pas seulement ; le gain peut augmenter ou saturer.
3. **Tester le banc de copie/rappel E1** : le routage neuronal pourrait aider la
   spécialisation de circuits, mais ce n'est pas mesuré ici.
4. **Balayage léger** : `k ∈ {64, 128, 192}`, `N ∈ {512, 640}`, `λ_aux ∈ {0, 0.01}`, température
   et échelle d'init ; confirmer l'ablation sans aux sur 3 graines.
5. **Mesurer le temps mural après la fin de la tranche lourde** ; si le `gather` est trop lent,
   une variante « masque dense » (calcule les 512 pré-activations puis masque top-k) coûte
   1,57× le pont dense mais reste à ×1,036 du v7 — à comparer honnêtement.
6. **SURSAUT** est le deuxième test le plus prometteur (coût ≈ ×1,018 du v7, signal de
   surprise causal) ; **VITAL** demande un run plus long pour être jugé.

## 6. Repro

Depuis `agents/invention-couche-calcul/` (le dossier `work/` local avec les checkpoints de base
et `e10_tok.pt` est résolu automatiquement, ou via `--work-root` / `PULSE_WORK_ROOT`) :

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python src/couts.py                 # mesures/couts.json
python src/test_nab.py              # params, top-k, gradient hors sélection, causalité
python src/train_invention.py --variant dense --hidden 384 --seed 0 --steps 400   # contrôle exact
for s in 0 1 2; do
  python src/train_invention.py --variant nab --seed $s --steps 400
  python src/train_invention.py --variant dense --hidden 771 --seed $s --steps 400
done
python src/train_invention.py --variant nab --seed 0 --steps 400 --aux-weight 0 \
  --out-dir mesures/ablations_aux0
python src/aggregate.py --arm-dir mesures --arm-pattern "proto_nab_s{seed}.json" \
  --ctrl-dir controles --ctrl-pattern "arm_base384_s{seed}.json" --seeds 0,1,2 \
  --out mesures/synthese_nab_vs_base384.json --comparison "NAB - base384"
python src/aggregate.py --arm-dir mesures --arm-pattern "proto_nab_s{seed}.json" \
  --ctrl-dir mesures --ctrl-pattern "proto_dense771_s{seed}.json" --seeds 0,1,2 \
  --out mesures/synthese_nab_vs_dense771.json --comparison "NAB - dense771"
python src/aggregate.py --arm-dir mesures --arm-pattern "proto_dense771_s{seed}.json" \
  --ctrl-dir controles --ctrl-pattern "arm_base384_s{seed}.json" --seeds 0,1,2 \
  --out mesures/synthese_dense771_vs_base384.json --comparison "dense771 - base384"
```

Aucun poids, aucun `__pycache__`, aucun fichier de travail n'est versionné dans ce dossier.
