# Rapport — invention d'une couche de calcul : NAB (neurones adressés, routage top-k)

Branche : `freebuff/invention-couche-calcul`, créée depuis `freebuff/sprint-ponts` (`0de584f`).
Dossier : `agents/invention-couche-calcul/`.
Machine : DESKTOP-K9A2S55, 1 thread (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0`),
torch 2.15.0+cpu, un seul processus à la fois. Une tranche d'entraînement `systeme-deux-phases`
tournait pendant les mesures des §1–§6 : elle n'a pas été touchée et **aucun chiffre de temps
machine n'est rapporté pour ces runs** (les champs de durée des JSON de contrôle copiés ont été
retirés pour la même raison). Cette tranche s'est terminée le 22/12/2026 à 01:16:28 ; la mise à
jour du §7 (banc indépendant) a été refaite ensuite et inclut un chrono mural. Tous les runs ont
passé la garde mémoire 5,80 Go (pic maximal observé ≈ 0,63 GiB) et la garde interne des 5 min
par run (`wall_guard_ok=true` dans chaque JSON).

> **Mise à jour du 22/12/2026 — banc indépendant.** `clean_ext` et `clean_large` sont des
> sous-chaînes de `val.txt` (232/232 et 116/116, vérifié ici) : leurs chiffres des §3–§4 sont
> gonflés en significativité par ce recouvrement. La mesure qui fait foi est celle du §7
> (banc Wikipédia indépendant, 6 graines, NAB contre `base384` et `dense771`, chrono mural).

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

## 7. Mise à jour — banc indépendant Wikipédia (22/12/2026)

### 7.1 Pourquoi : les anciens bancs vivent dans `val.txt`

Notre contrôle (`src/check_recouvrement.py`, `mesures/recouvrement.json`) contre `train.txt` +
`val.txt` du worktree `sprint-ponts` (4 603 786 jetons train + 527 089 jetons val ; 2 265 138 mots
train + 251 602 mots val ; hachage 128 bits des 8-grammes) :

| banc | phrases | dans train | dans val | 8-grammes jetons partagés (phrases / total) | 8-grammes mots partagés (phrases / total) |
|---|---:|---:|---:|---:|---:|
| `clean_ext` (ancien) | 232 | 0 | **232/232** | 229 / 9 405 | 180 / 3 862 |
| `clean_large` (ancien) | 116 | 0 | **116/116** | 113 / 3 512 | 90 / 1 429 |
| `wiki_ext` (nouveau) | 232 | 0 | 0 | 0 / 0 | 0 / 0 |
| `wiki_large` (nouveau) | 116 | 0 | 0 | 0 / 0 | 0 / 0 |

Les deux anciens bancs sont donc intégralement des sous-chaînes de `val.txt` ; leurs chiffres ne
sont pas un test indépendant.

### 7.2 Banc récupéré et contrôle de recouvrement

- Source : branche `freebuff/verification-sprint`, fichiers
  `agents/verification-sprint/bench/wiki_ext.csv`, `wiki_large.csv`, `meta.json`, copiés dans
  `assets/bench/` avec SHA-256 vérifiés (`src/common.py`). Source amont : split val du corpus
  frwiki du projet (1 M jetons, licence GFDL + CC BY-SA 4.0, Wikimedia Foundation), sélection
  seed 20261221.
- `wiki_ext.csv` : 232 phrases, **10 800 jetons évalués** (11 032 totaux), 24 938 caractères,
  SHA-256 `d9327479e97c8d0b09a0864ab7a3de424f37ea09260b4bea58ebebce41896a67` (recalculé, identique).
- `wiki_large.csv` : 116 phrases, **4 611 jetons évalués** (4 727 totaux), 11 024 caractères,
  SHA-256 `cfe99caa5f7f12c2d53c99df7a67d870bff69c2bce177a4af2d33244063eeee1` (recalculé, identique).
- Notre contrôle de recouvrement indépendant (`check_recouvrement.py`) contre `train.txt` +
  `val.txt` :
  - `wiki_ext` : **0 phrase exacte** (brute et espaces normalisés), **0 8-gramme de jetons BPE**,
    **0 8-gramme de mots** avec train+val ; 0 dans train, 0 dans val.
  - `wiki_large` : **0 phrase exacte**, **0 8-gramme de jetons**, **0 8-gramme de mots** ; 0 dans
    train, 0 dans val.
  - Croisé `wiki_ext` / `wiki_large` : 0 phrase, 0 8-gramme de jetons, 0 8-gramme de mots.
  - `meta.json` cohérent sur phrases, jetons évalués/totaux, caractères, SHA-256 et zéros.

### 7.3 Protocole et contrôle de fidélité

6 graines 0–5, socle `base_s{seed}.pt` (2800 pas) gelé, 400 pas, lots 2801..3200, batch 8,
séquence 128, lr 3e-3, AdamW wd 0,01, clip 1,0, 1 thread. NAB et `dense771` réentraînés ici
(checkpoints dans `work/ckpt`, non versionnés) ; `base384` réévalué depuis les checkpoints 400 pas
de `sprint-ponts/work/full` avec le même évaluateur (`src/eval_wiki.py`). Évaluation :
`evaluate_phrases_batched` batch 16, `model.eval()`, `torch.no_grad()` ; `val_sub256` = 256 fenêtres.
Δ = bras − contrôle (bpc plus bas = mieux) ; SE = écart-type apparié(ddof=1)/√6 ; p bilatéral
Student df = 5 ; graines gagnantes = Δ < 0.

**Contrôle de fidélité** (`mesures/fidelity_check.json`) :
- `base384` s0 réévalué sur l'ancien `clean_ext` = **2,0544981848821**, exactement la valeur du
  contrôle commité `arm_base384_s0.json` ; sur les 6 graines × 3 métriques anciennes, écart
  maximal **0,0** (égalité exacte).
- `base384` réévalué sur `wiki_ext` / `wiki_large` : identique aux JSON publiés par
  `freebuff/verification-sprint` pour les 6 graines (écart maximal **0,0**).
- NAB s0–2 et `dense771` s0–2 réentraînés : métriques anciennes identiques aux JSON de la
  première campagne (écart maximal **0,0**).
- Évaluation du checkpoint vs JSON d'entraînement : identique pour NAB et `dense771` (écart
  maximal **0,0**).

### 7.4 Résultats — deux bancs côte à côte (n = 6)

Bancs anciens (`clean_*`, dans `val.txt`, non indépendants) et bancs indépendants (`wiki_*`) :

| comparaison | banc | Δ moyen | SE | gagnantes | t | p | contrôle | bras |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **NAB − base384** | clean_ext (ancien) | −0,005805 | 0,000681 | 6/6 | −8,52 | 0,0004 | 2,049473 | 2,043667 |
| | **wiki_ext** | **−0,005782** | 0,002884 | **5/6** | −2,00 | **0,1013** | 3,346672 | 3,340890 |
| | clean_large (ancien) | −0,005361 | 0,000661 | 6/6 | −8,10 | 0,0005 | 1,892583 | 1,887221 |
| | **wiki_large** | **−0,006879** | 0,002395 | **5/6** | −2,87 | **0,0349** | 3,113593 | 3,106714 |
| **NAB − dense771** | clean_ext (ancien) | −0,004753 | 0,000588 | 6/6 | −8,09 | 0,0005 | 2,048420 | 2,043667 |
| | **wiki_ext** | **−0,004534** | 0,002292 | **5/6** | −1,98 | **0,1048** | 3,345424 | 3,340890 |
| | clean_large (ancien) | −0,004456 | 0,000617 | 6/6 | −7,22 | 0,0008 | 1,891677 | 1,887221 |
| | **wiki_large** | **−0,005718** | 0,001718 | **5/6** | −3,33 | **0,0208** | 3,112432 | 3,106714 |
| **dense771 − base384** | clean_ext (ancien) | −0,001052 | 0,000165 | 6/6 | −6,38 | 0,0014 | 2,049473 | 2,048420 |
| (capacité seule) | **wiki_ext** | **−0,001248** | 0,000691 | **5/6** | −1,81 | **0,1306** | 3,346672 | 3,345424 |
| | clean_large (ancien) | −0,000906 | 0,000140 | 6/6 | −6,45 | 0,0013 | 1,892583 | 1,891677 |
| | **wiki_large** | **−0,001161** | 0,000729 | **5/6** | −1,59 | **0,1720** | 3,113593 | 3,112432 |

Deltas par graine sur les bancs wiki (s0..s5) :
- NAB − base384 `wiki_ext` : +0,002221 / −0,005373 / −0,001331 / −0,017805 / −0,009415 / −0,002992
  (seule s0 perd) ; `wiki_large` : −0,005092 / −0,008835 / +0,002619 / −0,014937 / −0,009644 /
  −0,005387 (seule s2 perd).
- NAB − dense771 `wiki_ext` : +0,001474 / −0,002811 / −0,001130 / −0,013918 / −0,008360 /
  −0,002461 (seule s0 perd) ; `wiki_large` : −0,004994 / −0,007276 / +0,000771 / −0,011750 /
  −0,007398 / −0,003659 (seule s2 perd).

Pour mémoire, `val_sub256` (non concerné par la fuite) sur 6 graines : NAB − base384 −0,006391
(SE 0,000301 ; 6/6) ; NAB − dense771 −0,005275 (SE 0,000243 ; 6/6) ; dense771 − base384
−0,001117 (SE 0,000111 ; 6/6).

### 7.5 Verdict sur le banc indépendant

- **Le gain moyen de NAB tient ; il ne disparaît pas.** Contre `base384` : −0,005782 bpc sur
  `wiki_ext` (5/6, p = 0,101) et −0,006879 sur `wiki_large` (5/6, p = 0,035). Contre `dense771` :
  −0,004534 (5/6, p = 0,105) et −0,005718 (5/6, p = 0,021). La graine perdante est s0 sur
  `wiki_ext` et s2 sur `wiki_large`.
- **L'ancien banc ne gonfle pas la moyenne ici, mais il gonfle la certitude.** Les écarts moyens
  sur `clean_*` (−0,005805 / −0,005361 vs base384) sont du même ordre que sur `wiki_*`
  (−0,005782 / −0,006879) ; en revanche l'erreur-type est ~4× plus faible sur `clean_ext`
  (0,000681 vs 0,002884), ce qui transforme 5/6 et p = 0,10 en 6/6 et p = 0,0004. Sur le vrai
  banc, le gain n'est **statistiquement significatif à 5 % que sur `wiki_large`** ; sur
  `wiki_ext` (10 800 jetons), p = 0,101 : signal moyen cohérent (5/6), pas preuve forte.
- **La part capacité seule n'est pas significative sur le banc indépendant** : dense771 − base384
  = −0,001248 / −0,001161 (5/6, p = 0,13 / 0,17). Elle représente 17–22 % du gain moyen de NAB
  vs base384 ; 78–83 % viennent de l'écart NAB − dense771 à paramètres égaux (routage et
  granularité).
- **Ampleur** : ~0,006 bpc, soit 0,17 % relatif sur `wiki_ext` (3,3467 → 3,3409) et 0,22 % sur
  `wiki_large` (3,1136 → 3,1067). C'est petit en absolu et cela reste 400 pas gelés, un seul lr,
  6 graines, un seul domaine (Wikipédia).

### 7.6 Coût mural par pas (200 pas chronométrés par bras)

La tranche lourde `systeme-deux-phases` s'est terminée le 22/12/2026 à 01:16:28 (journal
orchestrateur : « toutes les tranches sont terminées »). Le chrono a donc été fait après :
1 thread, socle `base_s0.pt` gelé, seed 0, lots 2801..3000, batch 8, séquence 128, lr 3e-3,
AdamW wd 0,01, clip 1,0, 5 pas d'échauffement, puis **200 pas chronométrés** par bras
(`token_batch` + forward + backward + clip + `opt.step`), dans `src/chrono_pas.py` et
`mesures/chrono_pas.json` (détail par pas dans `chrono_pas_{base384,dense771,nab}.json`).

| bras | moyenne 200 pas | médiane 200 pas | total 200 pas | jetons/s | 50 premiers pas (moyenne / médiane) | ratio vs base384 | ratio vs dense771 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base384` | 272,7 ms | 258,2 ms | 54,55 s | 3 754,6 | 252,3 / 250,6 ms | ×1,00 | ×0,65 |
| `dense771` | 418,5 ms | 396,3 ms | 83,71 s | 2 446,6 | 380,0 / 377,2 ms | ×1,53 | ×1,00 |
| **NAB** | **793,4 ms\*** | **589,0 ms\*** | **158,68 s\*** | **1 290,6\*** | **531,1 / 523,7 ms** | **×2,91\*** (×2,11 aux 50 premiers pas ; ×2,28 en médiane) | **×1,90\*** (×1,40 aux 50 premiers pas ; ×1,49 en médiane) |

\* **Réserve de charge externe** : `base384` et `dense771` ont été chronométrés avant l'arrivée
d'autres processus Python d'autres worktrees (vers 11:15:31). Pendant le chrono NAB
(11:15:32–11:18:27), d'autres worktrees ont lancé 3 `mesurer_ancrage` (11:15:32), 4
`mesurer.py` (11:17:01) puis d'autres processus : les 50 derniers pas de NAB montent à
1 208 ms/pas en moyenne (1 165 ms en médiane), contre 531 ms pour les 50 premiers. La moyenne
NAB sur 200 pas est donc polluée par cette charge externe. Même la borne la plus favorable
(50 premiers pas, médiane 524 ms) reste ~2,0× `base384` et ~1,4× `dense771`.

**Verdict chrono** : oui, le temps par pas augmente nettement. NAB est ~2× plus lent que
`base384` (même nombre de MACs) et ~1,4× plus lent que `dense771` sur les pas les moins chargés ;
le ramassage `gather`/`scatter` des poids sélectionnés coûte cher en temps réel malgré un MACs
identique à `base384`. Le coût « iso-MACs » n'est pas un coût « iso-temps ».

### 7.7 Recommandation mise à jour

NAB reste le meilleur candidat testé, mais avec deux réserves nettes : le gain sur `wiki_ext`
n'est pas significatif à 5 % à 6 graines (p = 0,10), et le `gather` coûte plus cher en temps mural
que le pont dense. Avant toute intégration : (1) agrandir le banc indépendant ou ajouter un autre
domaine pour trancher un effet < 0,01 bpc ; (2) mesurer sur 6–10 graines le protocole complet
(socle dégelé) ; (3) optimiser ou remplacer le ramassage (`gather`/`scatter`) si le temps par pas
compte. Voir aussi `CONCEPT_NAB.md` §7 et `README.md`.
