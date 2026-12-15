# P.U.L.S.E. — résultats mesurés

Chaque chiffre vient d'une commande exécutée. Les CSV sont dans `results/`.
Aucun résultat mesuré n'est extrapolé ; les projections sont signalées comme
telles. Quand une cible du document de conception n'est pas atteinte, c'est
écrit ici.

Machine : CPU seulement, 2 cœurs, PyTorch 2.15.0+cpu, Python 3.12.

## Vue d'ensemble

| exp. | question | commande | chiffre obtenu | cible P.U.L.S.E. | verdict |
|---|---|---|---|---|---|
| E1 (600 pas, tête de copie) | la génération suit-elle l'entraînement ? | `python experiments/e1_generation.py --seeds 0 --steps 600` | **free 1,000 / teacher 1,000 / gap 0,000** | free ≥ 0,90, gap ≤ 0,05 | **réussi** |
| E1 (600 pas, sans tête) | même question, modèle nu | `... --seeds 0 --steps 600 --copy-head 0` | free 0,648 / teacher 0,942 / gap 0,294 | idem | partiel : tendance oui, cible non |
| E1 long | même question, 3× plus de pas | `... --steps 1800 --tag _1800` | free 0,833 / teacher 0,975 / gap 0,142 | idem | **partiel** (l'écart se ferme, cible non atteinte) |
| E1 8 symboles | tentative de cible stricte | `... --steps 600 --symbols 8 --tag _sym8` | free 0,722 / teacher 0,912 / gap 0,190 | free ≥ 0,90, gap ≤ 0,05 | **échoué** (pire que 28 symboles) |
| E1 strict (2 seeds) | dernière tentative sérieuse : 3000 pas + bruit sur les tokens | `... --steps 3000 --noise 0.3 --noise-start 1000 --tag _strict_s0\|1` | seed 0 : free 0,668 / gap 0,265 ; seed 1 : free 0,598 / gap 0,323 | free ≥ 0,90 ou gap ≤ 0,05 | **échoué** : le bruit dégrade (free 0,78 → 0,67) |
| E1 + tête de copie | 1800 pas, 28 symboles, tête positionnelle | `... --steps 1800 --copy-head 1 --copy-aux 0.5 --tag _induction3` | **free 1,000 / gap 0,000** | free ≥ 0,90, gap ≤ 0,05 | **réussi** (+16,7 pts de free, coût 2 665 paramètres) |
| E2 | oubli catastrophique sur 6 tâches | `python experiments/e2_continual.py --seeds 0 1` | rétention ortho 0,997 vs naive 0,016 | rétention ≥ 0,90 et +0,30 contre la baseline | **réussi** (+0,981) |
| E3 | les patchs BLT réduisent-ils les FLOPs ? | `python experiments/e3_flops.py --seeds 0` | ratio 0,517 (48,3 % de moins) | réduction ≥ 20 % | **réussi** |
| E4 | auto-amélioration bornée (18,6 → 35,5) | `python experiments/e5_self_improve.py --seeds 0` | profondeur 1→8 : 0,941 → 0,939 (free 0,655 → 0,654) ; `grow()` puis 200 pas : 0,938 → 0,965, free 0,654 → 0,816, écart de logits 0,0 | +0,169 de gain par le raffinement | **échoué** pour le raffinement, **réussi** pour la croissance |
| E6 | la profondeur de réflexion sert-elle à quelque chose ? | `e6_depth.py --seeds 0 1 2` | compose : profondeur 1 = 0,771, profondeur 8 = 0,802 ; à l'inférence 0,805 à 1 comme à 8 pas | profondeur 8 > profondeur 1 | **échoué** : +3,1 points à l'entraînement, nuls à l'inférence |
| E6b | même question, tâche non parallélisable | idem, `compose_seq` | profondeur 1 = 0,676, profondeur 8 = 0,684 | profondeur 8 > profondeur 1 | **échoué** : moins de 1,2 point |
| E6c | même question, raffineur qui relit l'entrée à chaque pas | `e6_depth.py --seeds 0 1 2 --refiner cross --tasks compose_seq compose_seq:6` | à l'inférence : 0,673 → 0,689 (+1,6 pt) sur 4 pas ; 0,438 → 0,442 sur 6 pas | **+5 points à l'inférence** | **échoué** : +1,6 point au mieux, module retiré du design |
| E5 | ablation synchronisation CTM / nombre de ticks | `python experiments/e3_flops.py --seeds 0 --ablate` | ticks 8 = 0,856 ; ticks 1 = 0,856 ; sans synchronisation 0,845 | ticks 8 > ticks 1 de +0,05 ; sync ≥ sans sync | **échoué** pour les ticks, **réussi** pour la synchronisation (+0,011) |

## E1 — la génération suit l'entraînement (tendance, pas encore stricte)

Protocole : un lot neuf à chaque pas (sinon le modèle mémorise : 0,995 en train
contre 0,074 sur des séquences tenues à l'écart), évaluation sur 4 lots disjoints,
génération libre (le modèle se ré-alimente sans teacher forcing), ablation au pas 0.

Run de référence, `results/e1_generation.csv` :

| pas | teacher_acc | free_acc | gap | loss |
|---|---|---|---|---|
| 0 | 0,0312 | 0,0303 | 0,0010 | 3,6311 |
| 100 | 0,4316 | 0,1533 | 0,2783 | 2,2663 |
| 200 | 0,8926 | 0,5771 | 0,3154 | 0,4290 |
| 300 | 0,9248 | 0,6680 | 0,2568 | 0,2607 |
| 400 | 0,9404 | 0,7051 | 0,2354 | 0,2039 |
| 500 | 0,9473 | 0,7109 | 0,2363 | 0,1685 |
| 600 | 0,9424 | 0,6484 | 0,2939 | 0,1582 |

Run long, `results/e1_generation_1800.csv` (fichier séparé, 236 s) :

| pas | teacher_acc | free_acc | gap | loss |
|---|---|---|---|---|
| 0 | 0,0312 | 0,0303 | 0,0010 | 3,6311 |
| 900 | 0,9600 | 0,7842 | 0,1758 | 0,1411 |
| 1200 | 0,9629 | 0,8203 | 0,1426 | 0,1116 |
| 1500 | 0,9688 | 0,8145 | 0,1543 | 0,1006 |
| 1800 | 0,9746 | 0,8330 | 0,1416 | 0,0859 |

**Ce que E1 prouve :** la génération libre suit l'entraînement. Elle part du
hasard (0,030) et monte avec le teacher forcing (0,975 à 1800 pas). Les deux
courbes montent ensemble.

**Ce que E1 ne prouve pas :** l'égalité. À 600 pas, la génération libre perd 29
points ; à 1800 pas elle en perd encore 14. La cible stricte (free ≥ 0,90 et
gap ≤ 0,05) n'est pas atteinte. La cause est l'accumulation d'erreurs : en
génération libre, une erreur entre dans la mémoire et fausse la suite.

Note : un run diagnostic antérieur (script ad hoc, 1800 pas) donnait 0,955 /
0,790 / 0,165. Le run officiel du module d'expérience donne 0,975 / 0,833 /
0,142. Les deux sont réels ; c'est le second qui est conservé.

## E1 bis — tentative de cible stricte avec 8 symboles

`results/e1_generation_sym8.csv`, même protocole, alphabet réduit à 8 symboles
(85 s) :

| pas | teacher_acc | free_acc | gap |
|---|---|---|---|
| 0 | 0,0459 | 0,0430 | 0,0029 |
| 300 | 0,8721 | 0,6396 | 0,2324 |
| 600 | 0,9121 | 0,7217 | 0,1904 |

Verdict : **échoué**. La cible stricte n'est pas atteinte, et l'alphabet plus
petit ne suffit pas : teacher 0,912 (contre 0,942 à 28 symboles) et free 0,722.
La cause reste l'accumulation d'erreurs, pas la taille du vocabulaire.

## E2 — oubli catastrophique sur 6 tâches

Setup : traits aléatoires gelés (192 dims), seule la tête linéaire apprend.
6 tâches = 6 permutations des 32 symboles. Chaque tâche possède 32 colonnes de la
tête et lit uniquement ces colonnes (identité de tâche connue à l'évaluation).

`results/e2_summary.csv`, moyenne sur 3 seeds :

| méthode | exactitude propre | rétention (tâches 1-5 après la 6) | moyenne finale |
|---|---|---|---|
| naive | 0,948 | 0,016 | 0,159 |
| replay | 0,945 | 0,016 | 0,159 |
| ortho | 0,995 | 0,997 | 0,995 |
| ortho+replay | 0,995 | 0,997 | 0,995 |

Verdict : **réussi**, ortho − naive = +0,981 (cible +0,30). Un run antérieur à 3
seeds donnait 0,019 contre 0,994, soit +0,975 : même conclusion. Deux limites à dire :
la rétention de `ortho` vaut 1,0 par construction (les colonnes des anciennes
tâches ne sont jamais touchées), et le rejeu seul n'aide pas ici (une seule
matrice linéaire ne peut pas porter 6 cartes contradictoires).

## E3 — FLOPs par octet

Comptage analytique (1 multiplication-addition = 2 FLOPs), pas une mesure
matérielle. 4096 octets d'entropie synthétique, seuil 0,5.

| config | octets | patchs | FLOPs/octet | ratio |
|---|---|---|---|---|
| byte vs patch | 4096 | 2046 | 361 567 | 0,517 |

Verdict : **réussi**, 48,3 % de FLOPs en moins (cible ≥ 20 %). Limite : avec un
seuil 0 (aucune fusion), le ratio monte à 1,035 — les patchs ne gagnent que
lorsqu'ils fusionnent réellement.

## E4 — auto-amélioration bornée

`results/e5_self_improve.csv`, seed 0, 600 pas d'entraînement :

| étape | profondeur | teacher | free | écart de logits |
|---|---|---|---|---|
| entraîné | 1 | 0,9512 | 0,7314 | — |
| entraîné | 2 | 0,9492 | 0,7236 | — |
| entraîné | 4 | 0,9482 | 0,7158 | — |
| entraîné | 8 | 0,9482 | 0,7148 | — |
| après `grow()` | 8 | 0,9482 | 0,7148 | 0,0 |
| après croissance + 200 pas | 1 | 0,9697 | 0,8516 | — |
| après croissance + 200 pas | 8 | 0,9707 | 0,8574 | — |

Verdict : **échoué pour la profondeur de réflexion** (0,951 → 0,948, soit −0,003 ;
la référence 18,6 → 35,5 n'est pas reproduite), **réussi pour la croissance
bornée** : `grow()` ne change aucun logit (0,0 exactement), puis la branche
apporte +2,3 points de teacher et +14,3 points de génération libre. Le régime est
différent du document : notre modèle part de 95 %, pas de 18,6 %.

## E5 — ablation synchronisation et ticks

`results/e5_ablation.csv`, un seul modèle entraîné, évaluation à ticks variables :

| ticks | sync | teacher |
|---|---|---|
| 1 | oui | 0,8750 |
| 1 | non | 0,8516 |
| 2 | oui | 0,8750 |
| 4 | oui | 0,8750 |
| 8 | oui | 0,8750 |
| 8 | non | 0,8516 |

Verdict : **échoué pour les ticks** (aucun gain : 0,875 à 1 comme à 8 ticks),
**réussi pour la synchronisation** (+0,023 constant). La profondeur ne sert pas
après entraînement sur cette tâche ; elle sert pendant l'entraînement (le modèle
a été entraîné avec 8 pas de raffinement, E4).

## Harnais

`python experiments/run_all.py` exécute E1, E2, E4, E3 dans des processus séparés
(limite 540 s chacun) et écrit `results/summary.csv`. Un CSV manquant donne
`status = failed` et un code de sortie non nul. `--dry-run` liste les commandes
sans rien exécuter.

## E1 ter — dernière tentative stricte (3000 pas, bruit sur les tokens)

Protocole identique, 28 symboles, 3000 pas, 2 seeds. À partir du pas 1000, 30 %
des tokens de la région réponse sont remplacés par un symbole aléatoire (forme bon
marché du scheduled sampling, un seul passage avant).

| seed | pas | teacher | free | gap |
|---|---|---|---|---|
| 0 | 0 | 0,0312 | 0,0303 | 0,0010 |
| 0 | 500 | 0,9473 | 0,7109 | 0,2363 |
| 0 | 1000 (bruit) | 0,9609 | 0,7812 | 0,1797 |
| 0 | 1500 | 0,9199 | 0,5752 | 0,3447 |
| 0 | 3000 | 0,9326 | 0,6680 | 0,2646 |
| 1 | 0 | 0,0254 | 0,0312 | −0,0059 |
| 1 | 1000 (bruit) | 0,9424 | 0,7588 | 0,1836 |
| 1 | 1500 | 0,9004 | 0,5879 | 0,3125 |
| 1 | 3000 | 0,9209 | 0,5977 | 0,3232 |

Verdict : **échoué**. Le bruit ne corrige pas l'accumulation d'erreurs, il
l'aggrave : teacher passe de 0,961 à 0,933 et free de 0,781 à 0,668 (seed 0). Les
deux seeds perdent après le pas 1000. Aucun essai supplémentaire ne sera fait.

## E1 quater — tête de copie positionnelle : la cible stricte passe

Commande : `python experiments/e1_generation.py --seeds 0 --steps 1800
--copy-head 1 --copy-aux 0.5 --tag _induction3` (308 s, 28 symboles).
CSV : `results/e1_generation_induction3.csv`.

| pas | teacher_acc | free_acc | gap | loss |
|---|---|---|---|---|
| 0 | 0,0400 | 0,0479 | −0,0078 | 3,4255 |
| 300 | 1,0000 | 1,0000 | 0,0000 | 0,0000 |
| 600 | 1,0000 | 1,0000 | 0,0000 | 0,0000 |
| 900 | 1,0000 | 1,0000 | 0,0000 | 0,0000 |
| 1200 | 1,0000 | 1,0000 | 0,0000 | 0,0000 |
| 1500 | 1,0000 | 1,0000 | 0,0000 | 0,0000 |
| 1800 | 1,0000 | 1,0000 | 0,0000 | 0,0000 |

**Cible stricte : réussie** (free ≥ 0,90 et gap ≤ 0,05). Gain : free 0,833 →
1,000 (+16,7 points), gap 0,142 → 0,000 (−14,2 points) contre le meilleur essai
sans mécanisme (essai 2). Coût : 2 665 paramètres, soit 121 715 au total contre
119 050 sans la tête (+2,24 %, toujours < 5 M).

### Pourquoi la correspondance de contenu a échoué d'abord

Deux essais avant celui-ci, tous deux négatifs :

| essai | mécanisme | teacher | free | statut |
|---|---|---|---|---|
| 5 | q/k appris, similarité cosinus, porte initiale 0,12 | 0,753 | 0,329 | échoué |
| 6 | q/k initialisés à l'identité, température 0,1 | 0,753 | 0,329 | échoué |

Les deux CSV de ces essais n'ont pas été conservés : le mécanisme a été remplacé
par la version positionnelle, ces fichiers ne sont plus reproductibles avec le
code actuel. Les chiffres sont ceux imprimés par les deux runs (1800 pas chacune,
courbe plate dès le pas 300, loss 0,348).

Les deux plafonnent dès le pas 300 (loss 0,348, free 0,329). Cause mesurée :
sur 16 symboles tirés parmi 28, 1 276 invites sur 1 280 (**99,7 %**) contiennent au
moins un doublon. Un même symbole a donc plusieurs successeurs possibles dans
l'invite, et aucune correspondance de contenu ne peut trancher : la tête copie
le successeur de la mauvaise occurrence. Mesure :
`python -c "... tasks.make('copy', ...)"` → 1 276 / 1 280.

### Mécanisme retenu : copie par position

Pour chaque position `t`, la tête apprend une distribution sur les distances
`k ∈ [1, 40]` (softmax conditionné par l'état `h`), puis copie `x[t-k]`.
Comme `k ≥ 1`, elle ne lit que le passé (test de causalité dans
`tests/test_induction.py`). Le mélange avec la sortie du modèle est une porte
apprise `sigmoid(copy_gate(h))`, et la tête est entraînée par une perte
auxiliaire (`--copy-aux 0.5`) sur les mêmes étiquettes.

Limites, à ne pas masquer : la distance apprise est une constante (16) qui
convient parce que **toutes les séquences du protocole ont la même longueur**
(33). Avec des longueurs variables, il faudrait retrouver la distance par
séquence : non testé. Et le gain vient d'un mécanisme conçu puis supervisé, pas
d'une capacité qui émerge de l'entraînement seul.

## E6 — premier essai (raffineur GRU) : cause mesurée

Commande : `python experiments/e6_depth.py --seeds 0` (145 s).
CSV : `results/e6_depth.csv`, `results/e6_trajectory.csv`.

Nouvelle tâche `compose` : `BOS c1 c2 c3 SEP q ans`, où `ans` est `q` passé dans
trois permutations fixes choisies par `c1 c2 c3`. Une seule position est notée,
elle demande trois substitutions en chaîne. Hasard = 0,036.

| config | profondeur | exactitude |
|---|---|---|
| entraîné à profondeur 1 | 1 | 0,836 |
| entraîné à profondeur 8 | 1 | 0,781 |
| entraîné à profondeur 8 | 2 | 0,797 |
| entraîné à profondeur 8 | 4 | 0,813 |
| entraîné à profondeur 8 | 8 | 0,820 |
| non entraîné | 8 | 0,031 |
| 300 pas, BPTT complet | 8 | 0,641 |
| 300 pas, gradient 1 pas | 8 | 0,820 |
| copie, profondeur 1 (300 pas) | 1 | 0,936 |
| copie, profondeur 8 (300 pas) | 8 | 0,943 |

Quatre causes testées, une seule tient :

1. **Le raffineur apprend** : 0,031 sans entraînement contre 0,820 entraîné. Ce
   n'est pas un module mort.
2. **Les pas se ressemblent** : cosinus entre états successifs 0,992 → 0,9997, et
   changement relatif 0,740 → 0,041. La boucle est contractante : elle atteint un
   point fixe en deux pas, les six suivants ne changent presque rien.
3. **Le gradient approché n'est pas la limite** : à budget égal (300 pas), le
   BPTT complet fait 0,641 contre 0,820 pour le gradient à un pas. Dérouler la
   boucle ne paie pas ici.
4. **La tâche n'est pas trop facile** (0,836 < 1), mais elle est *parallélisable* :
   les trois symboles de chaîne sont visibles dans l'invite, donc un seul passage
   d'attention suffit à composer les trois permutations. Rien n'oblige à itérer.

Verdict : la profondeur n'apporte rien parce que la boucle converge au pas 2 et
que les tâches testées se résolvent en un passage. Ce n'est ni un problème de
crédit assigné (cause 3) ni un raffineur qui n'apprend pas (cause 1).

## E6 / E6b — second essai : raffineur non contractant et tâche séquentielle

Commande : `python experiments/e6_depth.py --seeds 0 1 2` (282 s).
CSV : `results/e6_depth.csv`, `results/e6_trajectory.csv` (3 seeds).

Deux changements par rapport au premier essai.

1. **Nouveau raffineur** (`pulse/refine.py`, `ResidualRefiner`, utilisé par défaut ;
   `refiner="gru"` garde l'ancien). État auxiliaire persistant sans porte d'oubli,
   résidu normalisé sur la sphère unité, et un biais d'indice par pas pour que
   chaque pas applique une variante différente de la mise à jour. La sortie reste
   `norm(x + état)` : sans le terme `x`, l'ablation E3 tombait de 0,856 à 0,169.
2. **Nouvelle tâche `compose_seq` (E6b)** : même chaîne, mais appliquée un élément
   à la fois. L'entrée ne contient que `BOS q c1..c4` ; la valeur courante est notée
   après chaque élément mais n'est **jamais** réinjectée en entrée. Le modèle doit
   la garder dans son état, et aucune copie parallèle de la réponse n'existe.

### Le cosinus entre pas successifs

| version | pas 1→2 | pas 7→8 (3 seeds) | changement relatif au pas 7→8 |
|---|---|---|---|
| GRU (premier essai) | 0,992 | 0,9997 | 0,041 |
| résidu, `compose` | 0,799 / 0,919 / 0,962 selon le pas | 0,9925 / 0,9916 / 0,9893 | 0,140 |
| résidu, `compose_seq` | 0,887 / 0,943 / 0,967 | 0,9947 / 0,9925 / 0,9943 | 0,092 |

Verdict partiel : la boucle ne s'écrase plus autant — le changement relatif triple
(0,041 → 0,14), le cosinus au premier pas tombe à 0,80 — mais la **cible < 0,99 au
pas 8 n'est pas atteinte** (0,9893 sur un seul seed, 0,991 et 0,994 pour les
autres). La direction du résidu se fige encore à mesure que l'état auxiliaire
sature.

### Profondeur 1 contre 8, trois seeds

| tâche | profondeur 1 | profondeur 8 | delta par seed |
|---|---|---|---|
| `compose` (parallèle) | 0,771 | 0,802 | +4,7 / −0,8 / +5,5 points |
| `compose_seq` (séquentielle) | 0,676 | 0,684 | +0,8 / +0,6 / +1,2 point |

À l'inférence, la profondeur ne change rien sur les deux tâches : le modèle
entraîné à 8 pas donne 0,805 à 1, 2, 4 et 8 pas (`compose`), et 0,668 → 0,674
(`compose_seq`). À budget égal (300 pas), le BPTT complet reste derrière le
gradient à un pas : 0,625 contre 0,805 sur `compose`, 0,557 contre 0,674 sur
`compose_seq`. Sans entraînement : 0,023 et 0,018 (hasard 0,036), donc le
raffineur apprend bien quelque chose.

### Décision

La profondeur ne paie pas, même sur la version où elle devrait servir. Le gain
d'exactitude dû à un entraînement à 8 pas est de +3,1 points en moyenne sur
`compose`, avec un seed négatif : ce n'est pas un effet stable, et il est nul à
l'inférence — or c'est l'inférence que le design promet. Sur `compose_seq`, le
gain est sous 1,2 point.

Cause structurelle : après le premier mélange, la boucle de raffinement ne relit
plus l'entrée. Itérer sur un état figé ne peut pas produire de nouvelle lecture,
donc chaque pas supplémentaire ne fait que retoucher le même vecteur.

**Décision de design : le module 2 est retiré sous sa forme boucle.** Le modèle
garde un seul bloc de raffinement (`n_steps=1`). Le nombre de paramètres ne change
pas (103 372 avec 1 ou 3 pas : la boucle réutilise les mêmes poids), mais le coût
par position baisse linéairement (formule E3), et le design ne promet plus une
capacité qu'aucune mesure ne soutient. Garder la profondeur exigera un raffineur
qui relit l'entrée à chaque pas, plus une tâche dont les étapes intermédiaires
sont réellement nécessaires.

### E6c — dernier essai : raffineur à attention croisée

Commande : `python experiments/e6_depth.py --seeds 0 1 2 --refiner cross --tasks
compose_seq compose_seq:6` (330 s). CSV : `results/e6_depth_cross.csv`,
`results/e6_trajectory_cross.csv`.

Le raffineur `cross` relit l'entrée figée à **chaque** pas : une attention
croisée causale construit l'état à partir de `W_q z_k + e_k` vers les clés/valeurs
de l'entrée, plus l'état auxiliaire accumulé (sans porte d'oubli) et un vecteur
d'appartenance au pas. Le résidu est normalisé et l'état n'est jamais réinjecté
seul. Deux tâches : `compose_seq` (4 substitutions) et `compose_seq:6`
(6 substitutions). Mêmes seeds, mêmes budgets que E6b.

| tâche | profondeur 1 | profondeur 8 | delta par seed | à l'inférence, 1 → 8 pas |
|---|---|---|---|---|
| `compose_seq` (4 pas) | 0,676 | 0,689 | −0,2 / +2,7 / +1,6 pts | **0,673 → 0,689 (+1,6 pt)** |
| `compose_seq:6` (6 pas) | 0,459 | 0,442 | −2,1 / −1,0 / −1,8 pts | 0,438 → 0,442 (+0,4 pt) |

Cosinus entre pas successifs, au pas 8 : 0,980 / 0,992 / 0,986 sur `compose_seq`
(moyenne 0,986, **cible < 0,99 tenue sur deux seeds sur trois**), et 0,945 / 0,988 /
0,989 sur `compose_seq:6` (moyenne 0,974). Le premier pas tombe à 0,87–0,96 : la
boucle tourne vraiment. BPTT complet contre gradient à un pas : 0,574 contre 0,670
sur `compose_seq`. Non entraîné : 0,022 et 0,033 (hasard 0,036).

Le même protocole avec le raffineur résiduel (`results/e6_depth_residual.csv`) :
0,676 → 0,684 sur `compose_seq`, 0,459 → 0,448 sur `compose_seq:6`.

**Verdict : la profondeur ne paie pas.** Le meilleur gain à l'inférence est +1,6
point sur `compose_seq`, loin des +5 points demandés ; sur la chaîne de 6 pas, le
gain est nul (+0,4) et l'entraînement à 8 pas est même moins bon. La cible de
cosinus est approchée, pas dépassée.

## Remise à zéro des résultats comparables (raffineur GRU → résidu)

L'ancienne synthèse est conservée dans `results/summary_gru.csv`.
`python experiments/run_all.py` : 25 métriques, **0 échec**, 284,9 s ;
`results/summary.csv`.

| expérience | avant (GRU) | après (résidu) | écart |
|---|---|---|---|
| E1 free / gap (600 pas, tête de copie) | 1,000 / 0,000 | 1,000 / 0,000 | inchangé |
| E2 rétention ortho (seeds 0 et 1) | 0,994 / 1,000 | 0,994 / 1,000 | inchangé |
| E4 profondeur 1→8 | 0,951 → 0,948 | 0,941 → 0,939 | −1,0 point, même verdict |
| E4 croissance puis 200 pas | 0,948 → 0,971, free 0,715 → 0,857 | 0,938 → 0,965, free 0,654 → 0,816 | −0,6 point |
| E5 ticks 1 / 8 | 0,875 / 0,875 | 0,856 / 0,856 | −1,9 point |
| E5 sans synchronisation | 0,852 | 0,845 | −0,7 point |
| E3 ratio FLOPs patchs | 0,517 | 0,517 | inchangé |

Aucune expérience ne change de verdict. Le nouveau raffineur coûte 15 678
paramètres de moins (103 372 contre 119 050) et perd 1 à 2 points sur les tâches
d'identité/d'ablation, sans casser E1, E2 ni la croissance.

## Tous les essais E1, une ligne par essai

| essai | réglage | meilleur free | meilleur gap | verdict |
|---|---|---|---|---|
| 1 | 600 pas, 28 symboles, sans bruit | 0,648 | 0,236 | échoué (cible stricte) |
| 2 | 1800 pas, 28 symboles, sans bruit | **0,833** | **0,142** | échoué (cible stricte), meilleur résultat global |
| 3 | 600 pas, 8 symboles, sans bruit | 0,722 | 0,190 | échoué |
| 4 | 3000 pas, 28 symboles, bruit dès 1000, seeds 0 et 1 | 0,668 / 0,598 | 0,265 / 0,323 | échoué, le bruit dégrade |
| 5 | 1800 pas, tête de copie par contenu, q/k appris | 0,329 | 0,424 | échoué, plafond dès le pas 300 |
| 6 | 1800 pas, tête de copie par contenu, q/k = identité | 0,329 | 0,424 | échoué, même plafond |
| 7 | 1800 pas, tête de copie par position (`--copy-aux 0.5`) | **1,000** | **0,000** | **réussi** |

L'essai 7 atteint la cible stricte (free 1,000, gap 0,000). Sans mécanisme de
copie, le meilleur chiffre reste free 0,833 avec un gap de 0,142 (essai 2).

## Ce qui est prouvé

- La génération libre suit l'entraînement : elle part du hasard (0,030) et monte
  avec le teacher forcing jusqu'à 0,833. Les deux courbes montent ensemble.
- La croissance à porte nulle ne dégrade rien : écart de logits exactement 0,0.
  Après entraînement de la branche : +2,6 points de teacher et +16,2 points de free.
- Les blocs orthogonaux protègent de l'oubli : rétention 0,994 à 1,000 contre 0,013
  à 0,019 sans protection, sur 6 tâches enchaînées (+0,981).
- La tokenisation par patchs réduit les FLOPs par octet de 48,3 % (ratio 0,517),
  quand les patchs fusionnent.
- La synchronisation CTM ajoute +0,011 d'exactitude à profondeur égale (0,856
  contre 0,845), sans changer le verdict sur les ticks.
- **La cible stricte E1 passe** avec la tête de copie positionnelle : free 1,000,
  gap 0,000, en 300 pas, contre free 0,833 / gap 0,142 sans mécanisme. La tête
  coûte 2 665 paramètres (121 715 au total, +2,24 %).
- La correspondance de contenu ne peut pas copier cette tâche : 99,7 % des invites
  contiennent un doublon, donc plusieurs successeurs sont possibles pour le même
  symbole. Mesuré, pas supposé.
- La profondeur ne sert pas, et ce n'est pas un artefact d'un raffineur mort :
  0,023 non entraîné contre 0,802 entraîné. Deux raffineurs (GRU contractant, puis
  résidu normalisé à état auxiliaire persistant) et deux tâches (parallèle, puis
  séquentielle) donnent le même résultat : profondeur 1 et profondeur 8 se valent
  à l'inférence. Le BPTT complet fait pire que le gradient à un pas à budget égal.
- Un raffineur qui ne relit pas l'entrée ne peut pas fabriquer de nouvelle
  information : c'est la cause structurelle du résultat négatif.
- Tous les modules tiennent leur budget : 139 tests verts, modèle complet à
  103 372 paramètres (106 037 avec la tête de copie, < 5 M), runs de 6 s à 285 s
  (< 10 min).

## Ce qui n'est pas prouvé

- **La cible stricte E1 sans mécanisme dédié** : sans tête de copie, la génération
  libre reste 14 points sous le teacher forcing au mieux (0,833 contre 0,975).
  Quatre essais, quatre échecs. La réussite vient d'un mécanisme conçu puis
  supervisé, pas d'une capacité qui émerge.
- **La copie à longueur variable** : la distance apprise (16) vaut pour le
  protocole à longueur fixe 33. Non testée sur des longueurs mélangées.
- **Le gain de la profondeur de réflexion** : à l'inférence, 1 pas et 8 pas donnent
  la même exactitude sur les deux tâches. Entraîner à 8 pas apporte +3,1 points sur
  `compose` en moyenne, avec un seed négatif sur trois : non stable, et nul à
  l'inférence. Le module est donc retiré du design sous sa forme boucle.
- **Un raffineur qui ne converge pas** : le nouveau atteint 0,991 et 0,994 de
  cosinus au pas 8, au-dessus de la cible 0,99. Trois fois plus de mouvement
  qu'avant, mais pas encore une boucle ouverte.
- **La reproduction 18,6 → 35,5** : non reproduite ; notre modèle part de 95 %.
- **La vitesse réelle** : les FLOPs sont des formules, pas un profileur. Aucune
  mesure de temps par octet n'a été faite.
- **L'orthogonalisation de représentations apprises** : E2 protège par blocs
  disjoints, ce qui est plus simple et garanti par construction.
- **La mémoire à très long terme** : la boucle Python de DeltaNet limite les tests
  à L = 64.

## Ce que P.U.L.S.E. promet réellement aujourd'hui

Trois essais ont cherché un gain de profondeur : boucle GRU, boucle résiduelle,
et boucle à attention croisée qui relit l'entrée à chaque pas. Aucun ne donne +5
points à l'inférence ; le meilleur est +1,6 point. La promesse « réfléchir plus
longtemps améliore la réponse » est donc **retirée du design**.

| promesse | état | chiffre mesuré |
|---|---|---|
| la génération libre suit l'entraînement | tenue, sur la copie à longueur fixe | free 1,000 / gap 0,000 |
| pas d'oubli catastrophique | tenue | rétention 0,994 à 1,000 contre 0,013 à 0,019 |
| moins de FLOPs par octet | tenue (formule analytique) | ratio 0,517 |
| croissance sans casser l'existant | tenue | écart de logits 0,0 ; puis +2,6 teacher, +16,2 free |
| la synchronisation CTM aide | tenue, faible | +0,011 |
| plus de ticks aide | non tenue | 0,856 à 1 tick comme à 8 |
| la profondeur de réflexion aide | **retirée** | +1,6 point au mieux à l'inférence |
| modèle sous 5 M de paramètres | tenue | 103 372 (106 037 avec la tête de copie) |
| runs sous 10 minutes | tenue | 6 s à 330 s |

Ce que P.U.L.S.E. est aujourd'hui : un petit modèle CPU qui copie, retient, et
réduit ses FLOPs par patchs. Ce qu'il n'est pas : un modèle qui raisonne plus
longtemps quand on lui laisse plus de pas.

## Interface de chat (11 décembre 2026)

Une interface locale (`chat/`) permet de parler aux modèles par deux commandes :
copie libre et chaîne de trois règles. Elle ne simule pas un chatbot : chaque
réponse du modèle est un passage réel dans un des deux points de contrôle. Les
messages d'aide et les erreurs viennent de l'interface et sont étiquetés comme
tels.

Commande : `OMP_NUM_THREADS=1 .venv/bin/python -m chat.brain --out results`
(93,4 s au total, CPU, 1 thread). CSV : `results/chat_eval.csv`.

| modèle | pas | paramètres | mesure | valeur |
|---|---|---|---|---|
| copie | 400 | 106 037 | génération libre, 1 024 symboles tenus à l'écart | 1,000 |
| copie | 400 | 106 037 | 32 textes tirés au hasard, comparaison exacte | 1,000 |
| chaîne de 3 | 600 | 103 372 | 128 chaînes tenues à l'écart | 0,758 |

Latence observée sur la même machine : 69 à 73 ms pour une copie de 16 symboles
(16 passages), 2 à 4 ms pour une chaîne. Limites : 16 lettres au maximum, accents
repliés, chiffres et ponctuation supprimés ; environ une chaîne sur quatre est
fausse, et 19 réponses fausses (sur les 702 entrées) sont données avec p ≥ 0,85.
Sur ces 702
entrées, 49 (7,0 %) sortent de l'alphabet A–Z (23 espaces, 26 symboles 31) ; 41
de ces 49 sont la bonne réponse du banc. L'interface affiche « espace » ou
« symbole 31 » avec un avertissement, pas comme une lettre. Détail et mode
d'emploi : `chat/README.md`.

## Langue — E7 (13 décembre 2026)

E7 entraîne le P.U.L.S.E. assemblé sur un corpus français de domaine public
(Voltaire, Jules Verne) : **1 468 951 caractères**, 256 632 mots, 15 898 phrases,
19 477 mots de vocabulaire, 33 octets. Découpage 90/10 par livre ; dictionnaire
de 43 995 mots inclus. Détail : `docs/LANGUE.md`.

| modèle | paramètres | bpc validation |
|---|---|---|
| uniforme | 0 | 5,044 |
| 3-gramme de caractères | 6 844 contextes | 2,239 |
| GRU | 123 904 | **2,166** |
| P.U.L.S.E. | 125 100 | 2,209 |

P.U.L.S.E. apprend (8,351 → 2,209 bits) et bat l'uniforme et le 3-gramme
(2,209 contre 2,239 sur les 32 mêmes fenêtres ; 2,226 contre 2,305 sur la
validation complète), mais perd 0,043 bit contre le GRU de même taille. Niveau A non atteint au seuil écrit
(validité des mots 0,880 à T = 0,7 ; trigrammes 0,075 < 0,10), B non atteint
(0 / 30 phrases correctes à la main), C non testé faute de corpus d'instructions.

Projection mesurée sur 4 tailles (R² = 0,985, alpha = 0,065) : niveau B
(proxy bpc ≤ 1,5) = 181 413 084 paramètres et 263 814 heures CPU ; niveau C
(proxy bpc ≤ 1,0) = 91 831 661 719 paramètres et 67 599 784 heures CPU, plus des
données d'instruction. Ce sont des extrapolations, pas des plans.

CSV : `results/e7_langue.csv`, `results/e7_echelle.csv`,
`results/e7_projection.csv`. Échantillons : `results/echantillons/`.
`pulse/corpus.py`, `pulse/langue.py`, `experiments/e7_langue.py` et
`tests/test_langue.py` sont les nouveaux fichiers. La suite compte **167 tests
verts** (la section plus haut en comptait 139, au moment de sa rédaction).

## Langue — E8 (13 décembre 2026)

E8 attaque le goulot de E7 : corpus ×10, tokenisation et entraînement plus long.
Le corpus passe à **14 725 694 caractères**, 2 683 049 mots, 145 719 phrases,
57 840 mots de vocabulaire, 33 livres et 29 auteurs du XVIIe au XXe siècle.
Découpage 90/10 par livre ; SHA-256 par fichier ; 0 doublon exact. Détail :
`docs/LANGUE2.md`.

Trois tokenisations à budget égal (125 040 à 125 104 paramètres) :

| modèle | paramètres | bpc 8 segments | bpc complet |
|---|---:|---:|---:|
| uniforme octets | — | — | 5,0444 |
| 3-gramme de caractères | — | — | 2,2876 |
| P.U.L.S.E. octets | 125 040 | 2,2986 ± 0,0284 | 2,2991 |
| P.U.L.S.E. BPE | 125 104 | 2,0133 ± 0,0405 | **2,0122** |
| P.U.L.S.E. mots | 125 096 | 1,6246 ± 0,0242 | 1,6242 |
| GRU mots | 136 432 | — | 1,7704 |

Le bpc en mots est **optimiste** : 11,42 % des caractères de validation sont
derrière un jeton `<unk>`, et les échantillons contiennent beaucoup de `?`. En
comptant `?` comme un mot faux, la validité tombe à 0,782, sous le seuil A. La
meilleure tokenisation **exacte** est le BPE : 2,0122, soit 0,285 bit de mieux
que les octets et 0,275 de mieux que le 3-gramme. Bits par jeton : 2,299
(octets), 7,171 (BPE), 4,138 (mots), 4,509 (GRU).

Ablation sur la même validation : données −0,064 bit (court) et −0,128 (long),
calcul −0,073 (petit corpus) et −0,137 (grand corpus), architecture +0,146
(GRU moins bon). Les trois leviers comptent ; l'architecture est le plus grand.

Niveau A atteint par le BPE (mots réels 0,910, trigrammes 0,348 à T = 0,7) ;
niveau B échoué (1 / 30 phrases correctes). La projection apparente (alpha =
0,0659, R² = 0,9359) donnerait 1,33 M paramètres et 1,88 h CPU pour bpc 1,5,
mais elle repose sur des runs de 3 min non convergés et un bpc biaisé : **aucune
projection crédible**. Le chiffre de E7 (181 M paramètres, 30 ans) n'est ni
confirmé ni infirmé.

CSV : `results/e8_langue.csv`, `results/e8_ablations.csv`,
`results/e8_echelle.csv`, `results/e8_projection.csv`, `results/e8_refs.csv`,
`results/e8_segments.csv`. Échantillons : `results/echantillons2/`. La suite
compte **175 tests verts**.

## Langue — E9 (13 décembre 2026)

E9 adopte le BPE 4 000 et remplace le `<unk>` silencieux par un **repli
caractère explicite** : un mot absent des 55 739 mots vus à l'entraînement est
encodé caractère par caractère. Sur la validation, 2 625 / 268 091 mots
(0,979 %) prennent ce chemin, soit 22 092 caractères (1,50 %). Aucun `<unk>`.
Cela ajoute 15 847 jetons (0,292 contre 0,281 jeton/caractère). Le coût mesuré à
15 minutes est **+0,078 bit** (2,0903 contre 2,0122 pour le BPE pur de E8) ;
après 60 minutes, le repli reste à 2,0407, encore 0,0285 au-dessus du BPE pur de
15 minutes. Le repli est exact, mais il n'est pas gratuit.

Deux graines ont reçu le même plafond de **60 minutes**, en quatre sessions de
15 minutes avec reprise, plus un complément de 7 min pour la graine 1 après son
arrêt anticipé. Graine 0 : **2,0407 bpc**, 112,1 M caractères vus, 31,5 M
jetons, 30 731 pas. Graine 1 : **2,0491 bpc**, 60,6 min, 27 657 216 jetons,
98,5 M caractères. La courbe de la graine 0 passe
de 2,3633 (1 min) à 2,2138 (3 min), 2,1223 (10 min) et 2,0512 (fin) : elle baisse
encore de **0,071 bit** sur les 50 dernières minutes. Le run n'est pas convergé.

Jeu de test tenu à l'écart : 24 phrases de validation, 947 caractères évalués
(1 005 bruts), 148 trigrammes. Graine 0 : bpc **2,1184**, perplexité par caractère **4,342**,
perplexité par jeton **154,18**, trigrammes couverts **90 / 148 = 0,6081**.
Graine 1 : bpc **2,1059**, perplexité par caractère **4,305**, par jeton
**149,67**, mêmes 90 / 148 trigrammes. Le jeu initial contenait deux fragments ; il a été nettoyé après audit puis
réévalué. Le jeu final n'a jamais servi à l'entraînement.

Niveau B : règle écrite avant lecture, 30 échantillons à T = 0,7. La grille
officielle est celle de la graine 0 (meilleur bpc de validation) : **1 / 30**
(seuil 20). Le seul segment correct est « il prit quelque chose ».
Les proxys sont plus flatteurs (mots 0,903 ; trigrammes 0,372 ; phrase 0,533)
que la lecture. Graine 1 : **0 / 30**.

**Aucune projection crédible** : la courbe n'est pas convergée après 60 minutes.
Aucun chiffre de paramètres ou d'heures pour B n'est avancé. Détail :
`docs/LANGUE3.md`, `results/e9_*`, `results/echantillons3/`. La suite compte
**177 tests verts**.
