# P.U.L.S.E. — plan d'expérimentation

But : prouver **une** chose d'abord, **E1** — la génération du modèle suit son entraînement.
Le reste (5 autres modules) est construit autour de cette preuve, chaque module testable seul.

Contraintes dures, valables pour tout le dépôt :

- CPU seulement (`torch` CPU, pas de CUDA), 2 cœurs.
- Moins de 5 M paramètres pour le modèle complet assemblé.
- Chaque run sous 10 minutes ; aucun téléchargement de données.
- Seeds fixes, résultats écrits en CSV dans `results/`.
- Aucun chiffre annoncé sans la commande et sa sortie collée.

## 1. Les 6 modules

| # | Idée | Fichier(s) | API publique | Rôle |
|---|---|---|---|---|
| 1 | Socle causal à temps continu (CTM) | `pulse/ctm.py` | `CTMCore(d_model, n_ticks, window, vocab_size)`, `SynchronizationState`, `NeuronLevelModel` | `S_t = rho*S_{t-1} + (1-rho) z_t z_t^T`, `rho = exp(-softplus(raw))` ; état latent = synchronisation entre paires de neurones ; lecture `S_t z_t / sqrt(d)` |
| 2 | Boucle de raffinement itérative (TRM/HRM) | `pulse/refine.py` | `RefinementLoop(step_fn, n_steps, ...)`, `OneStepGrad` | récurrence profonde sur un petit module ; gradient approché en 1 pas au point fixe (détaché à chaque pas sauf le dernier) ; peu de paramètres |
| 3 | Mémoire associative | `pulse/memory.py` | `DeltaNetMemory(d_model, n_heads)`, `NgramMemory(d_model, sizes=(2,3,5))`, `AssociativeMemory` | attention linéaire à règle delta `S_t = alpha*S_{t-1} + beta*(v_t - S_{t-1}k_t) k_t^T` + pooling causal 1D multi-échelle |
| 4 | Anti-oubli catastrophique | `pulse/ortho.py` | `OrthogonalProjector(d_model, n_subspaces)`, `ReplayBuffer(capacity)`, `ContinualTrainer` | sous-espaces orthogonaux (projection des écritures nouvelles hors des directions acquises) + rejeu ; mesuré sur 6 tâches enchaînées |
| 5 | Tokenisation latente par octets (BLT) | `pulse/bytes.py` | `EntropyPatcher(threshold)`, `ByteEncoder(d_model)` | segments de taille variable selon l'entropie prédictive de l'octet suivant ; moins de FLOPs d'inférence à contenu égal |
| 6 | Auto-amélioration bornée | `pulse/model.py` (`BoundedGrowth`) | `PULSE(d_model, ...)`, `PULSE.grow()`, `PULSE.freeze_baseline()` | ajout d'une branche latérale à porte initialisée à 0 → `f_new = f_old + 0*g` : dégradation nulle par construction ; raffinement borné à `n_steps` |

Assemblage : `pulse/model.py` (`PULSE`) enchaîne octets → mémoire → CTM → raffinement → tête de sortie.
Tâches jouets : `pulse/tasks.py` (seeds fixes, vocabulaire 32 symboles).

## 2. Expériences prévues

| # | Question | Script | Métrique | Cible |
|---|---|---|---|---|
| **E1** | La génération libre suit-elle l'entraînement ? | `experiments/e1_generation.py` | exactitude en génération libre (sans teacher forcing) vs exactitude teacher-forced, tâche `copy` | cible stricte : génération libre ≥ 0,90 et écart ≤ 0,05 ; mesuré à 600 pas : 0,648 et 0,294 (voir §7) |
| **E2** | Oubli catastrophique sur 6 tâches enchaînées | `experiments/e2_continual.py` | exactitude rétrospective moyenne après chaque tâche ; rétention = dernière − première | rétention ≥ 0,90 avec `ortho + replay` ; écart ≥ +0,30 contre la baseline sans protection |
| **E3** | La tokenisation par octets réduit-elle les FLOPs ? | `experiments/e3_flops.py` | FLOPs d'inférence par octet, patchs vs octets | réduction ≥ 20 % à précision de reconstruction égale, coût en O(N log N) (aucun terme O(N²)) |
| **E4** | Auto-amélioration bornée (raffinement) | `experiments/e5_self_improve.py` | exactitude avant/après `grow()` + raffinement, tâche jouet | reproduire la référence 18,6 % → 35,5 % (doc, partie 1, HRM) à ±3 points ; dégradation après `grow()` = 0,0 (écart max des logits < 1e-6) |
| **E5** | Ablation : synchronisation CTM et profondeur de raffinement | `experiments/e3_flops.py --ablate` | exactitude vs `n_ticks` (1, 2, 4, 8), avec et sans état de synchronisation | `n_ticks=8` > `n_ticks=1` d'au moins +0,05 ; la variante sans synchronisation est ≤ à la variante avec |

Les 5 expériences écrivent un CSV (`results/eN_*.csv`) avec les colonnes `seed, config, metric, value`.
`experiments/run_all.py` les enchaîne et produit `results/summary.csv`.

## 3. Cibles chiffrées tirées du document de conception

- Auto-amélioration / raffinement : **18,6 % → 35,5 %** (partie 1, HRM). Cible E4.
- Complexité : **0 attention quadratique**, tout en `O(N)` ou `O(N log N)` (partie 2, objectif 4).
- Mémoire : **`O(1)`** en profondeur grâce au point fixe (partie 2, objectif 4).
- Croissance topologique : **dégradation nulle** — `f_new = f_old + 0 * g_new` (partie 2, objectif 3).
- Vocabulaire octets : **256** entrées, n-grams **2, 3, 5**, FNO `modes=16`, Cheby-KAN `degree=4`, DeltaNet `n_heads=4`.
- Budget projet (hors doc) : **< 5 M paramètres**, **< 10 min/run**, **CPU**.

## 4. Découpage en tâches (campagne `.orch`)

| id | titre | fichiers | critère |
|---|---|---|---|
| T1-01 | Générateur de tâches jouets déterministe | `pulse/tasks.py`, `tests/test_tasks.py` | même seed → mêmes tenseurs ; 3 tâches ; tests verts |
| T1-02 | Socle CTM à synchronisation temporelle | `pulse/ctm.py`, `tests/test_ctm.py` | `S` symétrique, trace `d`, pas d'explosion, gradient partout, < 10 k paramètres |
| T1-03 | Boucle de raffinement HRM/TRM 1 pas | `pulse/refine.py`, `tests/test_refine.py` | profondeur effective ≥ 8 avec ≤ 2 blocs ; gradient 1 pas ; tests verts |
| T1-04 | Mémoire DeltaNet + n-gram | `pulse/memory.py`, `tests/test_memory.py` | règle delta vérifiée à la main ; mémoire `O(1)` en longueur |
| T1-05 | Sous-espaces orthogonaux + rejeu | `pulse/ortho.py`, `tests/test_ortho.py` | recouvrement entre sous-espaces < 0,1 ; rejeu borné |
| T1-06 | Tokenisation latente par octets | `pulse/bytes.py`, `tests/test_bytes.py` | 256 octets, patchs causaux, `len(patchs) ≤ len(octets)` |
| T1-07 | Assemblage + croissance bornée | `pulse/model.py`, `tests/test_model.py` | < 5 M paramètres ; `grow()` change les logits de < 1e-6 |
| T1-08 | Expérience E1 | `experiments/e1_generation.py`, `tests/test_e1_generation.py` | CSV `results/e1_*.csv` ; génération libre ≥ 0,90 ; écart ≤ 0,05 |
| T1-09 | Expériences E2 et E4 | `experiments/e2_continual.py`, `experiments/e5_self_improve.py`, `tests/test_e2_e4.py` | CSV ; 6 tâches ; rétention ≥ 0,90 ; 18,6 → 35,5 ±3 |
| T1-10 | Expériences E3, E5, harnais | `experiments/e3_flops.py`, `experiments/run_all.py`, `tests/test_e3_flops.py`, `docs/RESULTS.md` | CSV ; FLOPs −20 % ; `run_all.py` < 10 min |

## 5. Ordre de vérification

1. `python -m pytest tests/ -q` — tout vert, aucun test ignoré.
2. `python -m pulse.tasks --out data` — les CSV de données sont régénérés à l'identique.
3. `python experiments/e1_generation.py --seed 0` — E1 écrit son CSV et affiche ses chiffres.
4. `python experiments/run_all.py` — `results/summary.csv` complet.

## 6. Risques connus

- Le copie de séquence exige un mélange d'information entre positions ; `CTMCore` seul ne mélange pas (il est causal par position). L'assemblage `PULSE` doit donc passer par `pulse/memory.py` (état récurrent) avant le CTM.
- Sur 2 cœurs CPU, « 18,6 % → 35,5 % » est une cible de reproduction approximative : tolérance ±3 points, seeds fixes, run court.
- Les FLOPs sont **comptés analytiquement** (formules), pas mesurés par profileur : c'est reproductible mais ce n'est pas une mesure matérielle.

## 7. État mesuré de E1 (11 décembre 2026)

Commande : `.venv/bin/python experiments/e1_generation.py --seeds 0 --steps 600` (74 s, CPU).
Un lot neuf à chaque pas, évaluation sur 4 lots tenus à l'écart.

| pas | teacher_acc | free_acc | gap | loss |
|---|---|---|---|---|
| 0 (non entraîné) | 0,031 | 0,030 | 0,001 | 3,631 |
| 100 | 0,432 | 0,153 | 0,278 | 2,266 |
| 200 | 0,893 | 0,577 | 0,315 | 0,429 |
| 300 | 0,925 | 0,668 | 0,257 | 0,261 |
| 400 | 0,940 | 0,705 | 0,235 | 0,204 |
| 500 | 0,947 | 0,711 | 0,236 | 0,169 |
| 600 | 0,942 | 0,648 | 0,294 | 0,158 |

Verdicts imprimés par le script : **STRICT : FAIL** (free 0,648 < 0,90, gap 0,294 > 0,05),
**TREND : PASS** (free +0,618, teacher +0,911 par rapport au modèle non entraîné).

Un run plus long, conservé à part dans `results/e1_generation_1800.csv` (236 s), donne
teacher 0,975 / free 0,833 / gap 0,142 : l'écart se réduit avec l'entraînement mais lentement.
La cause est l'accumulation d'erreurs en génération libre, pas un défaut du protocole : sur les
mêmes séquences, le teacher forcing atteint 0,94. **E1 est une preuve de tendance, pas encore
une preuve stricte.** Une tentative avec un alphabet de 8 symboles
(`results/e1_generation_sym8.csv`) échoue aussi : free 0,722, gap 0,190.
Dernière tentative (3000 pas, bruit sur les tokens dès le pas 1000, seeds 0 et 1,
`results/e1_generation_strict_s0.csv` et `_s1.csv`) : free 0,668 et 0,598. Le bruit
dégrade au lieu d'aider. Le détail est dans `docs/RESULTS.md`.

**Mise à jour (tête de copie positionnelle).** `experiments/e1_generation.py --seeds 0
--steps 1800 --copy-head 1 --copy-aux 0.5` (`results/e1_generation_induction3.csv`, 308 s)
donne **free 1,000 / gap 0,000 dès le pas 300** : la cible stricte passe. La tête apprend une
distance de copie (16) et coûte 2 665 paramètres. La correspondance de contenu, elle, ne peut
pas marcher : 99,7 % des invites contiennent un doublon. Limite : toutes les séquences du
protocole ont la même longueur, la distance est une constante apprise.

**Profondeur (E6 / E6b, 3 seeds).** `compose` (chaîne visible) : profondeur 1 = 0,771,
profondeur 8 = 0,802, deltas +4,7 / −0,8 / +5,5 points. `compose_seq` (chaîne appliquée pas à
pas, valeur intermédiaire jamais réinjectée) : 0,676 contre 0,684 (deltas +0,8 / +0,6 / +1,2).
À l'inférence, 1 et 8 pas donnent la même exactitude sur les deux tâches. Le BPTT complet
fait pire que le gradient à un pas (0,625 contre 0,805). `results/e6_depth.csv`.

**Raffineur remplacé** (`ResidualRefiner` : état auxiliaire persistant, résidu normalisé,
biais d'indice par pas). Cosinus au pas 8 : 0,991 (`compose`) et 0,994 (`compose_seq`),
contre 0,9997 avant ; changement relatif 0,14 contre 0,041. La cible 0,99 n'est pas atteinte.

**Décision (définitive, après E6c) :** le module 2 est retiré du design et le modèle livré
utilise un seul pas (`n_steps=1`), parce qu'un raffineur qui relit l'entrée à chaque pas
n'apporte que +1,6 point d'exactitude à l'inférence entre 1 et 8 pas (0,673 → 0,689 sur
`compose_seq`, 3 seeds), sous la barre des +5 points. Les paramètres ne changent pas
(103 372), le coût par position baisse de `n_steps` à 1. `results/summary_gru.csv` garde l'ancienne synthèse, `results/summary.csv` la
nouvelle (25 métriques, 0 échec).

Deux protocoles ont été écartés parce qu'ils mentaient sur la généralisation :
8 lots fixes (train 0,995 / tenu à l'écart 0,074) et un modèle sans données neuves.
