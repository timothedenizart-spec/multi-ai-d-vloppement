# Rapport assemblage-v4 — suite chronométrée de v3 (≈25 min de calcul)

**Verdict : PARTIEL.** Les deux priorités sont mesurées et l'arbitrage est rendu, mais le spécialiste
ne convertit toujours pas les 25 % de sélection en bpc : sa sortie apprise est quasi nulle et le
forçage dégrade le bpc. En ordre B, 3 graines : **(b) sans spécialiste gagne** devant (c) MLP +
spécialiste dense, devant (a) B_frozen v3. La priorité 1 est **réussie** (cause mesurée, chiffre
donné), la priorité 2 est **réussie** (3 bras, 3 graines, cible d'irrigation < 4 200× atteinte par c),
mais l'objectif de gain bpc par le spécialiste **échoue** pour l'instant.

Tous les chiffres viennent des commandes exécutées dans `agents/assemblage-v4/` (JSON dans `mesures/`).

## Priorité 1 — pourquoi 25 % de sélection ne bougent pas le bpc

### Méthode (aucune hypothèse : mesures sur les checkpoints v3 B_frozen, graines 0–2)

`src/probe_spec.py` et `src/probe_linear.py` sur `work/full/v3_B_frozen_s{0,1,2}.pt` :

- balayage de `gate_scale` du spécialiste à l'inférence : 0 (éteint), valeur apprise par graine,
  ×4, ×16, ×64, puis ±0,5, ±1,0 (échelles absolues) ; bpc mesuré sur test40, test élargi (24 827 tokens)
  et val_sub256 ;
- taille du résidu spécialiste `delta` vs l'état caché du socle (RMS), porte effective, `out_mix`,
  différentiel de logits avec/sans spécialiste ;
- gradient de la **perte LM seule** vers la tête spécialiste (`q`, `out_mix`, `gate_mlp`, `gate_scale`,
  `gain_table`, échelles) : éléments non nuls, normes vs socle ;
- contribution linéarisée au premier ordre `<grad_delta, delta>` (corrigée avec `delta.retain_grad()`
  dans `probe_linear.py` ; la première passe de `probe_spec.py` affichait 0 par erreur de tenseur non
  feuille, les champs ont été écrasés par `probe_linear.json` et le code source est corrigé).
  Le gradient de sonde est une somme sur 2 × 1 024 tokens : seuls les **ratios** sont comparés.

### Ce que montrent les mesures (moyenne 3 graines)

| Mesure | Valeur |
|---|---:|
| Sélection apprise | **25,05 %** (24,73 / 25,34 / 25,07 %) |
| `gate_scale` appris par graine | +0,0312 / −0,0027 / −0,0231 (moyenne +0,0018) |
| Porte effective moyenne | 0,0045 (0,0080 / 0,0005 / 0,0051) |
| RMS résidu spécialiste | 0,0012 (0,0022 / 0,00017 / 0,00125) |
| RMS état caché socle | 2,368 |
| **Résidu / état caché** | **0,00051** (0,093 % / 0,007 % / 0,053 %) — soit ~0,05 % |
| `out_mix` diagonale moyenne | 0,928 (la lecture du socle n'écrase pas la sortie) |
| `abs(delta logits)` moyen avec vs sans | 0,00051 (RMS 0,00117) |
| Éléments de tête recevant un gradient LM non nul | `q` 768/768 ; `out_mix` 2304/2304 ; `gate_mlp` 2401/2401 ; `gain_table` 2838/3500 (81 %) ; `gate_scale` 1/1 |
| Norme gradient `gain_table` / socle | 0,0184 / 476,1 = **3,9e-5** (socle ≈ **25 900×** plus fort) |
| Norme gradient `q`, `out_mix`, `gate_scale` / socle | 1,6e-4 ; 4,2e-4 ; 3,5e-3 |
| `<grad_delta, delta>` linéarisé | **−1,09e-5 ± 0,99e-5 bpc** (≈ −0,001 pt) |

### Effet réel du spécialiste sur le bpc (ON vs OFF, 3 graines, ordre B)

Moyenne des 3 graines, `gate` apprise ON − OFF :

| Métrique | OFF (`gate_scale=0`) | Apprise ON | ON − OFF |
|---|---:|---:|---:|
| test40 | 2,154138 | 2,154139 | **+0,0000012 bpc** (en ajoute 0,000001) |
| test élargi | 1,938573 | 1,938570 | **−0,0000033 bpc** (en retire 0,000003) |
| val_sub256 | 1,891154 | 1,891154 | **+0,0000006 bpc** |

Détail par graine (ON − OFF, test40 / test élargi / val_sub) :
graine 0 `+0,0000193 / +0,0000008 / +0,0000027` ; graine 1 `−0,0000078 / −0,0000003 / −0,0000005` ;
graine 2 `−0,0000078 / −0,0000106 / −0,0000003`. **Le spécialiste ajoute ou retire ≈ 0,000003 bpc
au mieux, ~0 en moyenne.**

Quand on l'active **vraiment** (porte forcée, échelle absolue, moyenne 3 graines, écart vs OFF) :

| `gate_scale` | test40 | test élargi | val_sub256 |
|---|---:|---:|---:|
| +0,5 | +0,000899 | +0,000232 | +0,000178 |
| −0,5 | −0,000368 | +0,000035 | +0,000079 |
| +1,0 | +0,002240 | +0,000725 | +0,000621 |
| −1,0 | −0,000364 | +0,000341 | +0,000413 |
| +2,0 | +0,002962 | +0,001129 | +0,001373 |

**Conclusion priorité 1.** La sortie du spécialiste **n'est ni détachée ni écrasée par la lecture du
socle** : elle reçoit un gradient LM non nul sur toute la tête et `out_mix` garde une diagonale de
0,928. Elle est **écrasée par sa propre porte scalaire apprise** (porte effective 0,0045 ; résidu
0,05 % de l'état caché ; sur 2 graines sur 3 `gate_scale` est même négatif et quasi nul). Le routage
supervisé apprend bien la tâche (25 %), mais le gradient LM vers `gain_table` est ~26 000× plus faible
que celui du socle, et forcer la porte à 0,5–2 dégrade presque tous les bpc. Le spécialiste est un
**cul-de-sac appris** : il sélectionne le bon neurone mais sa contribution est gated à zéro.

## Priorité 2 — pont MLP seul contre MLP + spécialiste (ordre B, 3 graines, socle identique)

Ordre B : conjoint 600 pas (batches 3601–4200, lr socle 1,5e-3, ponts 3e-3) puis ponts seuls 800 pas
(batches 2801–3600, socle figé). Bras (a) = checkpoint v3 `B_frozen` existant (graines 0–2) ;
(b) = `src/train_arms.py --arms b` sans spécialiste (0 paramètre spécialiste, pas de banque, pas de
routeur, perte `CE_LM + 1,0 × CE_key`, 635 255 paramètres) ; (c) = MLP dense 48→192→48 à porte
vectorielle 48 (18 816 paramètres) + spécialiste à porte vectorielle 48, `out_gain` dense 48,
`gain_table` 350×10, porte init 0,8 (11 329 paramètres de spécialiste ; 655 943 paramètres au total).

| Bras | val_full | test40 | test élargi | val_sub256 | sélection | paramètres | pic RSS (Gio) |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) B_frozen v3 | 1,919168 ± 0,003400 | 2,154139 ± 0,008089 | 1,938570 ± 0,005653 | 1,891154 ± 0,003499 | 25,05 % ± 0,25 | 644 233 | 1,095 ± 0,011 |
| **(b) sans spécialiste** | **1,915441 ± 0,003480** | **2,151412 ± 0,007618** | **1,934442 ± 0,005737** | **1,887498 ± 0,002929** | n/a | **635 255** | **1,016 ± 0,022** |
| (c) MLP dense + spé. dense | 1,917329 ± 0,003276 | 2,152743 ± 0,008000 | 1,936743 ± 0,005657 | 1,889109 ± 0,003362 | **25,75 % ± 0,12** | 655 943 | 1,074 ± 0,027 |

Écarts appariés (moyenne ± σ sur 3 graines ; bpc plus bas = mieux ; 0,0019 bpc = 0,19 pt) :

| Comparaison | val_full | test40 | test élargi | val_sub256 | sélection |
|---|---:|---:|---:|---:|---:|
| (b) − (a) | **−0,0037 ± 0,0001** | **−0,0027 ± 0,0007** | **−0,0041 ± 0,0001** | −0,0037 ± 0,0006 | n/a |
| (c) − (b) | **+0,0019 ± 0,0002** | +0,0013 ± 0,0039 | **+0,0023 ± 0,0004** | +0,0016 ± 0,0005 | n/a |
| (c) − (a) | −0,0018 ± 0,0002 | −0,0014 ± 0,0035 | −0,0018 ± 0,0003 | −0,0020 ± 0,0002 | +0,70 ± 0,37 pt |

Détail par graine (val_full / test40 / test élargi) :
- (a) : s0 1,918310 / 2,160915 / 1,936530 ; s1 1,923693 / 2,158733 / 1,946284 ; s2 1,915499 / 2,142769 / 1,932896.
- (b) : s0 1,914526 / 2,158388 / 1,932435 ; s1 1,920086 / 2,155033 / 1,942254 ; s2 1,911711 / 2,140814 / 1,928636.
- (c) : s0 1,916323 / 2,154968 / 1,934266 ; s1 1,921748 / 2,161236 / 1,944570 ; s2 1,913916 / 2,142023 / 1,931393.

**Arbitrage : (b) pont MLP seul gagne.** Il est meilleur que (a) sur les 3 graines pour les 3 métriques
(−0,27 à −0,41 pt) et meilleur que (c) en moyenne sur les 3 métriques (−0,13 à −0,23 pt ; val_full et
test élargi 3/3 graines). (c) récupère 0,14–0,18 pt face à (a) mais reste derrière (b) malgré
20 688 paramètres en plus. La sélection monte à 25,75 % en (c) contre 25,05 % en (a), sans gain bpc.

### Irrigation du gradient en (c) : objectif < 4 200× atteint

Ratio norme de gradient `socle / gain` (et `socle / (gain + porte)`) au pas 600 conjoint, graines 0–2 :

| Bras | graine | `socle / gain` | `socle / (gain + porte)` | gain non nul |
|---|---:|---:|---:|---:|
| (c) | 0 | 2 226,8× | 394,7× | 2 686 / 3 548 |
| (c) | 1 | 2 699,2× | 408,1× | 2 834 / 3 548 |
| (c) | 2 | 1 821,2× | 338,7× | 2 786 / 3 548 |
| **(c) moyenne** | | **2 249×** | **380×** | 81,0 % |
| v3 réf. (a), pas 600 | 0 / 1 / 2 | 7 784,5× / 49 378,1× / 9 946,0× | — | ~77–80 % |
| **v3 réf. moyenne (mêmes graines/pas)** | | **22 369,5×** | — | |

`spec_gain` de (c) = `gain_table` (3 500) + `out_gain` dense (48). Même en ne comptant que le gain
seul, **2 249× < 4 200×** ; avec la porte dense, 380×. Les 3 graines sont sous 4 200× dès le pas 10
(346–370× gain seul, 100–104× avec porte) ; au pas 300 : 1 642–1 897× gain seul. L'objectif
« norme totale sous 4 200× le socle » est donc **atteint en (c)**, alors qu'il ne l'était pas en v3
(référence recalculée ici sur les mêmes 3 graines/pas : 22 369× ; le rapport v3 citait ~1,7e4× avec
un autre périmètre). Mais cette meilleure irrigation ne se traduit pas en bpc : (b) sans aucun
spécialiste reste devant.

Portes finales (c) : `gate_scale` 0,066 / 0,169 / 0,339 ; porte effective moyenne 0,027 / 0,069 / 0,141 ;
`out_gain` 0,869 / 0,877 / 0,916 ; `mlp_gate_abs_mean` 0,170 / 0,185 / 0,192. Le spécialiste dense
reste plus actif que le spécialiste v3 (0,0045) mais son ajout coûte du bpc.

## Coût, temps, garde mémoire, limites

- **Temps** : calcul lancé à 23:29:04 UTC, terminé à 23:40:39 UTC (≈ 11 min 35 s mural, 6 enfants
  b/c + sonde en parallèle sur 4 cœurs), très en dessous des ≈ 25 min disponibles.
  Durées par graine : (b) 593–599 s, (c) 658–664 s ; sonde priorité 1 : 97–122 s par graine.
- **Mémoire** : garde 5,80 Gio par processus jamais atteinte ; pic RSS par bras : (a) 1,095 Gio,
  (b) 1,016 Gio, (c) 1,074 Gio ; sonde 1,070 Gio ; max processus 1,117 Gio ; mémoire système
  observée ≤ 4,84 Gio utilisés (OOM noyau 6,04 Gio). 6 enfants + sonde simultanés.
- **Paramètres** : (b) 635 255 = base 605 538 + clé 17 186 + mémoire 3 074 + MLP 9 457, **0 spécialiste** ;
  (c) 655 943 = + MLP dense 18 816 + spécialiste dense 11 329 ; (a) 644 233.
- **Limites** : 3 graines (0–2) au lieu de 5 ; pas de contrôle socle seul en v4 ; `val_full` évalué
  une seule fois en fin de bras (pas de courbe tous les 100 pas, contrainte de temps) ; (b) n'a pas
  de routeur donc pas de CE de routage (seulement CE clé poids 1,0) ; (c) change à la fois le MLP
  (192, porte 48) et le spécialiste (porte/gaine denses), donc l'effet propre du MLP dense seul n'est
  pas isolé ; la sonde de gradient utilise une perte LM en somme sur 2 × 1 024 tokens (les normes
  absolues ne sont pas comparables aux événements d'entraînement, seuls les ratios le sont) ;
  `probe_spec.json` garde un champ `grad_socle.nonzero = 0` non mesuré lors de la première passe
  (le code est corrigé dans `src/probe_spec.py`, les ratios et compteurs spécialistes sont valides) ;
  référence v3 recalculée sur 3 graines/pas 600 (22 369×) différente du ~1,7e4× du rapport v3.

## Ce qui reste à faire demain

1. **Retirer le spécialiste** de la version de travail : (b) gagne en bpc, en paramètres et en RSS ;
   tester d'abord **(b) + MLP dense seul** (sans spécialiste, 0 banque) pour savoir si le MLP dense
   apporte quelque chose, puis 5 graines et contrôle socle seul.
2. **Remettre `val_full` tous les 100 pas** et le test élargi en critère principal ; refaire 5 graines.
3. Si le spécialiste est conservé : porte non saturante ou forcée non nulle, gradient plus fort
   (lr dédié / échelle de sortie), sortie réellement utilisée dans les logits ; mesurer le coût bpc
   avec/sans à chaque étape — pour l'instant il coûte ~0,13–0,23 pt face à (b).
4. Cible de tâche : déciles de fréquence (pas de label externe) ; tester une cible apprise ou
   supervisée par le MLP seul.
5. Plus de graines (10) et un test indépendant plus grand que 24 827 tokens.

## Fichiers

- `src/probe_spec.py`, `src/probe_linear.py` : priorité 1 → `mesures/probe_spec.json`, `mesures/probe_linear.json`.
- `src/v4_model.py`, `src/train_arms.py`, `src/train_arms_routes.py` : bras b/c → `mesures/arm_{b,c}_s{0,1,2}.json`.
- `src/aggregate_v4.py` : tableaux et deltas → `mesures/resume_v4.json`.
- `src/v3_model.py`, `src/common.py`, `src/swarm_v2.py`, `vendor/` : socle et modèles repris de v3.
- `assets/` : uniquement les labels de tâche (`task_labels_v3.json`) et le vocabulaire BPE ;
  les CSV de phrases de test (`e10_test_phrases.csv`, `test_large_v3.csv`) ne sont pas recommités
  (corpus brut) et se reprennent depuis la branche v3 (voir `README.md`) ; aucun poids, aucun
  `__pycache__` commité (`work/` ignoré).
- `launch.sh`, `README.md` : reproduction (`bash launch.sh`).
