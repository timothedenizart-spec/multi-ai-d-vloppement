# Rapport assemblage-v7 — d_mlp384 sur 10 graines, factoriel clé × CE_key, gel prolongé à 4 000, largeur 512

Branche `freebuff/assemblage-v7`, suite de `assemblage-v6` (`6259629`).
Tous les chiffres viennent des JSON commités dans `mesures/` et de `mesures/resume_v7.json`,
produits par `src/orchestrator.py` (`bases,task1,task2,task4,ext`, 4 processus, 41 jobs finis,
0 échec) et `src/aggregate_v7.py` exécutés sur cette machine.

## Avertissement sur le banc de test

Les chiffres de test élargi et de test40 sont mesurés sur le **banc actuel (v3)** : test élargi
275 phrases / 24 827 jetons. Ce banc a une **fuite connue de 0,56 % des jetons** (12 lignes sur
275 recoupent `train.txt`, 27 recoupent `val_sub256`). Les chiffres sont publiés tels quels sur ce
banc, comme demandé, et **doivent être relus comme tels** : la référence propre viendra après
avec le banc construit par la vérification v2. Le test externe v6 (462 phrases / 40 620 jetons,
sha256 `1ee1481996335e327ba8a84088218603fc75c02f763a1427f05c20d96c6fe4c8`) ne recoupe ni
`train.txt`, ni test élargi, ni `val_sub256`, ni e10, mais reste inclus dans `val_full` (val.txt
entier), ce qui est signalé. Les comparaisons v6 utilisées en contexte portent sur le même banc
v3. `val_full` (val.txt entier) n'est jamais vu à l'entraînement.

## Verdict

1. **d_mlp384 (pont MLP dense 384, sans clé ni mémoire) bat le contrôle socle seul — réussi.**
   10 graines 0–9, contrôle équitable (même budget de 600 pas du socle, mêmes graines, mêmes
   lots 3601..4200, même lr 1,5e-3 ; le contrôle s'arrête à 600 pas, le bras ajoute 800 pas
   gelés à ponts seuls). Sur le test élargi : `d_mlp384 − ctrl = −0,010799 bpc`, SE 0,000388,
   **10/10**, t = −27,81, p = 4,9e-10. Test externe : −0,010544 (SE 0,000410 ; 10/10 ;
   p = 9,7e-10). `val_full` : −0,011318 (SE 0,000255 ; 10/10 ; p = 7,4e-12). Test40 :
   −0,010516 (SE 0,001952 ; 9/10 ; p = 0,00044). Le gain net (~0,011 bpc) est très supérieur
   aux écarts internes v6 (~0,002 bpc). Repro : `ctrl s0` v7 = 1,919512 / 1,935791 / 1,904363
   (val_full / élargi / externe) contre 1,919561 / 1,935892 / 1,9044 en v6 (même socle, même
   protocole).
2. **Séparation module clé / perte CE_key — réussi (factoriel 2×2, 3 graines 0–2).**
   Le **module clé seul** est neutre : `k_noce − d_mlp384 = +0,000049` sur test élargi
   (SE 0,000166 ; 1/3 ; t = 0,29 ; p = 0,797) ; externe +0,000113 (1/3 ; p = 0,624) ;
   val_full +0,000108 (1/3 ; p = 0,274). La **perte CE_key** est le coût : sans module clé
   (simple tête linéaire 48→10), `ce_nokey − d_mlp384 = +0,003641` (SE 0,000290 ; 0/3 ;
   t = 12,57 ; p = 0,0063) ; avec module clé, `k_ce − k_noce = +0,002224` (SE 0,000237 ;
   0/3 ; t = 9,38 ; p = 0,0112). Ajouter le module clé **sous CE_key** récupère une partie du
   coût : `k_ce − ce_nokey = −0,001368` (3/3 ; p = 0,083), val_full −0,000862 (3/3 ;
   p = 0,046). Interaction (k_ce − k_noce) − (ce_nokey − d_mlp384) = −0,001417 (3/3 ;
   p = 0,108). **Conclusion : c'est la perte auxiliaire CE_key qui pénalise (~0,0022–0,0036
   bpc), pas le module clé lui-même ; le module clé n'améliore rien sans CE_key.** n = 3 :
   p descriptives, cohérence sur test élargi, externe et val_full.
3. **Prolongation des pas gelés à 3 200 et 4 000 — réussi, le gain continue mais ralentit.**
   `d_mlp384` (3 graines 0–2), socle figé, ponts seuls, batchs frais 8001..11200. `val_full`
   moyen : 800 → 1,910766 ; 2000 → 1,905141 ; 3200 → 1,903092 ; 4000 → 1,901738.
   Écart vs 800 : −0,005624 à 2000, −0,007673 à 3200, −0,009028 à 4000. Évaluations complètes :
   à 3 200 pas, test élargi 1,921312 ± 0,005960 (vs ctrl −0,019376, 3/3, p = 0,0022 ; vs 800
   −0,008585, 3/3, p = 0,0033), externe 1,890427 ± 0,003642 (vs 800 −0,008007, 3/3,
   p = 0,0039) ; à 4 000 pas, test élargi 1,920297 ± 0,005921 (vs ctrl −0,020392, 3/3,
   p = 0,0022 ; vs 800 −0,009600, 3/3, p = 0,0017), externe 1,889332 ± 0,003695 (vs 800
   −0,009102, 3/3, p = 0,0039), test40 2,135287 ± 0,010740. Entre 3 200 et 4 000 : test élargi
   −0,001016 (3/3 ; p = 0,016), externe −0,001095 (3/3 ; p = 0,0035), val_full −0,001354
   (3/3 ; p = 0,032), test40 −0,000066 (2/3 ; p = 0,572, bruité). La pente par 400 pas passe
   de −0,002158 (800→1200) à −0,000837 (3600→4000) : rendements décroissants nets, **pas de
   plateau à 4 000**.
4. **Largeur 512 du pont — partiel.** `d_mlp512` (48→512→48, 49 856 p de pont) vs `d_mlp384`
   sur 3 graines : test élargi −0,000463 (SE 0,000299 ; 2/3 ; t = −1,55 ; p = 0,261, non
   significatif sur le critère principal) ; externe −0,000408 (SE 0,000100 ; 3/3 ; p = 0,055) ;
   val_full −0,000413 (SE 0,000079 ; 3/3 ; p = 0,034) ; test40 −0,000902 (2/3 ; p = 0,621).
   Signal faible et cohérent sur val_full/externe, pas établi sur le test élargi. Contre ctrl :
   −0,011255 élargi (3/3 ; p = 0,0099), −0,010624 externe (3/3 ; p = 0,0035), −0,011421 val_full
   (3/3 ; p = 0,0020).

**Retenu** : `d_mlp384` sans clé ni mémoire comme meilleur bras simple (642 978 p) ; la perte
CE_key est écartée ; la prolongation gelée jusqu'à 4 000 est conservée comme réglage gagnant si
le budget de calcul le permet.
**Écarté** : module clé + CE_key (`k_ce`), CE_key sans module clé (`ce_nokey`), module clé seul
(`k_noce`, neutre) ; largeur 512 non retenue comme nouveau meilleur bras (gain marginal non
significatif sur le critère principal), `d_mlp384` reste la référence.

## Protocole

- **Socles** : `base_s0..9.pt`, 2800 pas, `src/base_train.py` (identique v5/v6), graines 0–9.
- **Ordre B** : conjoint 600 pas (batchs 3601..4200, lr socle 1,5e-3, ponts 3e-3, AdamW wd 0,01,
  clip 1,0) puis ponts seuls 800 pas (batchs 2801..3600, socle figé, lr ponts 3e-3).
- **Contrôle `ctrl`** : socle seul, 600 pas (batchs 3601..4200, lr 1,5e-3, CE_LM), aucun pont.
  Même budget de pas du socle que le volet conjoint de chaque bras, mêmes graines, mêmes lots,
  même lr.
- **Bras** (tous sans pont mémoire, neutre en v6) :
  - `d_mlp384` : `DenseBridgeMLP 48→384→48`, porte vectorielle 48, 37 440 p de pont,
    642 978 p totales, perte CE_LM.
  - `d_mlp512` : `DenseBridgeMLP 48→512→48`, 49 856 p de pont, 655 394 p totales, CE_LM.
  - `k_ce` : MLP 384 + `KeyBridge` (17 186 p) + CE_key poids 1, 660 164 p.
  - `k_noce` : MLP 384 + `KeyBridge`, sans CE_key (poids 0), 660 164 p.
  - `ce_nokey` : MLP 384 + tête linéaire 48→10 (490 p) pour CE_key, sans module clé, 643 468 p.
  - Le 4e coin du factoriel (ni clé ni perte) est `d_mlp384`.
- **Tâches** : T1 = `ctrl` et `d_mlp384` sur 10 graines ; T2 = 4 coins du factoriel sur graines
  0–2 (références `ctrl` et `d_mlp384` prises dans T1) ; T3 = `d_mlp384` graines 0–2 prolongé
  +3 200 pas gelés (batchs 8001..11200), `val_full` aux pas gelés 1000, 1200, 1600, 2000, 2400,
  2800, 3200, 3600, 4000, évaluations complètes aux pas 3200 et 4000 ; T4 = `d_mlp512` graines
  0–2.
- **Critère de sélection** : test élargi v3 (275 phrases, 24 827 jetons ; banc actuel avec la
  fuite connue signalée ci-dessus). Métriques secondaires : test externe v6, `val_full`,
  `val_sub256`, test40.
- **Stats** : delta = X − Y apparié par graine ; SE = écart-type apparié (ddof=1) / √n ;
  t = moyenne / SE ; p bilatéral Student df = n − 1 ; graines gagnantes = delta < 0.
- **Garde mémoire** 5,80 Gio par processus (`MemoryGuard`) : aucun déclenchement. Pic RSS
  maximal observé **1,200 GiB** (`d_mlp384 s1`), moyenne 1,096 GiB pour `d_mlp384` (T1),
  1,059 GiB pour `ctrl` ; 0,936 GiB en moyenne pour la prolongation (max 0,984 GiB).
- **Temps** (par run complet, évaluations finales incluses, machine partagée avec d'autres
  processus ; les temps varient avec la charge) : `ctrl` 538,3 s en moyenne (480–686 s),
  `d_mlp384` 824,1 s (711–1 021 s), `k_ce` 708,9 s, `k_noce` 811,2 s, `ce_nokey` 800,7 s,
  `d_mlp512` 797,7 s ; prolongation 3 200 pas : 1 994,2 s en moyenne (1 974–2 008 s).

## Tâche 1 — d_mlp384 vs contrôle, 10 graines

Moyennes ± écart-type (10 graines, bpc, plus bas = mieux) :

| bras | params | val_full | test40 | test élargi | test externe |
|---|---|---|---|---|---|
| ctrl | 605 538 | 1,922874 ± 0,005177 | 2,149904 ± 0,020706 | 1,941561 ± 0,005749 | 1,908888 ± 0,005860 |
| d_mlp384 | 642 978 | 1,911556 ± 0,004874 | 2,139388 ± 0,018188 | 1,930762 ± 0,005325 | 1,898344 ± 0,005079 |

Écarts appariés `d_mlp384 − ctrl` :

| métrique | moyenne | SE | graines gagnantes | t | p |
|---|---|---|---|---|---|
| test élargi (critère) | −0,010799 | 0,000388 | 10/10 | −27,81 | 4,9e-10 |
| test externe | −0,010544 | 0,000410 | 10/10 | −25,75 | 9,7e-10 |
| val_full | −0,011318 | 0,000255 | 10/10 | −44,42 | 7,4e-12 |
| val_sub256 | −0,011212 | 0,000373 | 10/10 | −30,02 | 2,5e-10 |
| test40 | −0,010516 | 0,001952 | 9/10 | −5,39 | 0,00044 |

Écart par graine (test élargi) : 0 : −0,008880 · 1 : −0,013409 · 2 : −0,010087 ·
3 : −0,010764 · 4 : −0,011634 · 5 : −0,010607 · 6 : −0,009596 · 7 : −0,011389 ·
8 : −0,010675 · 9 : −0,010944. Toutes les graines sont négatives sur les 5 métriques sauf
test40 graine 4 (seule exception, +0,0016 environ) ; sur test élargi, externe et val_full,
10/10.

## Tâche 2 — Factoriel module clé × perte CE_key (3 graines 0–2)

Moyennes ± écart-type (3 graines) :

| bras | clé | CE_key | params | val_full | test40 | test élargi | test externe |
|---|---|---|---|---|---|---|---|
| ctrl | — | — | 605 538 | 1,921774 ± 0,004267 | 2,165541 ± 0,012371 | 1,940689 ± 0,007247 | 1,908649 ± 0,004023 |
| k_ce | oui | oui | 660 164 | 1,912901 ± 0,003460 | 2,148313 ± 0,009597 | 1,932169 ± 0,005552 | 1,900646 ± 0,002787 |
| k_noce | oui | non | 660 164 | 1,910873 ± 0,003570 | 2,147753 ± 0,010523 | 1,929945 ± 0,005582 | 1,898546 ± 0,003162 |
| ce_nokey | non | oui (tête) | 643 468 | 1,913763 ± 0,003273 | 2,148780 ± 0,007212 | 1,933537 ± 0,005276 | 1,901419 ± 0,002644 |
| d_mlp384 | non | non | 642 978 | 1,910766 ± 0,003610 | 2,147630 ± 0,010603 | 1,929897 ± 0,005436 | 1,898433 ± 0,003394 |

Écarts appariés (test élargi ; SE ; gagnantes ; t ; p), détail des autres métriques dans
`resume_v7.json` :

| comparaison | test élargi | test externe | val_full |
|---|---|---|---|
| k_ce − ctrl | −0,008519 (SE 0,001325 ; 3/3 ; p = 0,0234) | −0,008003 (3/3 ; p = 0,0124) | −0,008874 (3/3 ; p = 0,0061) |
| k_noce − ctrl | −0,010743 (SE 0,001214 ; 3/3 ; p = 0,0125) | −0,010103 (3/3 ; p = 0,0049) | −0,010901 (3/3 ; p = 0,0027) |
| ce_nokey − ctrl | −0,007151 (SE 0,001399 ; 3/3 ; p = 0,0362) | −0,007230 (3/3 ; p = 0,0177) | −0,008012 (3/3 ; p = 0,0084) |
| d_mlp384 − ctrl | −0,010792 (SE 0,001354 ; 3/3 ; p = 0,0154) | −0,010215 (3/3 ; p = 0,0042) | −0,011009 (3/3 ; p = 0,0029) |
| k_ce − d_mlp384 | +0,002272 (SE 0,000132 ; 0/3 ; t = 17,18 ; p = 0,0034) | +0,002212 (0/3 ; p = 0,0446) | +0,002135 (0/3 ; p = 0,0027) |
| k_noce − d_mlp384 | +0,000049 (SE 0,000166 ; 1/3 ; t = 0,29 ; p = 0,7969) | +0,000113 (1/3 ; p = 0,6236) | +0,000108 (1/3 ; p = 0,2739) |
| ce_nokey − d_mlp384 | +0,003641 (SE 0,000290 ; 0/3 ; t = 12,57 ; p = 0,0063) | +0,002985 (0/3 ; p = 0,0461) | +0,002997 (0/3 ; p = 0,0075) |

Effets principaux du factoriel (par graine appariée) :

| effet | test élargi | test externe | val_full |
|---|---|---|---|
| CE_key avec module clé (k_ce − k_noce) | +0,002224 (SE 0,000237 ; 0/3 ; t = 9,38 ; p = 0,0112) | +0,002100 (0/3 ; p = 0,0186) | +0,002027 (0/3 ; p = 0,0039) |
| CE_key sans module clé (ce_nokey − d_mlp384) | +0,003641 (SE 0,000290 ; 0/3 ; t = 12,57 ; p = 0,0063) | +0,002985 (0/3 ; p = 0,0461) | +0,002997 (0/3 ; p = 0,0075) |
| module clé avec CE_key (k_ce − ce_nokey) | −0,001368 (SE 0,000420 ; 3/3 ; t = −3,26 ; p = 0,0826) | −0,000773 (3/3 ; p = 0,0574) | −0,000862 (3/3 ; p = 0,0458) |
| module clé sans CE_key (k_noce − d_mlp384) | +0,000049 (SE 0,000166 ; 1/3 ; t = 0,29 ; p = 0,7969) | +0,000113 (1/3 ; p = 0,6236) | +0,000108 (1/3 ; p = 0,2739) |
| interaction (k_ce − k_noce) − (ce_nokey − d_mlp384) | −0,001417 (SE 0,000509 ; 3/3 ; t = −2,78 ; p = 0,1084) | −0,000886 (3/3 ; p = 0,1482) | −0,000970 (3/3 ; p = 0,0649) |

## Tâche 3 — Prolongation des pas gelés (d_mlp384, 3 graines 0–2, 800 → 4 000)

`val_full` moyen (bpc) :

| pas gelés | 800 | 1000 | 1200 | 1600 | 2000 | 2400 | 2800 | 3200 | 3600 | 4000 |
|---|---|---|---|---|---|---|---|---|---|---|
| val_full | 1,910766 | 1,909483 | 1,908608 | 1,906699 | 1,905141 | 1,904333 | 1,903745 | 1,903092 | 1,902575 | 1,901738 |

Écart au pas 800 (moyenne 3 graines) : 1000 : −0,001282 (σ 0,000297) · 1200 : −0,002158
(σ 0,000104) · 1600 : −0,004067 (σ 0,000227) · 2000 : −0,005624 (σ 0,000637) · 2400 :
−0,006433 (σ 0,000334) · 2800 : −0,007021 (σ 0,000023) · 3200 : −0,007673 (σ 0,000309) ·
3600 : −0,008191 (σ 0,000697) · 4000 : −0,009028 (σ 0,000614).

Snapshots complets (moyenne ± σ sur 3 graines ; SE/t/p vs ctrl et vs pas 800 dans
`resume_v7.json`) :

| pas gelés | val_full | test40 | test élargi | test externe |
|---|---|---|---|---|
| 3200 | 1,903092 ± 0,003695 | 2,136481 ± 0,008665 | 1,921312 ± 0,005960 | 1,890427 ± 0,003642 |
| 4000 | 1,901738 ± 0,003566 | 2,135287 ± 0,010740 | 1,920297 ± 0,005921 | 1,889332 ± 0,003695 |

Écarts appariés :

| comparaison | test élargi | test externe | val_full |
|---|---|---|---|
| 3200 − ctrl | −0,019376 (SE 0,000914 ; 3/3 ; p = 0,0022) | −0,018222 (3/3 ; p = 0,0002) | −0,018682 (3/3) |
| 4000 − ctrl | −0,020392 (SE 0,000965 ; 3/3 ; p = 0,0022) | −0,019317 (3/3 ; p = 0,0002) | −0,020036 (3/3) |
| 3200 − 800 | −0,008585 (SE 0,000491 ; 3/3 ; p = 0,0033) | −0,008007 (3/3 ; p = 0,0039) | −0,007673 (3/3) |
| 4000 − 800 | −0,009600 (SE 0,000397 ; 3/3 ; p = 0,0017) | −0,009102 (3/3 ; p = 0,0039) | −0,009028 (3/3) |
| 4000 − 3200 | −0,001016 (SE 0,000130 ; 3/3 ; p = 0,0161) | −0,001095 (3/3 ; p = 0,0035) | −0,001354 (3/3 ; p = 0,0317) |

Par graine (test élargi, 800 → 3200 → 4000) : graine 0 : 1,926911 → 1,917427 → 1,916664 ;
graine 1 : 1,937525 → 1,929733 → 1,928646 ; graine 2 : 1,925254 → 1,916777 → 1,915579.
Test40 4000 − 3200 : −0,000066 (2/3 ; p = 0,572), non concluant (bruité).

## Tâche 4 — Largeur 512 (3 graines 0–2)

| bras | params | val_full | test40 | test élargi | test externe |
|---|---|---|---|---|---|
| d_mlp384 | 642 978 | 1,910766 ± 0,003610 | 2,147630 ± 0,010603 | 1,929897 ± 0,005436 | 1,898433 ± 0,003394 |
| d_mlp512 | 655 394 | 1,910353 ± 0,003700 | 2,146728 ± 0,009030 | 1,929434 ± 0,005846 | 1,898025 ± 0,003324 |

Écarts appariés `d_mlp512 − d_mlp384` : test élargi −0,000463 (SE 0,000299 ; 2/3 ;
t = −1,55 ; p = 0,261) ; test externe −0,000408 (SE 0,000100 ; 3/3 ; p = 0,055) ; val_full
−0,000413 (SE 0,000079 ; 3/3 ; p = 0,034) ; val_sub256 −0,000346 (3/3 ; p = 0,066) ; test40
−0,000902 (SE 0,001558 ; 2/3 ; p = 0,621). `d_mlp512 − ctrl` : test élargi −0,011255
(SE 0,001128 ; 3/3 ; p = 0,0099) ; externe −0,010624 (3/3 ; p = 0,0035) ; val_full −0,011421
(3/3 ; p = 0,0020) ; test40 −0,018813 (3/3 ; p = 0,0156).

## Limites

- **Banc de test élargi v3 avec fuite connue de 0,56 % des jetons** (12 lignes / 275 recoupent
  `train.txt`, 27 recoupent `val_sub256`) : tous les chiffres de test élargi et test40 portent
  sur ce banc. La référence propre viendra avec le banc de la vérification v2. Le test externe
  v6 évite ces recouvrements mais reste inclus dans `val_full`.
- Tâches 2, 3 et 4 sur **3 graines** seulement (0–2) : p descriptives, à lire avec la taille
  d'effet et la cohérence entre test élargi, test externe et val_full.
- La tâche 3 ne prolonge que `d_mlp384` (meilleur bras) et pas les autres bras.
- Les temps par run ont été mesurés sur une machine partagée avec d'autres processus (charge
  variable) : ils ne sont pas des temps isolés.
- La reproduction des socles est déterministe à ~5e-5 bpc près par rapport à v6 (`ctrl s0`
  ci-dessus) ; les petites différences viennent de l'environnement d'exécution.

## Repro

```bash
# depuis agents/assemblage-v7, Python avec torch/numpy/psutil
bash launch.sh
# ou :
python -u src/orchestrator.py --phases bases,task1,task2,task4,ext --max-procs 4
python src/aggregate_v7.py     # écrit mesures/resume_v7.json
```

Fichiers : `mesures/resume_v7.json` (agrégat complet, deltas appariés, courbes) ;
`mesures/arm_*_s*.json` (32 runs de bras) ; `mesures/ext_d_mlp384_s{0,1,2}.json`
(3 prolongations, snapshots 3 200 et 4 000). `work/` (socles, poids, logs, corpus) est ignoré
par git.
