# Rapport assemblage-v5 — contrôle socle seul, pont MLP seul, MLP dense seul (ordre B, 5 graines)

**Verdict : RÉUSSI.** Les deux questions sont tranchées par la mesure sur 5 graines (0–4), avec contrôle
socle seul et test élargi (24 827 tokens) comme critère principal. Le pont MLP seul **(b)** bat le contrôle
socle seul de façon significative (**5/5 graines**, −0,0062 ± 0,0016 bpc test élargi, p = 0,0017). Le MLP
dense seul **(d)** fait mieux que (b) de façon significative en `val_full` et `val_sub256` (5/5, p ≤ 0,0005)
et en moyenne sur le test élargi (−0,0010 bpc, 4/5), mais l'écart sur le critère principal est à la limite
(p = 0,0566, non significatif au seuil 5 %). **Décision : on supprime définitivement le spécialiste** ;
le chiffre clé est que sa contribution apprise ON − OFF vaut **−0,000003 bpc** sur le test élargi (≈ 0),
que forcer sa porte dégrade, et qu'en v4 (c) même irrigué sous 4 200× il coûtait +0,0023 bpc face à (b).

Tous les chiffres viennent des commandes exécutées dans `agents/assemblage-v5/` (JSON dans `mesures/`).
La référence (a) `B_frozen` v3 est lue dans `assemblage-v3/mesures/v3_seed*.json` (aucun calcul v5).

## 1. Protocole et contrôles de reproductibilité

- **5 graines** 0–4, même socle de base `work/base/base_s{0..4}.pt` (graines 3–4 reprises de v3).
- **Ordre B** : conjoint 600 pas (batches 3601..4200, lr socle 1,5e-3, ponts 3e-3) puis ponts seuls
  800 pas (batches 2801..3600, socle figé, lr ponts 3e-3).
- **Contrôle `ctrl`** : socle seul, 600 pas (batches 3601..4200, lr 1,5e-3, CE_LM), aucun pont, aucune
  perte auxiliaire.
- **Bras (b)** : clé + mémoire + MLP 48→96→48 à porte scalaire (9 457 paramètres), 0 spécialiste, 0 banque,
  0 routeur ; perte `CE_LM + 1,0 × CE_key` ; 635 255 paramètres.
- **Bras (d)** : clé + mémoire + MLP dense 48→192→48 à porte vectorielle 48 (18 816 paramètres),
  0 spécialiste, 0 banque, 0 routeur ; perte `CE_LM + 1,0 × CE_key` ; 644 614 paramètres.
- **Référence (a)** : checkpoints v3 `B_frozen` (644 233 paramètres, spécialiste 8 978 inclus), 5 graines.
- `val_full` **toutes les 100 pas** dans chaque phase (6 points en conjoint, 8 en gelé) ; critère principal
  = test élargi (275 phrases, 24 827 tokens), avec test40 (40 phrases) et `val_sub256`.
- **Reproductibilité** (écarts maximaux absolus en bpc) :
  - `ctrl` v5 vs contrôle v3 (mêmes 600 pas, mêmes batches, même lr) : `val_full` 2,0e-8 ; test40 1,1e-7 ;
    test élargi 3,3e-8 ; `val_sub256` 2,7e-8 → **identique** (bruit flottant).
  - `b` v5 graines 0–2 vs bras b v4 : `val_full` 4,1e-8 ; test40 3,3e-7 ; test élargi 9,2e-8 ;
    `val_sub256` 1,6e-7 → **identique** : les évaluations `val_full` intermédiaires ne changent pas
    l'entraînement.
- **Temps et mémoire** : calcul lancé à 16:37:14 UTC, terminé à 17:31:43 UTC = **54 min 29 s** mural
  (5 enfants au plus sur 4 cœurs). Durées par graine : `ctrl` 611,8 ± 3,1 s (606–614) ; `b` 1364,6 ± 7,0 s
  (1352–1373) ; `d` 1275,9 ± 7,6 s (1263–1283). Les courbes `val_full` représentent 63 % du temps
  (`ctrl` 366–384 s pour 6 évaluations ; `b` 867–890 s et `d` 783–814 s pour 14 évaluations).
  Pic RSS par processus : 0,892 Gio (garde) / 0,895 Gio (proc) au maximum ; moyennes par bras :
  `ctrl` 0,838, `b` 0,840, `d` 0,837, `a` 1,094 Gio (v3). Mémoire système observée ≤ 2,7 Gio utilisés ;
  garde 5,80 Gio jamais déclenchée.

## 2. Tableau principal (moyenne ± écart-type sur 5 graines, bpc plus bas = mieux)

| Bras | test élargi (principal) | test40 | val_full | val_sub256 | paramètres | pic RSS (Gio) |
|---|---:|---:|---:|---:|---:|---:|
| `ctrl` socle seul (600 pas) | 1,941773 ± 0,006928 | 2,151193 ± 0,024753 | 1,923583 ± 0,005966 | 1,895715 ± 0,007351 | 605 538 | 0,838 ± 0,019 |
| **(b) MLP seul** | **1,935609 ± 0,006181** | **2,139842 ± 0,020155** | **1,917008 ± 0,005428** | **1,889579 ± 0,006897** | **635 255** | 0,840 ± 0,028 |
| **(d) MLP dense seul** | **1,934606 ± 0,005584** | **2,136708 ± 0,020815** | **1,915590 ± 0,005225** | **1,887998 ± 0,006692** | 644 614 | 0,837 ± 0,033 |
| (a) `B_frozen` v3 (réf.) | 1,940086 ± 0,005696 | 2,142146 ± 0,019962 | 1,920780 ± 0,005072 | 1,893331 ± 0,006652 | 644 233 | 1,094 ± 0,009 |

Détail par graine (test élargi / test40 / val_full / val_sub256) :

| Graine | `ctrl` | `b` | `d` | (a) v3 |
|---:|---|---|---|---|
| 0 | 1,935892 / 2,173642 / 1,919561 / 1,890757 | 1,932435 / 2,158388 / 1,914526 / 1,885941 | 1,931009 / 2,152362 / 1,913015 / 1,884840 | 1,936530 / 2,160915 / 1,918310 / 1,889560 |
| 1 | 1,950795 / 2,174937 / 1,927622 / 1,898691 | 1,942254 / 2,155032 / 1,920086 / 1,891600 | 1,940723 / 2,156888 / 1,918699 / 1,889906 | 1,946284 / 2,158733 / 1,923693 / 1,896008 |
| 2 | 1,935347 / 2,148051 / 1,918062 / 1,890035 | 1,928636 / 2,140815 / 1,911711 / 1,884952 | 1,928946 / 2,138557 / 1,910755 / 1,883466 | 1,932896 / 2,142769 / 1,915499 / 1,887895 |
| 3 | 1,949634 / 2,152681 / 1,933400 / 1,908904 | 1,943766 / 2,143138 / 1,926163 / 1,902178 | 1,942031 / 2,137874 / 1,924359 / 1,900191 | 1,947317 / 2,143096 / 1,929300 / 1,905226 |
| 4 | 1,937196 / 2,106655 / 1,919267 / 1,890188 | 1,930955 / 2,101835 / 1,912555 / 1,883224 | 1,930320 / 2,097858 / 1,911122 / 1,881587 | 1,937403 / 2,105219 / 1,917098 / 1,887964 |

## 3. Deltas appariés (X − Y ; 5 graines ; σ = écart-type ddof 0 comme v3/v4, σ₁ = ddof 1 pour le t)

| Comparaison | Métrique | Δ moyen ± σ (σ₁) | Graines gagnées | t apparié | p bilatéral |
|---|---|---:|---:|---:|---:|
| **b − ctrl** | **test élargi** | **−0,006164 ± 0,001635 (0,001828)** | **5/5** | **−7,54** | **0,0017** |
| | test40 | −0,011352 ± 0,005500 (0,006149) | 5/5 | −4,13 | 0,0145 |
| | val_full | −0,006574 ± 0,000872 (0,000975) | 5/5 | −15,07 | 0,0001 |
| | val_sub256 | −0,006136 ± 0,000979 (0,001095) | 5/5 | −12,53 | 0,0002 |
| **d − ctrl** | **test élargi** | **−0,007167 ± 0,001704 (0,001905)** | **5/5** | **−8,41** | **0,0011** |
| | test40 | −0,014485 ± 0,004822 (0,005391) | 5/5 | −6,01 | 0,0039 |
| | val_full | −0,007993 ± 0,000954 (0,001067) | 5/5 | −16,75 | 0,0001 |
| | val_sub256 | −0,007717 ± 0,001222 (0,001367) | 5/5 | −12,63 | 0,0002 |
| **d − b** | **test élargi** | **−0,001004 ± 0,000755 (0,000845)** | **4/5** | **−2,66** | **0,0566** |
| | test40 | −0,003134 ± 0,002803 (0,003133) | 4/5 | −2,24 | 0,0890 |
| | val_full | −0,001418 ± 0,000273 (0,000305) | 5/5 | −10,41 | 0,0005 |
| | val_sub256 | −0,001581 ± 0,000290 (0,000324) | 5/5 | −10,91 | 0,0004 |
| a − ctrl | test élargi | −0,001687 ± 0,001895 (0,002118) | 3/5 | −1,78 | 0,1496 |
| | test40 | −0,009047 ± 0,005238 (0,005856) | 5/5 | −3,45 | 0,0259 |
| | val_full | −0,002802 ± 0,001079 (0,001206) | 5/5 | −5,19 | 0,0065 |
| | val_sub256 | −0,002384 ± 0,000807 (0,000902) | 5/5 | −5,91 | 0,0041 |
| b − a | test élargi | −0,004477 ± 0,001014 (0,001133) | 5/5 | −8,83 | 0,0009 |
| | test40 | −0,002305 ± 0,001326 (0,001483) | 4/5 | −3,48 | 0,0254 |
| | val_full | −0,003772 ± 0,000453 (0,000506) | 5/5 | −16,67 | 0,0001 |
| | val_sub256 | −0,003752 ± 0,000717 (0,000802) | 5/5 | −10,46 | 0,0005 |
| d − a | test élargi | −0,005480 ± 0,000996 (0,001113) | 5/5 | −11,01 | 0,0004 |
| | test40 | −0,005439 ± 0,002360 (0,002639) | 5/5 | −4,61 | 0,0100 |
| | val_full | −0,005190 ± 0,000431 (0,000481) | 5/5 | −24,11 | < 0,0001 |
| | val_sub256 | −0,005333 ± 0,000770 (0,000861) | 5/5 | −13,86 | 0,0002 |

Deltas par graine sur le critère principal (test élargi) :
- **b − ctrl** : s0 −0,003457 ; s1 −0,008541 ; s2 −0,006711 ; s3 −0,005868 ; s4 −0,006241.
- **d − ctrl** : s0 −0,004883 ; s1 −0,010072 ; s2 −0,006402 ; s3 −0,007603 ; s4 −0,006876.
- **d − b** : s0 −0,001426 ; s1 −0,001531 ; s2 **+0,000310** ; s3 −0,001736 ; s4 −0,000635.

## 4. Réponse 1 — le pont MLP seul apporte-t-il un gain significatif contre le contrôle socle seul ?

**Oui.** Sur le critère principal (test élargi), **(b) gagne sur 5/5 graines** : −0,006164 bpc en moyenne,
écart-type apparié 0,001635 (ddof 0) / 0,001828 (ddof 1), t = −7,54, p = 0,0017. Le gain est aussi
significatif sur test40 (−0,011352 ± 0,005500, 5/5, p = 0,0145), `val_full` (−0,006574 ± 0,000872, 5/5,
p = 0,0001) et `val_sub256` (−0,006136 ± 0,000979, 5/5, p = 0,0002). Le bras (d) sans spécialiste gagne
aussi 5/5 contre le contrôle sur les 4 métriques (test élargi −0,007167 ± 0,001704, p = 0,0011).

**D'où vient le gain (courbe `val_full` toutes les 100 pas, moyenne 5 graines) :**

| Phase / pas | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl` conjoint | 1,941686 | 1,934539 | 1,929444 | 1,929693 | 1,925843 | 1,923583 | — | — |
| `b` conjoint | 1,942166 | 1,935931 | 1,931389 | 1,932022 | 1,928409 | 1,926281 | — | — |
| `d` conjoint | 1,942232 | 1,935961 | 1,931385 | 1,932027 | 1,928392 | 1,926306 | — | — |
| `b` gelé (ponts seuls) | 1,923557 | 1,921975 | 1,920635 | 1,919415 | 1,918700 | 1,918183 | 1,917268 | 1,917008 |
| `d` gelé (ponts seuls) | 1,923297 | 1,921505 | 1,920094 | 1,918721 | 1,917780 | 1,916818 | 1,915998 | 1,915590 |

- Pendant la phase conjointe, (b) et (d) sont **derrière** le contrôle : Δ(b − ctrl) = +0,000480 au pas 100
  puis +0,002698 au pas 600 (0/5 graine gagnante aux pas 200–600) ; Δ(d − ctrl) = +0,000546 → +0,002723.
- Dès le pas 100 de la phase gelée, (b) rejoint le contrôle (1,923557 vs 1,923583) et (d) le dépasse
  (1,923297) ; au pas 800, (b) est à 1,917008 (−0,006574 vs contrôle) et (d) à 1,915590 (−0,007993).
  **Tout le gain bpc vient des 800 pas de ponts sur socle figé**, pas de la phase conjointe.

## 5. Réponse 2 — le MLP dense seul fait-il mieux que le MLP seul ?

**Oui en validation, de façon significative ; sur le test élargi, avantage moyen mais à la limite du seuil.**

- `val_full` : d − b = −0,001418 ± 0,000273 bpc, **5/5 graines**, t = −10,41, p = 0,0005.
- `val_sub256` : d − b = −0,001581 ± 0,000290 bpc, **5/5**, t = −10,91, p = 0,0004.
- **test élargi (critère principal)** : d − b = −0,001004 ± 0,000755 bpc (σ₁ = 0,000845), **4/5**
  (seule la graine 2 perd, +0,000310), t = −2,66, **p = 0,0566** → non significatif au seuil 5 %.
- test40 : d − b = −0,003134 ± 0,002803 bpc, 4/5, t = −2,24, p = 0,0890.
- Courbe gelée d − b : 4/5 au pas 100 (−0,000260), puis **5/5 à chaque pas de 200 à 800** :
  −0,000470 / −0,000540 / −0,000693 / −0,000920 / −0,001365 / −0,001270 / −0,001418.
- Coût : (d) ajoute 9 359 paramètres (644 614 vs 635 255), même RSS (0,837 vs 0,840 Gio).
  Porte MLP : scalaire 0,229–0,276 en (b) ; vectorielle 48 canaux, moyenne |g| 0,171–0,183, norme 1,20–1,28 en (d).

**Norme de gradient (pas 600 conjoint, moyenne 5 graines) — cible < 4 200× le socle :**

| Bras | socle / MLP | socle / (clé + mémoire + MLP) | détail socle / MLP par graine |
|---|---:|---:|---|
| (b) MLP seul | **57,9× ± 26,0** | 6,1× ± 0,2 | 61,0 / 48,3 / 96,9 / 66,5 / 16,9 |
| (d) MLP dense seul | **140,0× ± 13,4** | 6,1× ± 0,1 | 137,9 / 145,6 / 116,6 / 157,5 / 142,1 |

Pour (d), le ratio socle / MLP dense est de 36,2× (pas 10), 82,8× (100), 120,3× (300) et 140,0× (600) :
**la norme du gradient du MLP dense reste très en dessous de 4 200× celle du socle** (et le total des ponts
est à 6,1× du socle). Le MLP dense n'est donc pas un pont affamé en gradient ; son avantage reste pourtant
petit sur le test élargi (+0,10 pt en moyenne, 4/5 graines).

## 6. Référence (a) `B_frozen` v3

(a) reste devant le contrôle sur `val_full` (−0,002802, 5/5, p = 0,0065) et test40 (−0,009047, 5/5,
p = 0,0259), mais pas sur le test élargi (−0,001687 ± 0,001895, 3/5, p = 0,1496) — même constat que v3.
Les deux bras v5 sans spécialiste battent (a) sur le test élargi : (b) −0,004477 ± 0,001014 (5/5,
p = 0,0009) et (d) −0,005480 ± 0,000996 (5/5, p = 0,0004).

## 7. Décision sur le spécialiste : on le supprime

Chiffres mesurés en v4 (`assemblage-v4/mesures/probe_spec.json`, `probe_linear.json`, `resume_v4.json`) :

- **Contribution apprise ON − OFF** (porte apprise, moyenne 3 graines) : test40 **+0,0000012 bpc**,
  test élargi **−0,0000033 bpc**, `val_sub256` **+0,0000006 bpc** → ≈ 0.
- **Pourquoi** : porte effective 0,0045 ; résidu RMS 0,0012 vs état caché 2,368 (ratio 0,00051, soit 0,05 %) ;
  `out_mix` diagonale 0,928 (la sortie n'est ni détachée ni écrasée par la lecture du socle) ; gradient LM
  présent sur toute la tête mais norme `gain_table` / socle = 0,0184 / 476,1 = **25 872× plus faible** ;
  contribution linéarisée `<grad_delta, delta>` = −1,09e-5 bpc.
- **Forcer la porte dégrade** (échelle absolue, moyenne 3 graines, vs OFF) : +0,5 → test40 +0,000899 /
  test élargi +0,000232 ; +1,0 → +0,002240 / +0,000725 ; +2,0 → +0,002962 / +0,001129.
- **Même bien irrigué, le spécialiste coûte** : en v4 (c), le ratio socle / gain tombe à 2 249× (et 380×
  avec la porte dense), sous la cible 4 200× (réf. v3 : 22 369×), mais (c) reste derrière (b) de
  **+0,001331 bpc test40, +0,001887 val_full, +0,002302 test élargi**.
- **La v5 montre qu'on n'en a pas besoin** : (d) sans spécialiste, sans banque, sans routeur gagne 5/5
  contre le contrôle sur les 4 métriques (test élargi −0,007167, p = 0,0011) et fait mieux que (b) en
  validation (5/5). Le spécialiste n'apporte aucun bpc mesurable, dégrade quand on l'active, et coûte
  quand on l'irrigue : **on le supprime définitivement** (pas de nouvelle tentative de porte non saturante
  avec gradient/lr dédiés). On garde le pont MLP ; (d) MLP dense seul est le meilleur bpc moyen, (b) reste
  la variante la moins chère (9 359 paramètres de moins) si le budget de paramètres primait.

## 8. Limites

- 5 graines (0–4) ; le test élargi est extrait de `val.txt` (275 phrases, 24 827 tokens), pas un test
  externe indépendant ; l'écart (d) − (b) sur le critère principal est à la limite (p = 0,0566) et repose
  sur 4/5 graines ; 10 graines et un test externe plus grand restent nécessaires pour trancher (b) vs (d).
- En v5, (b) et (d) gardent la clé et la mémoire comme en v4 (b) ; l'effet propre de la clé/mémoire sur le
  bpc n'est pas isolé ici (la clé porte la CE auxiliaire `CE_key` ; la mémoire n'a pas d'effet mesuré en v3).
- La décision sur le spécialiste s'appuie sur les mesures v4 (sonde + bras c) ; aucun spécialiste n'a été
  réentraîné en v5, conformément à la consigne (bras ctrl, b, d).
- `val_full` toutes les 100 pas coûte 63 % du temps de calcul (54 min 29 s au total, 5 enfants sur 4 cœurs) ;
  les courbes sont complètes (6 points conjoint, 8 points gelé) mais le budget est dominé par l'évaluation.
- La référence (a) est celle des checkpoints v3 existants (pas de réentraînement v5).

## 9. Ce qui reste à faire

1. Trancher (b) vs (d) sur 10 graines et un test externe indépendant (> 100 000 tokens) : l'écart test
   élargi est −0,0010 bpc (4/5, p = 0,057), l'écart validation est net (−0,0014, 5/5).
2. Isoler la clé et la mémoire dans (b)/(d) (MLP seul strict, sans clé ni mémoire, ou sans `CE_key`) pour
   savoir si les 20 260 paramètres de clé + mémoire sont utiles au bpc.
3. Balayer la taille du MLP (96 / 192 / 384, 1 ou 2 couches) et la porte (scalaire vs vectorielle) pour
   savoir si le gain de (d) vient de la capacité ou de la porte par canal.
4. Confirmer sur un corpus différent et avec un test externe que le gain du pont MLP (−0,0062 bpc test
   élargi contre contrôle) se généralise.

## 10. Fichiers

- `src/v5_model.py` : `PulseV5` (variantes `ctrl`, `b`, `d`) et `DenseBridgeMLP`.
- `src/train_v5.py` : entraînement 5 graines × 3 bras, ordre B, contrôle, `val_full`/100 pas, gradients,
  portes, paramètres, RSS, garde 5,80 Gio → `mesures/arm_{ctrl,b,d}_s{0..4}.json`.
- `src/aggregate_v5.py` : moyennes, deltas appariés (σ, σ₁, graines gagnantes, t, p), courbes, ratios de
  gradient, contrôles de reproductibilité → `mesures/resume_v5.json`.
- `src/common.py`, `src/v3_model.py`, `src/swarm_v2.py`, `src/train_arms_routes.py`, `src/base_train.py`,
  `src/make_tokenized.py`, `vendor/` : socle et briques repris de v3/v4.
- `assets/` : tokenizer BPE et `task_labels_v3.json` ; les CSV de phrases de test
  (`e10_test_phrases.csv`, `test_large_v3.csv`) sont repris de la branche v3 pour l'exécution et **non
  commités** (corpus brut, ignorés par `.gitignore`, voir `README.md`).
- `launch.sh`, `README.md` : reproduction (`bash launch.sh`). `work/` (corpus, checkpoints, logs) est
  ignoré par git ; aucun poids, aucun `__pycache__` commité.
