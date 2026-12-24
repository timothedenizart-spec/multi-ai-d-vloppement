# Rapport — invention-architecture : BOURGEON, ANTI, CONSOLIDE sur le socle v7

Branche `freebuff/invention-architecture` (`freebuff/confirmation-v7`, `a621754`).
Dossier : `agents/invention-architecture/`.
Machine DESKTOP-K9A2S55, 1 thread (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONHASHSEED=0`), torch 2.15.0+cpu, un seul entraînement lourd à la fois. Un processus
Python d'un autre dossier tournait au début de la campagne (PID 8128, ~0,4 Go) : il n'a
pas été touché. Tous nos runs sont séquentiels. Tous les chiffres viennent des 12 JSON
commités dans `mesures/`, produits par `src/train_arch.py` et `src/aggregate.py`.

## 1. Ce qui a été lu et ce qui n'est pas refait

Rapports lus : `invention-couche-calcul` (NAB, SURSAUT, VITAL), `confirmation-v7`
(ls005 retenu, swiglu256 partiel, relu2 écarté), `assemblage-v7` (pont dense 384,
défaut v7), `verification-sprint` (bancs Wikipédia indépendants). Déjà écartés et non
reproposés : JEPA/SG-JEPA, TTT/poids rapides/Titans comme gain d'intelligence, tête
spécialiste, raffineur de profondeur, PKM, MoE top-1 sur le pont, adaptateur étroit,
réseau de voisins, règles du premier neurone, têtes plus profondes, portes de confiance
au softmax, distillation born-again, relu2, swiglu256 non adopté, NAB (déjà testé),
SURSAUT et VITAL (concepts déjà écrits dans `invention-couche-calcul`).

Vérifié par recherche dans le code des branches : les noms et mécanismes BOURGEON
(élagage + repousse alignée au gradient), ANTI (marge contrastive sur l'erreur top-1
propre) et CONSOLIDE (méta-plasticité par neurone) n'apparaissent dans aucun code
antérieur du dépôt.

## 2. Protocole apparié (identique pour les 4 bras)

- Socle PULSE `base_s{seed}.pt` (605 538 p, 2800 pas) **gelé** ; graines 0, 1, 2.
- Pont dense v7 : 48→384→48 GELU + porte 48, 37 440 p, **642 978 p totales**,
  36 864 MACs de pont / jeton, 634 819,5 MACs totaux / jeton.
- 400 pas, lots 2801..3200, batch 8, séquence 128, lr pont 3e-3, AdamW wd 0,01,
  clip 1,0, lissage des étiquettes 0,05 (défaut `ls005`), évaluation non lissée.
- Bancs indépendants (SHA-256 revérifiés au démarrage de chaque run, 0 recouvrement
  train/val selon `verification-sprint`) : `wiki_ext.csv` (232 phrases, 10 800 jetons,
  **critère**) et `wiki_large.csv` (116 phrases, 4 611 jetons). Évaluation
  `evaluate_phrases_batched`, batch 16, `eval()`, `torch.no_grad()`.
- Δ = bras − contrôle apparié par graine (négatif = bras meilleur) ; SE appariée
  (ddof=1)/√n ; p bilatéral Student df = 2 ; graines gagnantes = Δ < 0.

### Paramètres, MACs, coûts

| bras | params pont | params total | MACs totaux / jeton | ratio vs v7 | ajout |
|---|---:|---:|---:|---:|---|
| `ctrl` (v7 ls005) | 37 440 | 642 978 | 634 819,5 | ×1,0000 | — |
| `bourgeon` | 37 440 | 642 978 | 634 819,5 | ×1,0000 | 0 p, 0 MAC inférence ; RMS d'utilité + 3 repousses |
| `anti` | 37 440 | 642 978 | ≈ 634 819,5 + ~1 100 ops | ≈ ×1,002 | 0 p, 0 état |
| `consolide` | 37 440 | 642 978 | 634 819,5 | ×1,0000 | 0 p ; 2×384 scalaires d'état en entraînement |

### Contrôles exécutés

- `python src/test_arch.py` → **17/17 OK** (RC=0) : params 37 440 / 642 978, MACs
  identiques, init déterministe, marge ANTI nulle quand le bon jeton dépasse déjà,
  gradient ANTI dans le bon sens, repousse BOURGEON de k neurones avec colonne de sortie
  nulle et cosinus 0,989 avec `-g_h`, premiers pas CONSOLIDE neutres puis accord u=1,
  bornes de `m_j` respectées.
- Garde mémoire 5,80 Go : jamais déclenchée ; **pic RSS max 0,563 GiB**.
- Garde 5 min : **12/12 runs `wall_guard_ok_300s = true`**, temps mural 104,9–113,4 s
  par run (évaluation incluse). Aucun run tronqué.

## 3. Résultats mesurés (3 graines, appariés)

Moyennes absolues (bpc, plus bas = mieux) :

| bras | `wiki_ext` (critère) | `wiki_large` |
|---|---:|---:|
| `ctrl` | 3,339165 | 3,112035 |
| `bourgeon` | 3,338838 | 3,111910 |
| `anti` | 3,337030 | 3,109205 |
| `consolide` | 3,339132 | 3,111988 |

Écarts appariés `bras − ctrl` :

| bras | banc | Δ moyen | SE | gagnantes | t | p | % relatif | Δ par graine (s0, s1, s2) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `bourgeon` | `wiki_ext` | −0,000327 | 0,000462 | 2/3 | −0,71 | 0,5524 | −0,010 % | −0,000670 / +0,000587 / −0,000898 |
| | `wiki_large` | −0,000124 | 0,000115 | 2/3 | −1,08 | 0,3922 | −0,004 % | −0,000228 / +0,000105 / −0,000249 |
| `anti` | `wiki_ext` | −0,002135 | 0,002201 | 2/3 | −0,97 | 0,4343 | −0,064 % | −0,005534 / −0,002856 / +0,001986 |
| | `wiki_large` | −0,002829 | 0,001646 | 3/3 | −1,72 | 0,2277 | −0,091 % | −0,005748 / −0,002687 / −0,000052 |
| `consolide` | `wiki_ext` | −0,000033 | 0,000015 | 3/3 | −2,18 | 0,1605 | −0,001 % | −0,000047 / −0,000003 / −0,000048 |
| | `wiki_large` | −0,000046 | 0,000009 | 3/3 | −5,02 | 0,0375* | −0,001 % | −0,000030 / −0,000061 / −0,000048 |

\* `p = 0,0375` à n=3 sur un seul banc, **sans correction de multiplicité** (3 bras ×
2 bancs = 6 tests) et pour un écart de **0,000046 bpc** (< 0,001 % relatif) : à lire comme
un signal de mécanisme réel mais d'ampleur négligeable, pas comme une amélioration.

### Vérification des prédictions écrites avant mesure

| bras | prédiction | seuil | observé | verdict |
|---|---|---|---|---|
| **BOURGEON** | H1 `Δ(wiki_ext)` | ≤ −0,002, ≥2/3 gagnantes | −0,000327, 2/3, p=0,55 | **non confirmée** |
| | H2 `Δ(wiki_large)` | ≤ −0,0015, ≥2/3 | −0,000124, 2/3, p=0,39 | **non confirmée** |
| | H3 utilité des renaissants | médiane ≥ 50 % des non touchés | non enregistrée par unité dans le JSON (limite d'implémentation) | **non mesurée** |
| **ANTI** | H1 `Δ(wiki_ext)` | ≤ −0,002, ≥2/3 gagnantes | −0,002135, 2/3, p=0,43 | **seuil moyen atteint, non significatif** |
| | H2 `Δ(wiki_large)` | ≤ −0,0015, ≥2/3 | −0,002829, 3/3, p=0,23 | **seuil moyen atteint, non significatif** |
| | H3 marge active + CE non dégradée | marge active > 0 ; CE ≤ +0,10 nat | hinge actif sur 79–80 % des jetons ; CE moyenne 3,968 (3,9647–3,9717) vs ctrl 3,956 (moyenne des last50 3,9428–3,9686), écart ≈ +0,012 nat | **confirmée** |
| **CONSOLIDE** | H1 `Δ(wiki_ext)` | ≤ −0,0015, ≥2/3 | −0,000033, 3/3, p=0,16 | **non confirmée en ampleur** |
| | H2 `Δ(wiki_large)` | ≤ −0,001, ≥2/3 | −0,000046, 3/3, p=0,0375 | **non confirmée en ampleur** |
| | H3 dispersion de `m_j` | écart-type ≥ 0,05 ; ≥10 % sous 0,95 et ≥10 % au-dessus de 1,05 ; corrélation positive avec l'utilité | `m_final_std` 0,0115–0,0121 ; 0 % sous 0,95 ; 0–0,5 % au-dessus de 1,05 ; corrélation non mesurée | **non confirmée** (le mécanisme reste trop timide) |

Diagnostics d'entraînement :
- **BOURGEON** : 3 repousses de 12 neurones par run (36 / 384 = 9,4 %), comme prévu ;
  norme du gradient moyen `||g_h||` à la repousse = 2,6e-6 à 6,5e-6, très faible : la
  direction `-g_h` est presque du bruit (les gradients par jeton se compensent), ce qui
  explique probablement l'effet nul. Utilité finale : `u_min≈0,09`, `u_med≈0,25`,
  `u_max≈0,68–0,71` (aucune valeur enregistrée par neurone renaissant).
- **ANTI** : marge active sur 79–80 % des jetons ; le jeton faux dépassait déjà la cible
  sur 73–74 % des jetons. La `hinge_mean` ≈ 2,22 (échelle non normalisée) ; la CE
  d'entraînement reste au niveau du contrôle (moyenne 3,968 contre 3,956, +0,012 nat), donc le terme anti n'a pas cassé
  l'apprentissage du langage.
- **CONSOLIDE** : `|u|` moyen 0,137, `u` moyen +0,010 à +0,013 (léger accord positif) ;
  `m_j` reste dans [0,98, 1,06] : la borne ±50 % n'est jamais approchée en 400 pas
  (η_m = 0,002). Le mécanisme agit donc comme une modulation infime, cohérente avec
  l'écart mesuré (~3–5e-5 bpc).

## 4. Verdict honnête

**Ce qui marche :**
- Rien ne « augmente considérablement l'intelligence » ici. Au mieux, **ANTI** montre un
  signal moyen favorable et reproductible en direction : −0,0021 bpc sur `wiki_ext`
  (2/3 graines) et −0,0028 sur `wiki_large` (3/3), soit −0,06 % à −0,09 % relatif.
  Le mécanisme fonctionne comme prévu (marge active sur ~80 % des jetons, CE intacte),
  mais **l'effet n'est pas statistiquement établi à n=3** (p = 0,43 et 0,23 ; SE
  appariée du même ordre que l'écart). C'est un candidat à confirmer, pas un résultat.
- **CONSOLIDE** produit un effet minuscule mais de signe identique sur 6/6 paires
  bras/graine/banc (−3e-5 à −6e-5 bpc). L'effet est réel au sens statistique sur
  `wiki_large` (p=0,0375 sans correction) mais **pratiquement nul** (< 0,001 % relatif)
  et le mécanisme reste trop timide (`m_j` dans ±6 %, H3 échoue). À η_m plus grand et
  avec un ancrage, le concept mériterait un seul run de balayage ; en l'état, **non
  retenu**.
- **BOURGEON** est **neutre** : Δ = −0,00033 / −0,00012, 2/3 graines, p > 0,39.
  L'élagage/repousse n'améliore rien à ce budget. Diagnostic probable : la direction du
  gradient moyen de lot est trop faible (norme ~1e-6) et/ou les neurones élus étaient
  encore utiles. Résultat négatif propre, avec le mécanisme correctement exécuté
  (repousses bien déclenchées, sortie remise à 0, paramètres inchangés).

**Ce qui ne marche pas / n'est pas démontré :**
- Aucun bras n'atteint une significativité robuste avec les seuils écrits d'avance :
  BOURGEON échoue H1/H2, CONSOLIDE échoue H1/H2/H3 en ampleur, ANTI atteint les seuils
  moyens H1/H2 mais pas la significativité.
- n=3 graines, un seul lr, un seul régime (400 pas, socle gelé), un seul domaine
  (Wikipédia). p non corrigées pour multiplicité. Les p-values à n=3 supposent la
  normalité, non testée.
- BOURGEON H3 non mesurée (utilité par neurone non sauvegardée) ; CONSOLIDE corrélation
  `m_j`/utilité non mesurée.
- Les gains, même chez ANTI, sont de l'ordre de 0,002–0,003 bpc, très loin d'une hausse
  « considérable » d'intelligence. Le protocole (pont seul, socle gelé) borne ce que
  peut apporter une modification du pont ; les leviers d'apprentissage globaux
  (lissage 0,05 : ~0,07 bpc en protocole complet) pèsent ~30× plus.

## 5. Recommandations

1. **ANTI** : seul candidat à poursuivre. Confirmer sur 6–10 graines et sur le protocole
   complet v7 (600 pas conjoints + 800 gelés, où l'effet peut croître comme ls005), puis
   balayer `λ ∈ {0,03, 0,1, 0,3}` et `m ∈ {0,25, 0,5, 1,0}` ; vérifier la calibration
   (entropie des logits) et le banc E1 copie/rappel. Coût ≈ ×1,002, donc presque gratuit.
2. **BOURGEON** : ne pas retenir en l'état. Si on veut tester la réallocation de capacité
   sérieusement : sauvegarder l'utilité par neurone avant/après, n'élire que des
   neurones réellement morts (`U_j < 0,05·médiane`), et remplacer la direction du gradient
   moyen (trop bruitée) par la première composante principale d'un lot de gradients par
   jeton ou par la direction résiduelle du dernier lot avant la repousse.
3. **CONSOLIDE** : non retenu à η_m=0,002. Un balayage unique η_m ∈ {0,01, 0,02} avec
   ancrage vers 1 et mesure de la dispersion de `m_j` dirait si le mécanisme peut peser
   plus de 0,0001 bpc ; sans cela, l'effet est trop faible pour un coût de mise en œuvre.
4. **Ne pas présenter** ces trois concepts comme des gains d'intelligence ; seul ANTI a un
   signal directionnel, non prouvé.

## 6. Repro

```bash
cd agents/invention-architecture
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python src/test_arch.py
for arm in ctrl bourgeon anti consolide; do
  for s in 0 1 2; do
    python src/train_arch.py --arm $arm --seed $s
  done
done
for arm in bourgeon anti consolide; do
  python src/aggregate.py --arm $arm --seeds 0,1,2
done
```

Les checkpoints de base et le corpus tokenisé sont lus hors dépôt dans
`sprint-ponts/agents/sprint-ponts/work` (ou `--work-root` / `PULSE_WORK_ROOT`).
Aucun poids, aucun `__pycache__`, aucun fichier de travail n'est versionné dans ce dossier.

---

## 7. Protocole complet v7 — confirmation ANTI sur 6 graines

Décision de Timothée Denizart : confirmer ANTI sur 6 graines (0–5) avec le protocole
complet v7 (600 pas conjoints + 800 pas gelés), contrôle apparié `ls005`, éval CE non
lissée sur `wiki_ext` / `wiki_large`. BOURGEON et CONSOLIDE sont arrêtés et restent non
retenus (§4).

### 7.1 Harnais et contrôle de fidélité

- `src/train_v7full.py` : ordre B exact, deux phases séparées (< 5 min visées), lots
  3601..4200 puis 2801..3600, lr socle 1,5e-3 / pont 3e-3 (phase jointe), lr pont 3e-3
  (phase gelée), AdamW wd 0,01, clip 1,0, batch 8, séquence 128, 1 thread, lissage 0,05,
  éval non lissée, garde mémoire 5,80 Go. L'état de la phase jointe est sauvé hors dépôt
  (`work/ckpt/`) pour reprendre la phase gelée sans changer le protocole (l'optimiseur
  est recréé au changement de phase dans le protocole v7 d'origine).
- `run_full.sh` : vérifie avant chaque phase qu'aucun python d'entraînement d'un autre
  agent ne tourne (`check_python.ps1`, motifs `train|run_all|mesurer|entrain`), attend et
  réessaie toutes les 5 s, sans jamais tuer de processus. Un seul run lourd à la fois.
- **Contrôle de fidélité** : le contrôle `ctrl` graine 0 entraîné par ce harnais
  (`mesures/v7full_ctrl_s0.json`) donne `wiki_ext = 3,2754093142874403` et
  `wiki_large = 3,0343013244751886`, pertes de phases `3,9589076042175293` (join) et
  `4,007864475250244` (frozen) : **écart 0,0** avec `confirmation-v7/mesures/v7_ls005_s0.json`.
  Le contrôle apparié des graines 0–5 est donc les JSON `v7_ls005_s0..5.json` de
  `confirmation-v7` (mêmes socles, mêmes lots, mêmes pas, même lr, même lissage).
- Params : bras et contrôle 642 978 p totales (37 440 p de pont). MACs : 634 819,5 par
  jeton pour le contrôle ; ≈ 634 819,5 + ~1 100 ops par jeton pour ANTI (≈ ×1,002) ;
  même nombre de paramètres et même architecture.

### 7.2 Résultats par graine (6 graines, appariées)

| graine | ctrl `wiki_ext` | ANTI `wiki_ext` | Δ ext | ctrl `wiki_large` | ANTI `wiki_large` | Δ large | train ANTI (s) | RSS ANTI (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3,275409 | 3,249028 | −0,026381 | 3,034301 | 3,012386 | −0,021915 | 524,2 | 0,519 |
| 1 | 3,306287 | 3,275106 | −0,031181 | 3,084358 | 3,056782 | −0,027576 | 526,8 | 0,523 |
| 2 | 3,245433 | 3,218911 | −0,026522 | 3,022488 | 3,002342 | −0,020146 | 545,6 | 0,532 |
| 3 | 3,323498 | 3,295883 | −0,027614 | 3,090173 | 3,065753 | −0,024420 | 554,6 | 0,533 |
| 4 | 3,264474 | 3,234315 | −0,030160 | 3,039357 | 3,013179 | −0,026178 | 527,2 | 0,533 |
| 5 | 3,237851 | 3,211352 | −0,026499 | 3,008406 | 2,984612 | −0,023794 | 493,6 | 0,519 |

Temps ANTI détaillés (phase jointe + phase gelée, secondes) : s0 306,6+217,5 ;
s1 301,9+224,9 ; s2 290,4+255,2 ; s3 336,2+218,5 ; s4 304,6+222,6 ; s5 290,4+203,2.
Temps d'entraînement du contrôle `ls005` (confirmé par `confirmation-v7`) : 489,1 / 490,3 /
517,3 / 517,0 / 519,6 / 520,7 s ; total avec éval 494,7–526,5 s. RSS max : ANTI 0,533 GiB,
contrôle 0,546 GiB (garde 5,80 Go jamais déclenchée). Les phases jointes dépassent 300 s
sous charge machine partagée (290–336 s) ; elles ne sont pas tronquées. Note : le champ
`eval_seconds` des JSON `v7full_anti_s0..2.json` est invalide (mélange d'horloges
`time.time()` / `time.monotonic()`), il n'est pas utilisé ; `train_seconds` et les bpc ne
sont pas affectés. Le champ correct s'appelle `eval_seconds_approx` à partir de s3.

### 7.3 Agrégats appariés (n = 6, contrôle `v7_ls005_s0..5.json`)

Δ = ANTI − contrôle ; négatif = ANTI meilleur ; SE appariée (ddof=1)/√6 ; p bilatéral
Student df = 5 ; gagnantes = Δ < 0.

| banc | ctrl moyen | ANTI moyen | Δ moyen | SE | t | p | gagnantes | % relatif |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wiki_ext` (critère) | 3,275492 | 3,247432 | **−0,028060** | 0,000856 | −32,79 | **4,957e−07** | **6/6** | −0,857 % |
| `wiki_large` | 3,046514 | 3,022509 | **−0,024005** | 0,001110 | −21,63 | **3,918e−06** | **6/6** | −0,788 % |

Coût final : **params identiques** 642 978 (37 440 de pont, contrôle et ANTI) ; MACs
matriciels identiques 36 864 (pont) et 634 819,5 (total par jeton). ANTI ajoute par jeton
un `argmax` sur 1024 classes (détaché) et une marge ReLU, estimé ≈ +1 100 ops par jeton,
soit ≈ ×1,002 du total ; ce surcoût est une estimation arithmétique, pas une mesure
profileur. Mémoire et état ajoutés : 0.

### 7.4 Prédiction initiale vs mesuré

| échéance | prédiction écrite avant mesure | mesuré | verdict |
|---|---|---|---|
| 400 pas gelés (première campagne) | H1 `Δ(wiki_ext) ≤ −0,002`, ≥2/3 gagnantes | −0,002135, 2/3, p=0,43 | seuil moyen atteint, non significatif |
| **protocole complet v7, 6 graines** | H1 `Δ(wiki_ext) ≤ −0,002`, ≥2/3 gagnantes | **−0,028060, 6/6, p=4,96e−7** | **confirmée, dépassée (~13×)** |
| protocole complet v7, 6 graines | H2 `Δ(wiki_large) ≤ −0,0015`, ≥2/3 | **−0,024005, 6/6, p=3,92e−6** | **confirmée, dépassée (~16×)** |
| mécanisme (4 phases) | H3 marge active, CE d'entraînement non cassée | marge active sur 80,2–81,3 % des jetons ; jeton faux devant la cible sur 72,0–72,3 % ; CE gelée finale 3,7897–4,0085 (contrôle 3,777–4,096 selon graine) | **confirmée** |

Lecture : sur socle gelé 400 pas, ANTI ne donnait qu'un signal non significatif
(−0,0021 bpc). En phase conjointe (socle dégelé), l'effet est ~13× plus grand et très
stable : 6/6 graines sur les deux bancs, p < 1e-5. C'est le même phénomène que pour
`ls005` (effet amplifié en protocole complet). L'ampleur reste modeste en absolu
(−0,028 bpc, −0,86 % relatif) : ce n'est pas une hausse « considérable » d'intelligence,
mais un gain net, reproductible et statistiquement solide sur ce protocole.

### 7.5 Condition de poursuite et balayage

Condition fixée par Timothée : `p < 0,05` et 5/6 ou 6/6 sur au moins un banc, direction
favorable sur les deux. **Condition atteinte** (6/6 et p < 1e−5 sur les deux bancs) :
le balayage λ/marge est lancé (`run_sweep.sh`) autour de (λ=0,1 ; marge=0,5), 3 graines
(0,1,2), une valeur changée à la fois : (0,05 ; 0,5), (0,20 ; 0,5), (0,1 ; 0,25),
(0,1 ; 1,0). Les résultats du balayage sont ajoutés au §8 au fur et à mesure ; toute
configuration non finie est signalée comme telle.

**Verdict global ANTI (protocole complet v7)** : **RÉUSSI** sur le critère fixé
(6/6, p < 0,05, direction favorable sur les deux bancs, coût ≈ ×1,002, mêmes paramètres).
Réserve honnête : un seul domaine (Wikipédia, 2 bancs), un seul lr, 6 graines, p non
corrigées pour multiplicité (ici 2 tests, le seuil resterait < 0,001 après correction),
et le surcoût en temps mural n'a pas été chronométré isolément (même entraînement,
même nombre de pas ; le terme anti ajoute peu d'ops).

### 7.6 Décision d'intégration restante

Rien n'est intégré dans le défaut v7. À décider par Timothée :
1. adopter ANTI comme terme d'entraînement par défaut du pont v7 (code de perte dans
   `train_v7.py` et le harnais de confirmation), avec λ=0,1 et marge=0,5 si le balayage
   ne montre pas mieux ;
2. définir le protocole de validation avant intégration définitive : autres domaines
   (livres Gutenberg `val.txt`, banc E1 copie/rappel), calibration (entropie), et
   éventuel balayage complémentaire sur 6 graines ;
3. préciser si le `argmax` détaché doit être recalculé par phase (même comportement
   en génération libre : c'est un terme d'entraînement seulement, coût nul à l'inférence).

---

## 8. Balayage λ/marge (3 graines, protocole complet v7) — terminé

Réglage de référence : λ=0,1, marge=0,5 (mesuré sur 6 graines au §7). Balayage une
valeur changée à la fois autour de (0,1 ; 0,5), graines 0,1,2, même protocole complet
v7, même contrôle apparié `v7_ls005_s0..2.json`. Les 4 bras sont **terminés (3/3
graines)** : 12 JSON dans `mesures/v7full_anti_lam*_s{0,1,2}.json` + synthèses.

### 8.1 Tableau par graine (Δ = bras − contrôle ls005)

| bras | graine | Δ `wiki_ext` | Δ `wiki_large` | train (s) | RSS (GiB) |
|---|---:|---:|---:|---:|---:|
| λ=0,05 / m=0,5 | 0 | −0,014319 | −0,011736 | 490,5 | 0,533 |
| | 1 | −0,017710 | −0,015042 | 588,2 | 0,533 |
| | 2 | −0,014549 | −0,010519 | 518,7 | 0,532 |
| λ=0,20 / m=0,5 | 0 | −0,045950 | −0,037089 | 508,3 | 0,528 |
| | 1 | −0,054273 | −0,047150 | 511,0 | 0,536 |
| | 2 | −0,041593 | −0,032139 | 484,5 | 0,532 |
| λ=0,10 / m=0,25 | 0 | −0,026113 | −0,021653 | 477,1 | 0,531 |
| | 1 | −0,031584 | −0,027840 | 475,0 | 0,523 |
| | 2 | −0,026902 | −0,020110 | 476,3 | 0,528 |
| λ=0,10 / m=1,00 | 0 | −0,027113 | −0,022620 | 468,7 | 0,523 |
| | 1 | −0,031357 | −0,027886 | 468,8 | 0,528 |
| | 2 | −0,025718 | −0,019655 | 465,9 | 0,532 |

Rappel λ=0,10 / m=0,50 (sous-ensemble s0–2 du §7) : Δ ext −0,026381 / −0,031181 /
−0,026522 ; Δ large −0,021915 / −0,027576 / −0,020146. Bpc absolus des 4 bras dans
les JSON `mesures/synthese_v7full_anti_lam*_vs_ctrl.json`.

### 8.2 Agrégats appariés (n=3, contrôle ls005)

| bras | banc | Δ moyen | SE | t | p | gagnantes | % rel. |
|---|---|---:|---:|---:|---:|---:|---:|
| λ=0,05 / m=0,5 | `wiki_ext` | −0,015526 | 0,001094 | −14,19 | 0,00493 | 3/3 | −0,474 % |
| | `wiki_large` | −0,012433 | 0,001351 | −9,20 | 0,01161 | 3/3 | −0,408 % |
| λ=0,10 / m=0,5 (s0–2) | `wiki_ext` | −0,028028 | 0,001577 | −17,77 | 0,00315 | 3/3 | −0,856 % |
| | `wiki_large` | −0,023212 | 0,002241 | −10,36 | 0,00919 | 3/3 | −0,762 % |
| **λ=0,20 / m=0,5** | `wiki_ext` | **−0,047272** | 0,003720 | −12,71 | 0,00614 | 3/3 | **−1,443 %** |
| | `wiki_large` | **−0,038793** | 0,004416 | −8,78 | 0,01271 | 3/3 | **−1,273 %** |
| λ=0,10 / m=0,25 | `wiki_ext` | −0,028200 | 0,001707 | −16,52 | 0,00365 | 3/3 | −0,861 % |
| | `wiki_large` | −0,023201 | 0,002362 | −9,82 | 0,01021 | 3/3 | −0,761 % |
| λ=0,10 / m=1,00 | `wiki_ext` | −0,028063 | 0,001696 | −16,55 | 0,00363 | 3/3 | −0,857 % |
| | `wiki_large` | −0,023387 | 0,002407 | −9,72 | 0,01043 | 3/3 | −0,768 % |

Coût : params 642 978 (37 440 pont) et MACs identiques pour tous les bras (même
architecture, même perte seulement ; surcoût ANTI ≈ ×1,002, non profilé). RSS max
0,536 GiB ; entraînement 465,9–588,2 s selon charge machine (phases jointes + gelées).

### 8.3 Verdict du balayage

- **Le meilleur réglage mesuré est λ=0,20, marge=0,5** : −0,047272 ext / −0,038793
  large, 3/3 graines, ~1,7× l'effet de λ=0,1 sur les mêmes graines, stable (s1 est la
  plus forte : −0,0543 ext). λ=0,20 **tient sur les 3 graines**.
- La marge est peu sensible autour de 0,5 : m=0,25 (−0,02820 / −0,02320) et m=1,00
  (−0,02806 / −0,02339) donnent exactement le niveau de m=0,5. Aucun gain à changer
  la marge.
- λ=0,05 est ~45 % plus faible que λ=0,1 : l'effet croît avec λ entre 0,05 et 0,20.
  La tendance n'est pas testée au-delà de 0,20 (non mesuré, pas d'extrapolation).
- Limites : n=3 graines pour chaque bras (p-values Student df=2, non corrigées pour
  multiplicité : 4 bras × 2 bancs = 8 tests) ; un seul domaine (Wikipédia) ; pas de
  mesure au-delà de λ=0,20.

---

## 9. Validation avant intégration — ANTI λ=0,20 / marge=0,5 (terminé, 3 graines)

Réglage testé : λ=0,20 / marge=0,5 (meilleur du §8), graines 0,1,2, contrôle apparié
ls005 (mêmes socles `base_s{seed}.pt`, mêmes lots, mêmes pas, mêmes lr, même lissage
0,05). Harnais `src/eval_extra.py` :
- Gutenberg `val.txt` : toutes les fenêtres (4101), seq 128, batch 32, mêmes fenêtres
  que `evaluate_val_batched` de confirmation-v7 ; bpc non lissé.
- Banc E1 copie (`pulse/tasks.py copy_task`, protocole `experiments/e1_generation.py` de
  socle-e1) : graines tenues à l'écart 9 000 000+i, batch 16, longueur 33, 28 symboles,
  4 lots ; exactitude teacher-forced et en génération libre.
- Calibration sur `wiki_ext` / `wiki_large` : entropie moyenne des logits (nats),
  exactitude top-1, confiance top-1 moyenne, ECE 15 bins.

### 9.1 Contrôles de fidélité

- Contrôle ls005 s0, s1, s2 (état final rejoué depuis le joint) : `wiki_ext` 3,275409 /
  3,306287 / 3,245433 et `wiki_large` 3,034301 / 3,084358 / 3,022488 — **écart 0,0**
  avec `v7_ls005_s0..2.json`.
- ANTI λ=0,20 s0, s1, s2 (phase gelée rejouée depuis les joints) : `wiki_ext` 3,229460 /
  3,252014 / 3,203840 et `wiki_large` 2,997212 / 3,037209 / 2,990350 — **identiques**
  aux JSON du §8.
- Les bpc recalculés par `eval_extra` sur `wiki_ext` / `wiki_large` sont identiques aux
  JSON d'entraînement (écart 0,0).

### 9.2 Tableau par graine (apparié, Δ = ANTI − ctrl ; négatif = ANTI meilleur)

| graine | ctrl val.txt | ANTI val.txt | Δ val | ctrl ent. ext / large | ANTI ent. ext / large | ctrl ECE ext / large | ANTI ECE ext / large | train ctrl / ANTI (s) | RSS ctrl / ANTI (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,916991 | 1,934098 | +0,017107 | 3,9788 / 3,9564 | 4,2579 / 4,2361 | 0,0888 / 0,0743 | 0,0462 / 0,0405 | 561,5 / 508,3 | 0,558 / 0,557 |
| 1 | 1,922079 | 1,937984 | +0,015905 | 3,9573 / 3,9387 | 4,2328 / 4,2157 | 0,0908 / 0,0784 | 0,0437 / 0,0344 | 514,5 / 511,0 | 0,558 / 0,557 |
| 2 | 1,914704 | 1,932257 | +0,017554 | 3,9874 / 3,9765 | 4,2642 / 4,2535 | 0,0838 / 0,0746 | 0,0420 / 0,0357 | 480,9 / 484,5 | 0,557 / 0,557 |

Évaluation `eval_extra` (val.txt + calibration + E1) : 63,5–68,9 s par modèle, RSS max
0,558 GiB. Entraînements ANTI λ=0,20 : 484,5–511,0 s ; contrôle ls005 rejoué :
480,9–561,5 s (dont s0 561,5 s sous charge machine et reprise depuis le joint déjà
sauvé). Garde 5,80 Go jamais déclenchée.

### 9.3 Agrégats appariés (n=3, contrôle ls005)

| test | ctrl moyen | ANTI moyen | Δ moyen | SE | t | p | gagnantes | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Gutenberg `val.txt` bpc | 1,917924 | 1,934780 | **+0,016855** | 0,000492 | +34,23 | 0,00085 | 0/3 | **ÉCHOUE** (ANTI moins bon, +0,88 %) |
| entropie `wiki_ext` (nats) | 3,974500 | 4,251657 | **+0,277157** | 0,001038 | +267,0 | ~1e−5 | 3/3 | réussi pour la calibration (moins surconfiant) |
| ECE `wiki_ext` | 0,087808 | 0,043991 | **−0,043817** | 0,001653 | −26,51 | 0,00142 | 3/3 | **RÉUSSI** (ECE ÷ 2) |
| entropie `wiki_large` (nats) | 3,957194 | 4,235095 | **+0,277901** | 0,000894 | +310,9 | ~1e-5 | 3/3 | réussi pour la calibration |
| ECE `wiki_large` | 0,075757 | 0,036869 | **−0,038888** | 0,002930 | −13,27 | 0,00563 | 3/3 | **RÉUSSI** (ECE ÷ 2) |
| E1 teacher_acc | 0,013346 | 0,012044 | −0,001302 | 0,000861 | −1,51 | 0,2697 | 2/3 | non discriminant |
| E1 free_acc | 0,009115 | 0,009766 | +0,000651 | 0,002542 | +0,26 | 0,8218 | 1/3 | non discriminant |

Sur les trois mêmes graines que la validation, ANTI garde son gain Wikipédia :
`wiki_ext` Δ −0,047272 (p=0,0061) et `wiki_large` Δ −0,038793 (p=0,0127), 3/3 (§8).

### 9.4 Banc E1 copie — détail

| modèle | graine | teacher_acc | free_acc |
|---|---:|---:|---:|
| ctrl ls005 | 0 | 0,0117 | 0,0049 |
| ctrl ls005 | 1 | 0,0166 | 0,0146 |
| ctrl ls005 | 2 | 0,0117 | 0,0078 |
| ANTI λ=0,20 | 0 | 0,0117 | 0,0098 |
| ANTI λ=0,20 | 1 | 0,0137 | 0,0156 |
| ANTI λ=0,20 | 2 | 0,0107 | 0,0039 |

**Verdict E1** : **non discriminant / non informatif**. Les deux modèles sont au
voisinage du hasard (~1 % ; hasard uniforme sur 1024 sorties ≈ 0,1 %, sur 28 symboles
≈ 3,6 %) et l'écart moyen n'est pas significatif (p=0,27 et 0,82). Ce banc de la
socle-e1 sert au modèle jouet entraîné directement sur la copie ; notre modèle de
langue BPE n'est pas entraîné sur cette tâche. Il ne peut pas servir de critère
d'intégration ici. Aucun test de copie/rappel adapté au modèle de langue n'existe dans
le dépôt à ce jour.

### 9.5 Terme d'entraînement seul, coût nul à l'inférence

Vérifié dans le code (`src/models_arch.py`, `src/train_v7full.py`, `src/eval_extra.py`) :
- `anti_loss` n'est appelée que dans la boucle d'entraînement de `train_v7full.py`
  (phases `joint` et `frozen`), jamais dans `forward` ni dans l'évaluation.
- Le `argmax` du jeton faux est calculé sous `torch.no_grad()` sur `logits.detach()` ;
  seul le hinge dépend des logits, avec gradient vers `z_y` et `z_ŷ`. `test_arch.py`
  vérifie la marge nulle quand le bon jeton dépasse et le gradient dans le bon sens.
- À l'inférence, `PulseArch(arm="anti")` a exactement le même `forward` que le contrôle :
  mêmes 642 978 paramètres, mêmes 634 819,5 MACs par jeton, aucun état ni paramètre
  ajouté. `eval_extra` recharge les poids ANTI sans terme anti et retrouve les bpc des
  JSON d'entraînement (écart 0,0) : le terme n'agit pas à l'évaluation.
- Le surcoût d'entraînement (argmax détaché + hinge) reste l'estimation arithmétique
  ≈ +1 100 ops par jeton (≈ ×1,002), non profilée.

### 9.6 Verdict honnête par test

| test | verdict | chiffre clé |
|---|---|---|
| Wikipédia `wiki_ext` / `wiki_large` (6 graines, §7 ; 3 graines λ=0,20, §8) | **RÉUSSI** | −0,047272 / −0,038793 (3/3, p=0,006 / 0,013) ; −0,028060 / −0,024005 (6/6, p<1e−5) pour λ=0,1 |
| Gutenberg `val.txt` (3 graines appariées) | **ÉCHOUE** | +0,016855 bpc (0/3, p=0,00085) : ANTI dégrade de ~0,88 % sur livres |
| Calibration entropie / ECE (3 graines appariées) | **RÉUSSI** | entropie +0,277/+0,278 nats ; ECE 0,088→0,044 (ext) et 0,076→0,037 (large), 3/3 |
| Banc E1 copie (3 graines) | **NON DISCRIMINANT** | ~1 % pour les deux, p=0,27 / 0,82 |
| Terme d'entraînement seul, coût nul à l'inférence | **CONFIRMÉ** | code + écart bpc 0,0 au rechargement ; 0 paramètre, 0 MAC à l'inférence |

**Verdict global de la validation** : **PARTIEL / MITIGÉ**. ANTI λ=0,20 gagne sur le
domaine Wikipédia et améliore la calibration, mais **régresse sur Gutenberg val.txt**
(3/3 graines, significatif) et le banc E1 n'apporte aucune information. Le gain
Wikipédia n'est donc pas universel : il s'accompagne d'une perte sur un autre domaine.

### 9.7 Recommandation pour l'intégration dans le pont v7

- Meilleur réglage mesuré sur Wikipédia : **λ=0,20, marge=0,5** (il tient sur les
  3 graines, ~1,7× λ=0,1). Marge peu sensible (0,25 et 1,0 au niveau de 0,5).
- **Recommandation conditionnelle** : intégrer ANTI λ=0,20 / marge 0,5 comme terme
  d'entraînement du pont v7 **seulement si** Timothée accepte le compromis mesuré :
  −1,44 % / −1,27 % bpc sur Wikipédia, meilleure calibration, mais +0,88 % bpc sur
  Gutenberg. Si Gutenberg est un domaine de référence à ne pas dégrader, **ne pas
  intégrer ANTI en l'état**. λ=0,1 reste le repli conservateur (gain Wikipédia plus
  faible : −0,0280 / −0,0232, ~40 % de moins que λ=0,20) mais son effet sur val.txt
  n'a **pas** été mesuré ici.
- Ce qui reste à décider par Timothée :
  1. Accepter ou non la régression Gutenberg (+0,017 bpc) contre le gain Wikipédia
     (−0,047 bpc) et la meilleure calibration.
  2. Mesurer λ=0,1 sur val.txt (non fait) et/ou tester λ=0,20 sur d'autres domaines
     avant d'intégrer.
  3. Remplacer le banc E1 copie (non discriminant) par un banc de copie/rappel adapté
     au modèle de langue, ou l'abandonner comme critère.
  4. Trancher l'intégration dans le défaut v7 (code de perte dans `train_v7.py` et le
     harnais de confirmation) : rien n'est intégré dans le défaut à ce commit.


---

## 10. Compromis Gutenberg — λ=0,10 sur val.txt et troisième domaine E10 (3 graines)

Suite de la validation (§9) : Timothée veut trancher le compromis Gutenberg avec plus
de mesures. Réglages comparés sur les mêmes graines 0,1,2 et le même contrôle ls005
(`ctrl_val` s0–2) : ANTI λ=0,10 / marge 0,5 (déjà mesuré sur Wikipédia et 6 graines,
§7) et ANTI λ=0,20 / marge 0,5 (§8–§9).

### 10.1 λ=0,10 / marge 0,5 sur Gutenberg `val.txt`

Reprise de la phase gelée depuis les joints déjà sauvés (label `anti_lam010_m050`).
Contrôle de fidélité : `wiki_ext` 3,249028 / 3,275106 / 3,218911 et `wiki_large`
3,012386 / 3,056782 / 3,002342 — **identiques** aux JSON `v7full_anti_s0..2.json`.
Évaluation `eval_extra` : val.txt toutes fenêtres, calibration et E10.

| test (n=3, Δ = ANTI − ctrl) | ctrl moyen | ANTI λ=0,10 moyen | Δ moyen | SE | t | p | gagnantes | % rel. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gutenberg `val.txt` bpc | 1,917924 | 1,922844 | **+0,004919** | 0,000205 | +24,01 | 0,00173 | 0/3 | +0,257 % |
| Gutenberg `val.txt` bpc (ANTI λ=0,20, §9) | 1,917924 | 1,934780 | **+0,016855** | 0,000492 | +34,23 | 0,00085 | 0/3 | +0,879 % |
| entropie `wiki_ext` (nats) | 3,9745 | 4,1218 | +0,1473 | 0,0006 | +252,9 | ~2e−5 | 3/3 | +3,71 % |
| ECE `wiki_ext` | 0,0878 | 0,0603 | −0,0275 | 0,0017 | −16,49 | 0,0037 | 3/3 | — |
| entropie `wiki_large` (nats) | 3,9572 | 4,1049 | +0,1477 | 0,0005 | +283,9 | ~1e−5 | 3/3 | +3,73 % |
| ECE `wiki_large` | 0,0758 | 0,0489 | −0,0269 | 0,0011 | −24,51 | 0,0017 | 3/3 | — |

Détail par graine (`val.txt` ctrl / λ=0,10 / λ=0,20) : s0 1,916991 / 1,922140 /
1,934098 ; s1 1,922079 / 1,926590 / 1,937984 ; s2 1,914704 / 1,919802 / 1,932257.
Entraînement λ=0,10 : 485,7–501,8 s ; évaluation : 62,1–62,8 s ; RSS max 0,557 GiB.

**Verdict Gutenberg** : la régression **n'est pas propre à λ=0,20** ; elle existe aussi
à λ=0,10, significative sur les 3 graines (0/3, p=0,0017), mais **~3,4× plus petite**
(+0,257 % contre +0,879 %). Effet dose-réponse : λ=0,10 est intermédiaire aussi pour la
calibration (entropie +0,147 nats contre +0,277 à λ=0,20 ; ECE 0,060 contre 0,044).
Les gains Wikipédia suivent la même tendance : λ=0,10 −0,0280 / −0,0232 (§7–§8),
λ=0,20 −0,0473 / −0,0388.

### 10.2 Recherche d'un troisième domaine de texte réel dans le dépôt

Candidats examinés (fichiers existants, aucun banc créé) :
- `socle-e1/data/corpus/val.txt` (146 963 caractères, 645 lignes) : **rejeté** — c'est
  un sous-ensemble de `val.txt` Gutenberg (les 584 lignes > 25 caractères y sont
  toutes, préfixe complet présent) ; pas indépendant.
- `sprint-ponts/work/val.txt`, `pulse-essaim-axone-couche/work/data/val.txt`,
  `socle-e1/data/corpus2/val.txt` : même contenu (SHA-256 identique) que le `val.txt`
  Gutenberg déjà utilisé.
- `test_ext_v6_clean.csv` / `test_large_v3_clean.csv` : sous-chaînes de `val.txt`
  (constat déjà documenté par `verification-sprint`), donc non indépendants.
- `e10_test_phrases.csv` : **retenu**. 40 phrases courtes (1 712 caractères, 550 jetons
  BPE, 1 620 caractères évalués), champ `held_out = written for E10; 5-gram clean`.
  SHA-256 `1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30`, identique
  dans `socle-e1`, `assemblage-v7` et copié dans `assets/` (fichier existant du dépôt,
  pas un nouveau banc). Vérifié : 0/40 phrase dans `train.txt` et 0/40 dans `val.txt`.
  Limite : petit banc (550 jetons), donc p-values peu puissantes.

### 10.3 Banc E10 — ANTI λ=0,20 et λ=0,10 contre contrôle ls005 (3 graines)

Évaluation `evaluate_phrases_batched` (batch 16, bpc non lissé), même protocole.

| modèle | graine 0 | graine 1 | graine 2 | moyenne |
|---|---:|---:|---:|---:|
| ctrl ls005 | 2,134294 | 2,129231 | 2,113519 | 2,125681 |
| ANTI λ=0,10 | 2,125981 | 2,121161 | 2,109422 | 2,118855 |
| ANTI λ=0,20 | 2,123228 | 2,120787 | 2,112296 | 2,118770 |

| comparaison | Δ moyen | SE | t | p | gagnantes | % rel. |
|---|---:|---:|---:|---:|---:|---:|
| λ=0,10 − ctrl | **−0,006826** | 0,001367 | −5,00 | 0,0378 | 3/3 | −0,321 % |
| λ=0,20 − ctrl | **−0,006911** | 0,002943 | −2,35 | 0,1433 | 3/3 | −0,325 % |

Δ par graine λ=0,10 : −0,008313 / −0,008069 / −0,004097 ; λ=0,20 : −0,011066 /
−0,008444 / −0,001224. **Verdict E10** : direction **favorable** à ANTI sur ce petit
banc de phrases courtes (3/3 pour les deux λ), pas de régression ; significatif à
λ=0,10 (p=0,038, sans correction), non significatif à λ=0,20 (p=0,14) à cause d'une
variance plus forte entre graines. Banc petit (40 phrases, 550 jetons) : à prendre
comme signal secondaire, pas comme preuve forte.

### 10.4 Verdict honnête par test (nouveaux tests)

| test | verdict | chiffre clé |
|---|---|---|
| λ=0,10 sur Gutenberg `val.txt` (n=3) | **ÉCHOUE** (régression faible) | +0,004919 bpc (0/3, p=0,0017, +0,257 %) |
| λ=0,20 sur Gutenberg `val.txt` (n=3) | **ÉCHOUE** (régression ~3,4× plus forte) | +0,016855 bpc (0/3, p=0,00085, +0,879 %) |
| λ=0,10 calibration (n=3) | **RÉUSSI** (intermédiaire) | entropie +0,147 nats ; ECE 0,088→0,060 (ext), 0,076→0,049 (large) |
| λ=0,20 calibration (n=3) | **RÉUSSI** (le plus fort) | entropie +0,277 nats ; ECE 0,088→0,044 (ext), 0,076→0,037 (large) |
| ANTI λ=0,10 sur E10 (n=3) | **FAVORABLE, faible** | −0,006826 bpc (3/3, p=0,038) |
| ANTI λ=0,20 sur E10 (n=3) | **FAVORABLE, non significatif** | −0,006911 bpc (3/3, p=0,14) |

### 10.5 Recommandation d'intégration révisée

Le compromis est un continuum dose-réponse, pas un choix binaire :
- **λ=0,20** maximise le gain Wikipédia (−1,44 % / −1,27 %) et la calibration, mais
  coûte **+0,88 %** bpc sur Gutenberg `val.txt` (3/3, p<0,001). E10 légèrement meilleur
  (3/3, non significatif).
- **λ=0,10** garde l'essentiel du gain Wikipédia (−0,86 % / −0,76 %, confirmé sur
  6 graines, p<1e−5), améliore la calibration de moitié (ECE 0,088→0,060) et ne coûte
  que **+0,26 %** bpc sur Gutenberg (3/3, p=0,0017), avec E10 meilleur (−0,32 %, 3/3,
  p=0,038).
- **Recommandation** : si Timothée intègre ANTI dans le pont v7, choisir **λ=0,10 /
  marge=0,5**, le compromis mesuré le plus équilibré (perte Gutenberg divisée par ~3,4
  pour ~60 % du gain Wikipédia, validé sur 6 graines). Choisir λ=0,20 seulement si le
  domaine livres est secondaire au profit de Wikipédia et de la calibration. **Ne pas
  intégrer** si la règle est zéro régression statistiquement détectable sur `val.txt` :
  les deux λ en produisent une, significative sur 3 graines.
