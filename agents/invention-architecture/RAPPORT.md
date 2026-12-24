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

## 7. Protocole complet v7 — confirmation ANTI sur 6 graines (en cours)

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

### 7.2 État mesuré au moment de ce commit (graines non finies signalées)

| graine | contrôle `wiki_ext` | ANTI `wiki_ext` | Δ | contrôle `wiki_large` | ANTI `wiki_large` | Δ | état |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 3,275409 | 3,249028 | −0,026381 | 3,034301 | 3,012386 | −0,021915 | **terminé** |
| 1 | 3,306287 | — | — | 3,084358 | — | — | phase jointe terminée ; phase gelée **non finie** (attente processus externe) |
| 2 | 3,245433 | — | — | 3,022488 | — | — | non lancé |
| 3 | 3,323498 | — | — | 3,090173 | — | — | non lancé |
| 4 | 3,264474 | — | — | 3,039357 | — | — | non lancé |
| 5 | 3,237851 | — | — | 3,008406 | — | — | non lancé |

Coût mesuré graine 0 : entraînement 524,2 s (phases jointes 306,6 s + gelée 212,9 s),
RSS max 0,519 GiB, `wall_guard_ok_300s` non applicable aux phases séparées (joint 306,6 s
> 300 s sous charge machine partagée). Temps du contrôle `v7_ls005` : 489,1–520,7 s par
run (machine partagée, 2 processus en parallèle dans `confirmation-v7`).

**Ce n'est pas un verdict final.** L'agrégation sur 6 graines, la condition de poursuite
et le balayage éventuel seront ajoutés dans une mise à jour de cette section.
