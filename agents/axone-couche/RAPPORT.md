# Couche AXONE pour P.U.L.S.E. — rapport

## 0. Résumé honnête

- La couche AXONE (`AxoneBridge`, 15,66 M paramètres matérialisés dont 605 538 de socle) **bat le contrôle socle seul** sur les 4 mesures bpc et sur le top-1 jeton (3/3 graines, SE appariées) : −0,007378 bpc test élargi, −0,006278 test externe, −0,007238 val_full, −0,009283 test40.
- Elle **perd contre la référence v6** (pont MLP dense 384, 37 440 paramètres) : +0,003414 bpc test élargi (0/3 graines, 4,3 SE), +0,003937 test externe (0/3, 9,3 SE), +0,003771 val_full (0/3), +0,008629 test40 (0/3). Le pont dense v6 reste meilleur, plus petit (15,66 M contre 0,64 M de paramètres au total, soit ×24 ; 418× plus petit pour le pont seul) et plus rapide.
- **La perte auxiliaire softmax échantillonnée d'AXONE n'apporte rien ici : elle nuit.** Sans elle, la couche s'améliore de −0,001463 bpc test élargi (3/3, p = 0,0548), −0,003164 test externe (3/3, p = 0,0099), −0,002930 val_full (3/3, p = 0,0083). Sans elle, la couche est statistiquement **à égalité** avec le pont dense v6 sur test élargi (+0,001952, p = 0,2255), test externe (+0,000773, p = 0,4048) et val_full (+0,000841, p = 0,3326), mais reste derrière sur test40 (+0,008924, p = 0,0356) et top-1 test élargi (−0,001114, p = 0,0027).
- Verdict : la couche est un **pont neuronal épars haché** utile face au socle seul, mais elle **ne dépasse pas un MLP dense 384** sur ce banc ; le routage par cosinus/mots-clés est faible (score top moyen 0,153, 71 % de positions incertaines, 28 % de repli généraliste) et la softmax échantillonnée comme perte auxiliaire pénalise. Les détails et limites sont en sections 6–7.

## 1. Étape 0 — dépôt, accès, emplacement

- Aucun clone préexistant de `multi-ai-d-vloppement` ni clé `MULTI_AI_DEPLOY_KEY` / `MULTI_DEPLOY_KEY` ni fichier de clé SSH n'ont été trouvés dans le dossier de travail ou l'environnement.
- Clone HTTPS en lecture seule de `https://github.com/timothedenizart-spec/multi-ai-d-vloppement` dans `pulse-essaim-axone-couche/multi-ai-d-vloppement`, branche locale `freebuff/axone-couche` créée depuis `origin/freebuff/assemblage-v6`.
- Code d'AXONE : archive de l'issue #1 téléchargée dans `/tmp/axone_dl/AXONE` (33 fichiers, sha ok). Les 4 fichiers utiles sont copiés dans `agents/axone-couche/axone_ref/`.
- Corpus et assets : `train.txt` / `val.txt` récupérés depuis `socle-e1:agents/socle-e1/data/corpus2/` dans `pulse-essaim-axone-couche/work/data/` (non commités) ; tokenizer et tests copiés dans `agents/axone-couche/assets/` (déjà suivis ailleurs dans le dépôt).
- Push HTTPS réussi sur la branche `freebuff/axone-couche` (commit initial `c64ac1c`) ; voir section 8.

## 2. Vérification de l'analyse AXONE dans le code

| Affirmation | Vérification dans `axone_ref/` |
|---|---|
| Encodeur 256-D pseudo-aléatoire par hachage, non appris | `model.ts` l. 45 `hashString` (FNV-1a + murmur), l. 60 mulberry32, l. 147–150 `tokenEmbedding` (256 tirages `u1+u2−1`, normalisés), l. 165 `stem`, l. 180–194 `encodeSignal` (poids 0,1/1,0, bigrammes 0,4) |
| 5 familles, 72 experts | `engine.ts` l. 219–236 centroïdes `encodeWeighted` ; export Node (`src/export_axone_spec.mjs` → `assets/axone_spec.json`) : 72 experts = 24 T, 16 R, 12 C, 10 M, 10 V |
| Routage cosinus + mots-clés, voisinage 3–50, généraliste 0,55 | `engine.ts` l. 471 `0.62*cos + 0.38*keywordScore`, l. 634 `0.72*top + 0.28*meanTop3`, l. 667 proximité `0.72` + `0.28` cosinus, l. 775 softmax température 0,07, l. 792–794 repli généraliste T-0001 poids 0,55 ; `engine.ts` l. 572 (unités) |
| Micro-neurones épars capacité 1 M/expert, 4 M principal, seuls les touchés matérialisés | `model.ts` l. 27–28 `EXPERT_MICRO_CAPACITY = 1_000_000`, `MAIN_MICRO_CAPACITY = 4_000_000` ; `activate` crée les neurones à la demande (`model.ts` l. 320–340) |
| `a = tanh(g*x + b)`, gradient à travers tanh sur gain et biais | `model.ts` l. 340 `Math.tanh(neuron[0]*x + neuron[1])`, l. 458–464 `dz = dActivation * (1 - a*a)` puis mise à jour de `neuron[0]`/`neuron[1]`, clamps `g ∈ [0,2;2,5]`, `b ∈ [−1,1]`, synapses `[−6,6]` |
| Softmax échantillonnée (1 cible + 12 négatifs durs + 4 aléatoires) | `model.ts` l. 414–445 : `candidates = {target}`, 12 logits les plus hauts, 4 tirages aléatoires, `-log p(target)` |
| Logits = 0,50 principal + 1,08 experts pondérés | `model.ts` l. 557–564 `MAIN_COEF = 0.5`, `EXPERT_COEF = 1.08` |
| Ordonnanceur par paquets persistants | `schema.ts` (work_units, paquets, `microCapacity` 1 M) ; `engine.ts` l. 859–873 barrière de phase et budget `3 + 17*effectivePower` ms |
| Traits de contexte | `model.ts` l. 265–303 : n = 1..4, sac de 12 pas (poids 0,16), `<reponse>` 1,0 sinon 0,55, suffixe/préfixe |

Portage Python vérifié contre Node 24 (`axone_ref` et `tests/test_axone_ref.py`) : hachage, embeddings et stems identiques ; 72 centroïdes exportés ; test passé :
paramètres ctrl 605 538 / ref_v6 642 978 / axone 15 699 520 ; **delta logits axone − contrôle au pas 0 = 0,0** ; gradients non nuls sur la porte, la table principale, les experts et la tête auxiliaire ; porte déplacée de +0,003 après un pas.

## 3. La nouvelle couche (code dans `src/axone_layer.py`, schéma dans `schema.md`)

- Insertion uniquement dans l'état caché après `emb(x) + base.memory(h)` et avant CTM : `h' = h + gate ⊙ (0.50·Δ_principal + 1.08·Δ_experts)`, `gate = 0^48` à l'initialisation. Aucune modification des logits ni du socle ; `Δ logits = 0.0` vérifié au pas 0.
- Encodeur 256-D AXONE (hachage, stem, poids) non appris ; signal de routage = moyenne causale pondérée des 32 derniers jetons BPE (adaptation : pas de bigrammes, mots-clés approchés par radicaux de jetons car le corpus est en jetons BPE).
- Routeur 72 experts / 5 familles, cosinus + mots-clés (0,62/0,38), familles 0,72 top + 0,28 top3, voisinage top 50, softmax temp 0,07, seuils 0,55/0,1, généraliste T-0001 0,55, repli incertain top-3 en p².
- Table principale éparse : espace d'adressage 4 000 000, traits n-grammes 1..4 (poids 1,15/1,65/2,05/2,35), jeton −2 0,45, saut 0,8, jeton −3 0,25, sac 8 jetons 0,16, suffixe/préfixe 0,2/0,15 ; hachage 64 bits déterministe des ids BPE. Adresses matérialisées par pré-scan des lots d'entraînement : 1 355 125–1 361 193 / 4 000 000 selon la graine.
- Tables experts : capacité 1 000 000 par expert, traits `n1:jeton` (1,15) et `e1:expert×dernier jeton` (0,75) ; 147 202 lignes uniques matérialisées (≤ 2 046 / expert).
- Activation `tanh(g·x + b)`, gradients sur `g,b`, clamps AXONE, AdamW paresseux sur les lignes actives du lot ; sortie 8-D par table puis projection linéaire 8→48.
- Combinaison 0,50 / 1,08 ; tête auxiliaire `Linear(8→1024)` sur `z_comb`, softmax échantillonnée (1 cible + 12 durs + 4 aléatoires), perte `CE_LM + 0,1·aux`.
- Adaptations et non-transfert : l'ordonnanceur par paquets persistants (infra PostgreSQL) n'est pas transposé ; la softmax échantillonnée devient une perte auxiliaire, pas l'objectif principal ; génération heuristique et traits `<reponse>`/condition non repris ; hachage 64 bits des ids BPE au lieu de `hashString` sur chaînes pour la table principale.

## 4. Banc, protocole et sélection

- Socles entraînés ici (2800 pas, 605 538 p, BPE 1024, dim 48, seq 128), graines 0,1,2 :
  - val_full : 1,972234 / 1,973419 / 1,965477 ; test40 : 2,194007 / 2,172685 / 2,189789 ; pic RSS 0,642–0,655 GiB ; 2 483–2 488 s chacun. Conforme aux valeurs publiées (~1,972 val, ~2,194 test40).
- Ordre B identique à `assemblage-v6` : conjoint 600 pas (lots 3601..4200, lr socle 1,5e-3, lr ponts 3e-3) puis ponts seuls 800 pas (lots 2801..3600, socle figé, lr ponts 3e-3), AdamW wd 0,01. Contrôle : socle seul, 600 pas. Référence v6 : pont MLP dense 384 seul (37 440 p, porte vectorielle 0,1), sans spécialiste, sans clé, sans mémoire.
- Mesures : `val_full` (4 101 fenêtres), `val_sub256`, `test40` (40 phrases), test élargi (`test_large_v3.csv`, 275 phrases / 24 827 jetons), test externe v6 reconstruit (`test_ext_v6.csv`, 462 phrases / 40 620 jetons / 115 610 caractères, sha256 `1ee14819…` = attendu). 3 graines minimum. RSS pic par processus (psutil), garde 5,80 Gio jamais approchée.
- **Sélection** : le projet n'a pas de métrique 10 classes applicable à une couche d'état caché ; on rapporte la précision argmax jeton **top-1** (val_full, test40, test élargi, test externe) et les diagnostics de routage (cos_top, base_top, fallback, incertain, experts actifs, familles, entropie) comme critère de sélection.
- Comparaisons appariées par graine : moyenne des deltas ± σ, SE = σ(ddof=1)/√3, t de Student bilatéral (df = 2), p ; seuil de verdict ≥ 2 SE appariées (et 3/3 graines).

## 5. Résultats mesurés (toutes les valeurs sortent des JSON de `mesures/`)

### 5.1 bpc et sélection (moyenne ± σ sur 3 graines)

| Bras | val_full | test40 | test élargi (24 827 tok) | test externe (40 620 tok) | top-1 val | top-1 test élargi | top-1 test externe | top-1 test40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| contrôle socle seul | 1,921774 ± 0,004267 | 2,165541 ± 0,012371 | 1,940689 ± 0,007247 | 1,908649 ± 0,004023 | 0,26400 ± 0,00037 | 0,25582 ± 0,00063 | 0,25642 ± 0,00060 | 0,16061 ± 0,00374 |
| référence v6 (MLP dense 384) | 1,910766 ± 0,003610 | 2,147630 ± 0,010603 | 1,929897 ± 0,005436 | 1,898433 ± 0,003394 | 0,26840 ± 0,00041 | 0,26060 ± 0,00030 | 0,26101 ± 0,00116 | 0,17152 ± 0,00227 |
| **axone** (complète, avec aux) | 1,914537 ± 0,004184 | 2,156259 ± 0,009518 | 1,933311 ± 0,006503 | 1,902370 ± 0,003845 | 0,26681 ± 0,00042 | 0,25887 ± 0,00061 | 0,25949 ± 0,00080 | 0,16788 ± 0,00454 |
| axone_noaux (sans perte auxiliaire) | 1,911606 ± 0,004484 | 2,156554 ± 0,012711 | 1,931848 ± 0,007004 | 1,899207 ± 0,004246 | 0,26796 ± 0,00011 | 0,25949 ± 0,00021 | 0,26061 ± 0,00046 | 0,16848 ± 0,00309 |

Détail par graine (bpc test élargi / test externe) : ctrl 1,935791/1,904363 ; 1,950934/1,914033 ; 1,935341/1,907551 — ref_v6 1,926911/1,895477 ; 1,937525/1,903186 ; 1,925254/1,896637 — axone 1,929275/1,898571 ; 1,942485/1,907639 ; 1,928173/1,900902 — noaux 1,927582/1,894805 ; 1,941723/1,904945 ; 1,926240/1,897870.

### 5.2 Deltas appariés (X − Y ; bpc négatif = X meilleur, top-1 positif = X meilleur)

| Comparaison | test élargi | test externe | val_full | test40 |
|---|---:|---:|---:|---:|
| ref_v6 − ctrl | −0,010792 ± 0,001915 ; SE 0,001354 ; 3/3 ; t=−7,97 ; p=0,0154 | −0,010215 ± 0,000940 ; SE 0,000665 ; 3/3 ; t=−15,36 ; p=0,0042 | −0,011009 ± 0,000834 ; 3/3 ; p=0,0029 | −0,017911 ± 0,002252 ; 3/3 ; p=0,0078 |
| axone − ctrl | −0,007378 ± 0,000803 ; SE 0,000568 ; 3/3 ; t=−13,00 ; p=0,0059 | −0,006278 ± 0,000359 ; SE 0,000254 ; 3/3 ; t=−24,72 ; p=0,0016 | −0,007238 ± 0,000089 ; 3/3 ; p=0,0001 | −0,009283 ± 0,002884 ; 3/3 ; p=0,0450 |
| axone − ref_v6 | +0,003414 ± 0,001117 ; SE 0,000790 ; 0/3 ; t=4,32 ; p=0,0495 | +0,003937 ± 0,000601 ; SE 0,000425 ; 0/3 ; t=9,26 ; p=0,0115 | +0,003771 ± 0,000788 ; 0/3 ; p=0,0212 | +0,008629 ± 0,001941 ; 0/3 ; p=0,0244 |
| noaux − axone | −0,001463 ± 0,000505 ; SE 0,000357 ; 3/3 ; t=−4,09 ; p=0,0548 | −0,003164 ± 0,000448 ; SE 0,000317 ; 3/3 ; t=−9,99 ; p=0,0099 | −0,002930 ± 0,000380 ; 3/3 ; p=0,0083 | +0,000295 ± 0,004334 ; 2/3 ; p=0,9320 |
| noaux − ref_v6 | +0,001952 ± 0,001594 ; SE 0,001127 ; 0/3 ; t=1,73 ; p=0,2255 | +0,000773 ± 0,001044 ; SE 0,000738 ; 1/3 ; t=1,05 ; p=0,4048 | +0,000841 ± 0,000938 ; 0/3 ; p=0,3326 | +0,008924 ± 0,002445 ; 0/3 ; p=0,0356 |
| noaux − ctrl | −0,008840 ± 0,000449 ; 3/3 ; p=0,0013 | −0,009442 ± 0,000256 ; 3/3 ; p=0,0004 | −0,010168 ± 0,000296 ; 3/3 ; p=0,0004 | −0,008987 ± 0,002882 ; 3/3 ; p=0,0478 |

Top-1 (sélection) : axone − ctrl = +0,002808 val (3/3, p=0,0116), +0,003048 test élargi (3/3, p=0,000019), +0,003069 test externe (3/3, p=0,0024), +0,007273 test40 (3/3, p=0,147) ; axone − ref_v6 = −0,001593 val (0/3, p=0,0174), −0,001732 test élargi (0/3, p=0,0507), −0,001526 test externe (0/3, p=0,0902), −0,003636 test40 (p=0,529) ; noaux − axone = +0,001149 val (3/3, p=0,0364), +0,000618 test élargi (2/3, p=0,271), +0,001124 test externe (3/3, p=0,0481) ; noaux − ref_v6 = −0,000444 val (p=0,177), −0,001114 test élargi (0/3, p=0,0027), −0,000402 test externe (p=0,539).

### 5.3 Paramètres, pic RSS, temps

| Bras | Paramètres | Détail | Pic RSS (GiB, 3 graines) | Temps total (s) dont éval | Eval (s) |
|---|---:|---|---:|---:|---:|
| ctrl | 605 538 | socle seul | 1,074 (1,055–1,085) | 971,4 | 190,9 |
| ref_v6 | 642 978 | socle 605 538 + pont dense 37 440 | 1,198 (1,180–1,217) | 1 553,4 | 181,3 |
| axone | 15 660 403 (moy.) | socle 605 538 + dense 10 032 + épars matérialisé 15 023 270–15 083 950 (moy. 15 044 833) ; lignes principales 1 355 125–1 361 193 / 4 M ; 147 202 lignes experts | 1,256 (1,174–1,309) ; max processus 1,325 | 2 344,3 (2 337–2 358) | 299,8 |
| axone_noaux | 15 651 187 (moy.) | socle 605 538 + dense 816 + épars 15 023 270–15 083 950 ; mêmes lignes | 1,171 (1,103–1,218) | 2 264,1 (2 251–2 275) | 328,7 |

Tous les pics RSS sont très en dessous de la garde 5,80 GiB par processus. Les temps incluent la contention CPU mesurée (plusieurs tâches Python partageaient les 8 cœurs logiques de la machine, en particulier au démarrage des bras) : ils ne sont pas des temps isolés.

### 5.4 Diagnostics de routage (moyenne 3 graines, 8 lots de val ; `axone`)

- `cos_top` 0,1532 ± 0,0014 ; `base_top` 0,1061 ± 0,0008 : le meilleur score est faible.
- `fallback_rate` 0,278 ± 0,023 (repli généraliste) ; `uncertain_rate` 0,711 ± 0,022 ; `n_active_experts` 1,005 ± 0,001 (un seul expert par position dans presque tous les cas).
- 72/72 experts utilisés en top-1 ; entropie moyenne du top-1 3,451 ± 0,055 (proche du log 72 = 4,277, donc routage peu sélectif).
- Part des familles (T, R, C, M, V) : 0,357 / 0,214 / 0,176 / 0,145 / 0,108 ; le généraliste T-0001 pèse environ un tiers.
- Porte : `gate_abs_mean` 0,1413, `gate_norm` 1,039, 48/48 composantes non nulles ; lignes experts touchées 124 599–125 010 / 147 202 ; norme moyennes des vecteurs de sortie : principal ~411, experts ~231.
- `axone_noaux` a exactement les mêmes statistiques de routage (routeur fixe non appris) ; la porte est un peu plus petite (`gate_abs_mean` 0,1234, `gate_norm` 0,893).

## 6. Ce qui gagne, ce qui perd, ce qui n'apporte rien, ce qui ne transfère pas

- **Gagne** : la couche complète AXONE contre le contrôle socle seul, partout en bpc (4,3 à 25 SE appariées, 3/3 graines) et en top-1 (3/3 en val, test élargi, test externe). La version sans perte auxiliaire (`axone_noaux`) gagne encore plus fort contre le contrôle : −0,008840 / −0,009442 / −0,010168 / −0,008987 bpc.
- **Perd** : contre la référence v6, un MLP dense 384 de 37 440 paramètres, la couche AXONE complète perd sur les 4 bpc (+0,0034 à +0,0086, 0/3 graines, 4,3 à 9,3 SE) et sur le top-1 (0/3). Même sans perte auxiliaire, elle ne dépasse pas le MLP dense : égalité statistique sur test élargi/externe/val_full, mais test40 et top-1 test élargi en retrait.
- **N'apporte rien (voire nuit)** : la softmax échantillonnée AXONE utilisée comme perte auxiliaire (`CE_LM + 0,1·aux`) **dégrade** les bpc par rapport à la même couche sans elle (−0,0015 à −0,0032 bpc pour `noaux`, 3/3, p jusqu'à 0,0099 ; top-1 externe +0,0011, p=0,048). Le routage cosinus/mots-clés est peu sélectif (71 % de positions incertaines, 28 % de repli, un seul expert actif, top score 0,15) ; l'ablation `axone_noroute` (sans routeur, généraliste seul) n'a pas été menée à terme (arrêtée pour préserver la RAM, 1,24 GB disponible) : on ne peut pas chiffrer isolément l'apport du routeur. Les n-grammes épars hachés (n1..n4) transfèrent un gain réel mais coûteux en paramètres (×26) et en temps (×1,5 par rapport au MLP dense).
- **Ne transfère pas tel quel** : l'ordonnanceur par paquets persistants (unités de travail, paquets PostgreSQL, budget `3 + 17·puissance` ms, barrière de phase) — infra d'application, sans équivalent dans le banc local ; la softmax échantillonnée comme objectif principal (remplacée par une perte auxiliaire, qui nuit) ; la génération heuristique (pénalités de répétition, noyau, fréquence) ; les traits `<reponse>`/condition ; les noms de mots-clés par mots (approximés par radicaux de jetons BPE) ; les capacités exactes 4 M/1 M (l'espace d'adressage est conservé, mais seules les adresses touchées sont matérialisées). Le corpus PULSE (1,4 M jetons) est petit devant 15 M paramètres épars : la variance entre graines est élevée (axone test élargi σ 0,0065 ; graine 1 : 1,942485 contre 1,929275 pour la graine 0).

## 7. Limites

- 3 graines seulement (seuil demandé ≥ 2 SE appariées ; les p-values à df=2 sont fragiles, ex. axone−ref_v6 test élargi p=0,0495 et noaux−axone test élargi p=0,0548).
- `test40` = 40 phrases, variance élevée (±0,010–0,013 bpc).
- Ablations `axone_noroute`, `axone_noexp`, `axone_nomain`, `axone_ng2` codées mais non exécutées (contrainte mémoire/CPU) : la contribution isolée de la table principale, des experts et du routeur n'est pas chiffrée ici.
- Temps et évaluation mesurés sous charge CPU partagée ; le pic RSS est fiable, les durées sont majorées.
- Le top-1 jeton est un proxy de sélection ; la métrique 10 classes du projet ne s'applique pas à cette couche.
- Le push HTTPS peut échouer faute d'authentification dans l'environnement ; voir section 8.

## 8. Fichiers, reproductibilité, push

- Code : `agents/axone-couche/src/` (`axone_layer.py`, `models.py`, `train_arms.py`, `base_train_local.py`, `common.py`, `axone_hash.py`, `export_axone_spec.mjs`, `build_axone_cache.py`, `axone_prescan.py`, `build_data.py`, `aggregate.py`), test `tests/test_axone_ref.py`, référence `axone_ref/`, vendored socle `vendor/socle_e1/pulse/` + `vendor/titans_memory.py`, schéma `schema.md`, assets `assets/`.
- Mesures : `agents/axone-couche/mesures/arm_{ctrl,ref_v6,axone,axone_noaux}_s{0,1,2}.json`, `resume_axone.json`, `test_ext_stats.json`.
- Données lourdes non commitées : `pulse-essaim-axone-couche/work/` (corpus train/val, `e10_tok.pt`, checkpoints `base/base_s{0,1,2}.pt`, `full/`, caches, logs).
- Commandes :
  - socles : `python src/base_train_local.py --seed S --threads 1` (S = 0,1,2) ;
  - bras : `python src/train_arms.py --arm ARM --seed S --skip-existing` (ARM = ctrl, ref_v6, axone, axone_noaux) ;
  - agrégats : `python src/aggregate.py` ;
  - test AXONE : `python tests/test_axone_ref.py` ;
  - données : `python src/build_data.py`, `python src/build_axone_cache.py`, `python src/axone_prescan.py --seeds 0,1,2 --max-ngram 4`.
- Push : `GIT_TERMINAL_PROMPT=0 GIT_ASKPASS=echo git push https://github.com/timothedenizart-spec/multi-ai-d-vloppement.git HEAD:refs/heads/freebuff/axone-couche` → **réussi** (`* [new branch] HEAD -> freebuff/axone-couche`, exit 0). Les poids et le corpus brut restent locaux dans `pulse-essaim-axone-couche/work/` (non commités, `.gitignore` couvre `__pycache__`, `*.pyc`, `work/`, `*.pt`).
