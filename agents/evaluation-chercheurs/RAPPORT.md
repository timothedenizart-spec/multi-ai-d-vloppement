# Évaluation des propositions de couches — grille, références et protocole

- Date : 21 décembre 2026.
- Branche : `freebuff/evaluation-chercheurs` (créée depuis `freebuff/assemblage-v7-propre`, `0b6a833`).
- Dossier : `agents/evaluation-chercheurs/`.
- Statut : **grille prête ; §8 sprint reconnaissance ; §9 veille couches expérimentales (1re proposition) ; §10 veille couches de raisonnement (2e proposition) ; classement global et tests prioritaires au §10.4**.
- Aucun entraînement ni calcul lourd lancé pour ce rapport ; la tranche lourde en cours sur le PC n'a pas été touchée.

Ce rapport fixe la grille, les chiffres de référence et le protocole minimal de test.
Il ne juge aucune idée avant de l'avoir reçue. Tous les chiffres cités ont une source
dans le dépôt (branche + commit + fichier), listée au §6. Les estimations sont marquées
comme telles.

---

## 0. Le contrat de lecture (à appliquer à chaque proposition)

1. **Un gain n'existe que contre un contrôle apparié à budget égal** : mêmes graines, mêmes lots,
   même lr, même nombre de pas, mêmes bancs. Le contrôle est le bras de référence sans la couche
   (`d_mlp384`, 642 978 p), pas le socle Nu.
2. **Banc propre uniquement pour un verdict** : banc large propre (116 phrases / 4 207 jetons)
   et banc externe propre (232 phrases / 10 818 jetons), plus `val_full`. L'ancien banc (`test_large_v3`,
   `test_ext_v6`) a une fuite train→test connue (79,8 % et 73,0 % des phrases partagent un 8-gramme
   de jetons avec `train.txt`) : il reste un indicateur secondaire, jamais la preuve.
3. **Toute fuite non causale invalide la mesure** : un token futur ne doit jamais modifier un logit
   passé (`x[t+1]` perturbé ⇒ aucun changement des logits à `t`). Le précédent SG-JEPA a montré un
   faux gain de −0,07/−0,13 bpc qui est devenu +0,27/+0,31 bpc après correction causale.
4. **Bit-exact d'abord** : porte à 0 ⇒ logits identiques au bit près (`torch.equal`, écart max 0,0),
   1 thread, reproductible. 4 threads cassent le bit-exact (SHA différents).
5. **Pas de preuve par un test de 5 minutes** : le protocole ≤ 5 min (§3) est un filtre technique et
   de signal, pas un verdict d'intelligence. Un verdict exige le test complet (§3.6).
6. **Rien n'est adopté sans coût mesuré** : multiplicateur de temps par pas, pic RSS, nombre de
   paramètres exact, temps du test complet. Une idée qui coûte ×1,5 pour +0,002 bpc est un échec
   économique même si le signe est bon.

---

## 1. Références mesurées (ce contre quoi on juge)

### 1.1 Modèle, bancs et meilleur résultat actuel

| Élément | Valeur mesurée | Source |
|---|---:|---|
| Socle P.U.L.S.E. | 605 538 p ; `val_full` **1,972247** bpc ; test **2,193953** bpc (2 800 pas, BPE 1024, d=48, seq 128) | `freebuff/socle-e1` @ `5278dd3`, `agents/socle-e1/RAPPORT.md` |
| Banc propre v2 | large : 116 phrases / 4 207 jetons ; externe : 232 phrases / 10 818 jetons ; règle 8-grammes BPE | `freebuff/verif-v2` @ `c14a11a`, `agents/verif-v2/RAPPORT.md` |
| Fuite de l'ancien banc | 149/275 phrases (79,8 % des jetons) côté large, 228/462 (73,0 %) côté externe partagent un 8-gramme avec `train.txt` | `verif-v2` @ `c14a11a` |
| Contrôle `ctrl` (10 graines) | 605 538 p ; propre large **1,863342 ± 0,009831** ; propre externe **2,022036 ± 0,007364** | `freebuff/assemblage-v7-propre` @ `0b6a833`, §3 |
| Référence `d_mlp384` (10 graines) | 642 978 p (+37 440) ; propre large **1,852594 ± 0,009643** ; propre externe **2,011061 ± 0,007159** | `v7-propre` @ `0b6a833`, §3 |
| Gain de `d_mlp384 − ctrl` | propre large **−0,010748** bpc (SE 0,000672 ; 10/10 ; t = −15,99 ; p = 6,5e-8) ; propre externe **−0,010975** (SE 0,000409 ; 10/10 ; p = 6,7e-10) | `v7-propre` @ `0b6a833` |
| Même gain, `val_full` | −0,011318 bpc (SE 0,000255 ; 10/10 ; p = 7,4e-12) | `freebuff/assemblage-v7` @ `1a21ede` |
| Protocole de référence | ordre B : 600 pas conjoints (lots 3601..4200, lr socle 1,5e-3, lr ponts 3e-3) puis 800 pas ponts seuls (lots 2801..3600, socle figé, lr ponts 3e-3) ; AdamW wd 0,01, clip 1,0 | `v7` @ `1a21ede` |
| Formule d'un pont MLP 48→h→48 | LayerNorm 48 (96) + 48h+h + 48h+48 + porte vectorielle 48 = **97h + 192** p (h=192 → 18 816 ; h=384 → 37 440, vérifié) | calcul sur `v7-propre` / `v5` @ `a0627c6` |
| Prolongation gelée | `d_mlp384` 800 → 3 200 pas : −0,007664 bpc large (3/3, p = 0,010) ; 800 → 4 000 : −0,008643 (3/3, p = 0,048) ; 4 000 − 3 200 : −0,000979 large (2/3, p = 0,505), −0,001255 externe (3/3, p = 0,0057) | `v7-propre` @ `0b6a833`, §5 |
| Largeur 512 vs 384 | −0,000698 large (3/3, p = 0,281) ; −0,000287 externe (3/3, p = 0,145) : non significatif | `v7-propre` @ `0b6a833`, §6 |

**Lecture dure** : le meilleur ajout du projet à ce jour (`d_mlp384`, +37 440 p) vaut
**≈ −0,0107 bpc** sur le banc propre, après 1 400 pas de protocole B. C'est l'étalon.
Une nouvelle couche qui promet « +2 points » ou « ×2 » sans mécanisme mesurable sur ce banc
est traitée comme un signal d'alerte, pas comme une bonne nouvelle.

### 1.2 Coût de calcul, mémoire, machine

| Élément | Valeur mesurée | Source |
|---|---:|---|
| Machine | Windows, **4 cœurs physiques / 8 logiques**, **17,12 Go de RAM**, sans GPU | `freebuff/moteur-ram` @ `4548dec`, §2 |
| Garde mémoire | formule dynamique `min(RAM totale − 3,0 Go, RAM disponible − 1,5 Go, 12,0 Go)` ; mesurée **7,85–8,30 Go** ; plancher 0,512 Go | `moteur-ram` @ `4548dec` |
| Un seul calcul lourd à la fois | règle du projet ; **1 thread par calcul** ; 4 threads = SHA différents (bit-exact cassé) | `moteur-ram` @ `4548dec`, §7.6 |
| Coût par pas, modèle complet actuel (1,19 M p : socle + pont v6 + reco + JEPA) | **0,8356 s/pas** avant optimisations ; **0,7656 s/pas** (tranche 1) ; **0,5755 s/pas** (tranche 2, 40 000 pas) ; 1 thread, lot 8 × 128 | `freebuff/systeme-deux-phases` @ `9bfb92c`, évaluations étapes 4 et 5 |
| Optimisations bit-exactes `delta-ctm + gru-fusion + stats` | 0,7310 → **0,5555 s/pas** (−24,0 %, ×1,32) ; 1 401 → 1 844 jetons/s ; pic RSS ~470 Mo sur le modèle de test | `moteur-ram` @ `4548dec`, §7.5 |
| Accélérateur bit-exact | ×1,18–1,25 sur la boucle, ×1,07 sur l'évaluation complète (4 085 fenêtres : 49,66 s → 46,51 s) | `freebuff/accelerateur-integration` @ `30bb6c2`, §3 |
| Évaluation `val_full` (4 085 fenêtres) | ~50–136 s selon version et charge (évaluer les propositions sur ce banc coûte du temps) | `accelerateur-integration` @ `30bb6c2` ; `accelerateur-paquets` @ `c29b621` |
| Temps d'un run v7 (1400 pas + évals finales, machine partagée) | `ctrl` (600 pas) : 538,3 s ; `d_mlp384` (1400 pas) : 824,1 s ; prolongation 3 200 pas : 1 994,2 s | `v7` @ `1a21ede`, protocole |
| Pic RSS observé | run lourd actuel : **1 089,5 Mo** ; v7 : 1,200 GiB max ; AXONE : 1,325 GiB max | `systeme-deux-phases` @ `9bfb92c` ; `v7` @ `1a21ede` ; `axone-couche` @ `ce25a71` |

**Conséquence pour la grille** : tout ajout doit être chiffré en **s/pas** et en **pic RSS**,
mesurés sur 3 lots réels, avant de parler de gain. Le budget d'une proposition se juge avec
`0,5755 s/pas` comme référence actuelle (projection) et la garde réelle de la machine.

### 1.3 Ce qui a déjà échoué ou a été écarté (à ne pas refaire sans élément neuf)

| Piste | Résultat mesuré | Source |
|---|---|---|
| SG-JEPA / GRU intra-mot | Gain publié −0,0696 large / −0,1330 externe **invalide** : pooling non causal (le mot voit ses tokens futurs). Avec pooling causal : **+0,2747 ± 0,0120** large et **+0,3115 ± 0,0176** externe contre `ctrl` (3/3), soit bien pire. Verdict réel : **échoue** | `freebuff/sg-jepa-verif` @ `49d8c0b` |
| Module clé + perte `CE_key` | Module clé seul : neutre (`k_noce − d_mlp384` = −0,000034 large, p = 0,952 ; +0,000051 externe, p = 0,573). Perte `CE_key` : **coûte** +0,003425 large (0/3, p = 0,0042) et +0,002066 (0/3, p = 0,0094) | `v7-propre` @ `0b6a833`, §4 |
| Mémoire Titans | Neutre : `d_nomem − d` = +0,000144 (SE 0,000164 ; 1/3 ; p = 0,47) ; `d_mlp − d_nokey` = +0,000236 (p = 0,598). Aucune mémoire n'a produit de gain bpc confirmé | `freebuff/assemblage-v6` @ `6259629` ; `verif-v2` @ `c14a11a` |
| Tête spécialiste / routeur 350 couches | Contribution apprise ON−OFF ≈ **−0,000003 bpc** (test élargi) ; 1,44 M p et 2,9 Go de banque pour zéro bpc ; supprimée en v5 | `freebuff/assemblage-v4` @ `f411df5` ; `v5` @ `a0627c6` |
| Raffineur de profondeur (E1/E4) | Meilleur gain à l'inférence **+1,6 point** pour une cible de +5 ; boucle retirée du design (`n_steps=1`) | `socle-e1` @ `5278dd3` |
| Objectif multi-token E17 | **0/200** suite exacte en teacher forcing ; rejeté | `socle-e1` @ `5278dd3` |
| Fenêtre 128 → 256 | −0,043 bpc test mais −0,5 point top-1 et **2,76× le temps** ; 512 non mesurable (>60 s/pas) ; rejeté | `socle-e1` @ `5278dd3` |
| Descente des pas du GRU | Signalée comme déjà échouée dans le brief ; aucun `RAPPORT.md` dédié retrouvé dans les branches relues. À traiter comme non retenue, sans chiffre inventé | brief utilisateur ; absence vérifiée dans les RAPPORT relus |

### 1.4 État des autres couches (pour ne pas juger dans le vide)

| Couche | Ce qui est réellement mesuré | Ce qu'on en retient | Source |
|---|---|---|---|
| AXONE (`AxoneBridge`) | 15 660 403 p au total (dont ~15,04 M épars matérialisés ; la variante sans experts = 14 227 500 p) ; contre `ctrl` : −0,007378 ext (3/3, p = 0,0059) ; contre `ref_v6` (`d_mlp384`) : **+0,003414 ext** (0/3, p = 0,0495), +0,003937 externe, +0,003771 `val_full` ; perte softmax échantillonnée **nuit** (−0,0015 à −0,0032 bpc) ; temps 2 344 s contre 1 553 s (×1,51) ; RSS 1,256–1,325 GiB | Un pont épars coûteux **ne bat pas** un MLP dense 384 de 37 440 p. Le chiffre « AXONE 14,2 M » du brief correspond à la variante sans experts ; la couche complète matérielise 15,66 M p au total. Le routage cosinus/mots-clés est faible (score top 0,153 ; 71 % de positions incertaines ; 28 % de repli) | `freebuff/axone-couche` @ `ce25a71` + §7bis local (RAPPORT modifié non commité ; mesures `arm_axone_*.json`) |
| Wikipedia à la demande | 24/24 questions terminées après correction ; 5 pages × 200 époques par question (438–814 s par question) ; `val_full` moyen 1,9095 → 1,9118 (+0,0023) et `test_ext` 1,8955 → 1,8994 (+0,0039) sur l'ancien banc ; rétention dégradée sur q002–q005 ; réponses générées toujours fausses ; rollback bit-exact OK | Mécanique OK, **pas de gain d'intelligence** ; la couche apprend les pages (perte page ↓) mais n'améliore pas les réponses et coûte 7–14 min par question | `freebuff/wiki-couches` @ `f264b1e` |
| Reconnaissance (clé symbole+chiffre) | Prototype **jouet** 64 neurones : clé seule 0,816 contre routeur 0,361 (3 graines), 0,669/0,265 sur banc dur ; 201 s pour tout le sprint ; **aucun chiffre sur le vrai P.U.L.S.E.**. Sur le vrai P.U.L.S.E., le pont clé était neutre et sa perte `CE_key` coûtait ≈ 0,0022–0,0036 bpc | Signal de routage prometteur **en jouet seulement** ; pas une couche d'intelligence prouvée. Toute proposition « reconnaissance » doit être testée sur P.U.L.S.E. et comparée à `d_mlp384` | `freebuff/sprint-reconnaissance` @ `6dfa134` ; `v7-propre` @ `0b6a833` |
| Règles / réponses prédéfinies AXONE | Banque 305 leçons (289 train / 16 test) ; distillation texte : NLL test −0,858 (3 graines) ; like/dislike/correction : signe correct 16/16 sur 3 graines ; vérification : 16/16 erreurs détectées mais **16/16 réponses générées étaient fausses** (aucune fausse alarme mesurable) ; aucun passage sur banc propre | Code + tests OK, effets locaux réels, **aucune mesure d'intelligence sur le banc principal** ; la banque est trop petite (16 leçons test) pour un verdict | `freebuff/axone-boucle` / `axone-boucle-mesures` @ `aae30dd`, §6 |

---

## 2. Grille d'évaluation (9 critères)

Chaque proposition reçoit les 9 notes ci-dessous, avec la preuve ou le calcul qui la justifie.
Une note sans source ni commande exécutée vaut **0** (refus de notation).

### 2.1 Les critères

| # | Critère | Échelle | Ce qu'on mesure / exige |
|---:|---|---|---|
| 1 | **G — gain d'intelligence attendu** | 1 à 5 | 5 = ≥ 0,02 bpc sur banc propre **ou** nouvelle capacité validée (> +5 pts sur une tâche avec hasard) ; 4 = 0,005–0,02 bpc (ordre de `d_mlp384` = 0,0107 → 4) ; 3 = 0,001–0,005 bpc ; 2 = < 0,001 bpc ou seulement proxy/jouet ; 1 = mécanisme non crédible ou déjà échoué. Un gain « sur la perte d'entraînement » sans transfert au banc vaut 2 au mieux. |
| 2 | **C — coût par pas** | 1 à 5 | Multiplicateur mesuré sur 3 lots réels (ou formule explicite si non mesuré, marquée estimation) : 1 = ≤ ×1,10 ; 2 = ×1,10–1,30 ; 3 = ×1,30–1,60 ; 4 = ×1,60–2,50 ; 5 = > ×2,50. Références : AXONE ×1,51 (classe 3/4), MLP 384 +37 440 p. Un ajout de type MLP 48→h→48 coûte au minimum `97h + 192` p. |
| 3 | **M — mémoire estimée** | 1 à 5 | En pic RSS total, avec la formule 16 o/paramètre en entraînement (poids + gradient + 2 moments Adam) + activations + tables matérialisées : 1 = total ≤ 1,0 GiB ; 2 = ≤ 1,5 GiB ; 3 = 1,5–4 GiB ; 4 = 4–7 GiB (frôle la garde) ; 5 = > 7 GiB ou garde dynamique dépassée. Référence : run actuel 1,09 Go ; AXONE 1,33 GiB ; garde 7,85–8,30 Go. |
| 4 | **F — faisabilité sur ce PC sans GPU** | 1 à 5 | 1 = 1 thread, C ≤ 2, M ≤ 2, test complet (3 graines) < 2 h ; 2 = C ≤ 3, M ≤ 3, test complet 2–12 h ; 3 = C = 3/4 ou M = 3, marginal mais possible ; 4 = C = 4/5 ou M = 4 ou CUDA requis ; 5 = impossible sur ce matériel. |
| 5 | **B — compatibilité bit-exact et architecture** | PASS / WARN / FAIL | PASS = porte à 0 ⇒ logits identiques au bit (`torch.equal`, écart 0,0), 1 thread déterministe, injection résiduelle dans l'état caché après `emb + memory` et avant CTM (ou point justifié), aucune modification des logits, **causalité vérifiée** (perturber `x[t+1]` ne change aucun logit à `t`), désactivable, rollback bit-exact. WARN = compatible en principe mais nouveau noyau/op à prouver bit-exact. FAIL = non déterministe, multi-thread, pooling futur, changement d'ordre des opérations existantes, casse du rollback ou du banc. **FAIL = rejet immédiat**, sauf nouvelle formulation causale prouvée. |
| 6 | **I — difficulté d'intégration** | 1 à 5 | 1 = un module + une porte + un drapeau, < 1 jour ; 2 = touche modèle + boucle d'entraînement + tests, 1–2 jours ; 3 = touche tokenizer/données/évaluation ou plusieurs modules ; 4 = nouveau pipeline de données/enseignant ; 5 = réécriture recherche. |
| 7 | **R — risque de faux espoir** | 1 à 5 | 1 = très faible (mécanisme déjà vérifié sur ce banc, seuils pré-enregistrés) ; 2 = faible ; 3 = moyen ; 4 = élevé (proxy/jouet, n ≤ 3, non testé sur PULSE, proche d'un échec connu) ; 5 = très élevé (déjà échoué sous une autre forme sans élément neuf, ou mesure non causale). **R = 5 ⇒ rejet.** R ≥ 4 exige un élément vraiment neuf et S ≥ 2. |
| 8 | **S — qualité des sources** | 0 à 3 | 3 = article évalué par les pairs **ou** arXiv + code officiel + réplication indépendante ; 2 = arXiv/préprint + code officiel ; 1 = article seul **ou** code seul ; 0 = blog, affirmation sans lien, lien mort. **S = 0 ⇒ rejet** (aucun calcul dépensé). Chaque source doit être un lien vérifiable (arXiv/DOI/GitHub) et la phrase précise qui porte l'idée. |
| 9 | **Manque pour trancher** | Complet / Partiel / Insuffisant | Checklist §2.4. « Insuffisant » = la proposition retourne chez le chercheur **sans calcul** ; on ne devine pas à sa place. |

### 2.2 Portes dures (élimination avant tout calcul)

Une proposition est **rejetée sans test** si au moins un point est vrai :

- source absente ou non vérifiable (S = 0) ;
- B = FAIL (non causal, non déterministe, casse le bit-exact ou le banc) ;
- F ≥ 4 (pas faisable sur ce PC sans GPU dans un temps raisonnable) ;
- R = 5, ou R ≥ 4 sans élément neuf par rapport aux échecs du §1.3 ;
- G ≤ 2 sans mesure cible crédible (une simple baisse de perte d'entraînement n'est pas une mesure cible) ;
- checklist « Manque » = Insuffisant ;
- C = 5 (> ×2,50) sans preuve exceptionnelle (G = 5 et S ≥ 2).

### 2.3 Score de priorité et verdict

Pour classer les propositions qui passent les portes dures :

> **Priorité P = G / C** (gain attendu divisé par le classe de coût).
> Départage : R plus bas, puis S plus haut, puis I plus bas, puis M plus bas.

Verdicts :
- **Tester en priorité** : portes dures OK, checklist ≥ 10/12, S ≥ 2, P ≥ 2,0 (ex. G=4/C=2, G=3/C=1,
  G=5/C=2). On en recommande **au maximum 2 ou 3** par tour, avec le test exact (pré-filtre puis
  test complet).
- **À clarifier** : portes dures OK mais checklist Partiel/Insuffisant ou chiffres non fournis.
  Aucun calcul tant que le chercheur n'a pas répondu.
- **Rejeter** : porte dure franchie, ou G ≤ 2 sans preuve, ou rapport gain/coût < 1.

### 2.4 Ce qu'une proposition doit fournir (checklist 12 points)

1. **Source(s) vérifiable(s)** : arXiv/DOI + dépôt de code, et la phrase exacte qui décrit le mécanisme.
2. **Équation exacte** de la couche (entrées, sorties, portes, initialisation, normalisation).
3. **Point d'insertion exact** dans P.U.L.S.E. (après `emb + memory`, avant CTM, etc.) et preuve que
   les logits ne sont pas modifiés en dehors de la sortie du modèle.
4. **Comptage exact des paramètres** (`sum(p.numel())`) et formule en fonction de `d=48`.
5. **Coût par pas** : MACs ajoutés ou mesure sur 3 lots réels (médiane de 8 pas) ; multiplicateur vs
   `d_mlp384` ; le budget de 5 min doit être respecté.
6. **Mémoire** : pic RSS estimé et mesure après 1 pas ; tables éparses matérialisées comptées.
7. **Porte à zéro** : preuve que l'écart max des logits à l'init est 0,0 (`torch.equal`).
8. **Preuve de causalité** : test de perturbation d'un token futur (comme SG-JEPA) prévu ou exécuté.
9. **Déterminisme / bit-exact** : 1 thread, aucun dropout/aléatoire non seedé ; impact sur les
   accélérateurs (`delta-ctm`, `gru-fusion`, `stats`, `paquets`) explicité.
10. **Prédiction d'effet** : taille d'effet attendue en bpc (ou en points de tâche), seuil de réussite
    et de rejet **pré-enregistrés**, avant de voir le résultat.
11. **Commande de test reproductible** : script + graines + lots + lr + durée estimée ; le contrôle
    apparié est inclus.
12. **Différence avec les échecs connus** : pourquoi cette idée n'est pas le raffineur de profondeur,
    la tête spécialiste, la mémoire neutre, le `CE_key`, SG-JEPA ou le GRU réduit.

---

## 3. Protocole minimal ≤ 5 minutes de calcul (avec contrôle apparié)

### 3.1 Cadre

- **Un seul processus à la fois, 1 thread**, garde mémoire du projet, machine libre (pas pendant la
  tranche lourde en cours ; elle tourne jusqu'à environ 18h05 selon le brief).
- **Budget total : 300 s murales par proposition.** Décomposition : ~30 s palier 0 + ~270 s palier 1.
- **Point de départ fixe** : checkpoints locaux `v7_d_mlp384_s0.pt`, `v7_d_mlp384_s1.pt`,
  `v7_d_mlp384_s2.pt` (présents dans `agents/assemblage-v7/work/full/`, 642 978 p, référence `d_mlp384`)
  et `base_s{0,1,2}.pt` si la proposition exige un modèle neuf. Le bras contrôle et le bras
  proposition **partent du même checkpoint** pour chaque graine.
- **Contrôle apparié** : contrôle = `d_mlp384` seul ; proposition = `d_mlp384` + couche, porte à 0 au
  départ. Mêmes graines, mêmes lots, même lr, même nombre de pas, même optimiseur. Pour les
  propositions qui changent la recette complète, le contrôle reçoit exactement la même recette sans
  la couche.
- **Banc d'évaluation du pré-filtre** : `val_sub256` (256 fenêtres fixes, ~0,003–0,009 s/fenêtre selon
  version, soit ~3–9 s par évaluation). Le banc propre complet (116 + 232 phrases) n'est pas évalué
  ici, il appartient au test complet.

### 3.2 Palier 0 — contrôles mécaniques (≤ 30 s, aucun entraînement long)

1. Tests unitaires de la proposition : `pytest` du dossier, doit passer en < 10 s.
2. **Porte 0 bit-exacte** : construire le modèle contrôle et le modèle + couche au même état initial
   (couche à 0) ; sur un lot réel 8 × 128, comparer les logits : `torch.equal` doit être vrai et
   l'écart max `0.0`.
3. **Causalité** : sur le même lot, remplacer `x[t+1]` par un autre jeton du vocabulaire et vérifier
   que les logits aux positions `≤ t` ne changent pas (écart max `0.0`). Échec = rejet immédiat.
4. **Gradient** : un pas de backward sur un lot réel ; la perte est finie ; la liste des paramètres
   nouveaux qui reçoivent un gradient non nul est affichée (aucun groupe mort silencieux).
5. **Coût réel** : 2 pas d'échauffement + 8 pas chronométrés (forward + backward + `optimizer.step()`)
   pour le contrôle puis pour la proposition ; médiane `t_ref` et `t_layer` ; multiplicateur
   `t_layer / t_ref` ; pic RSS des deux. C'est ce couple qui remplit C, M et la classe F.
6. **Comptage** : paramètres exacts (`sum(p.numel())`), cohérence avec la formule annoncée.

Sortie du palier 0 : `PASS` si tous les points passent et `t_layer/t_ref ≤ 1,6` (et RSS ≤ 1,5 GiB) ;
sinon `STOP` (rejet technique, aucun calcul de la phase 1).

### 3.3 Palier 1 — entraînement court apparié (≤ 270 s)

- **Graines** : 0, 1, 2 (3 graines appariées).
- **Bras** : contrôle `d_mlp384` ; proposition `d_mlp384 + couche`.
- **Données** : générateur de lots identique pour les deux bras, mêmes `(seed, batch_step)` ; lots
  d'entraînement réels (corpus `train_ids`), pas de données de test.
- **Hyperparamètres** : ceux du protocole B (`v7`) pour les deux bras : lr socle 1,5e-3, lr couche
  3e-3 si la proposition ajoute des paramètres, AdamW wd 0,01, clip 1,0. Si la proposition impose un
  autre réglage, il s'applique **aux deux bras** et est déclaré avant le run.
- **Nombre de pas `N`** : calculé pour tenir dans 270 s : `N = min(60, max(30, floor((270 − 6×t_eval)
  / (6×t_layer))))` avec `t_eval` mesuré sur `val_sub256` (~3–9 s). Donc :
  - à 0,5755 s/pas et 8 s d'éval : `N ≈ 64 → 60` (total ≈ 6×60×0,5755 + 6×8 = 255 s) ;
  - à ×1,3 de coût (0,748 s/pas) : `N ≈ 49` ;
  - à ×1,6 (0,921 s/pas) : `N ≈ 40`.
- **Évaluation** : `val_sub256` bpc pour chaque bras et chaque graine à la fin (et éventuellement au
  départ pour vérifier l'identité). Les deltas sont appariés par graine : `delta_s = bpc_prop(s) −
  bpc_ctrl(s)` ; on rapporte moyenne, SE (ddof=1/√3), t, p descriptif, nombre de graines gagnantes.
- **Journal** : perte d'entraînement sur les 10 derniers pas des deux bras, temps par pas, pic RSS,
  paramètres, hash des lots. Tout est écrit dans `mesures/` du dossier de la proposition.

### 3.4 Sortie du pré-filtre (go / stop / non concluant)

- **STOP** si le palier 0 échoue, si la perte devient NaN/diverge, ou si `delta` moyen > +0,005 bpc
  (dégradation nette), ou 0/3 graines meilleures sans sonde de mécanisme positive.
- **GO vers le test complet** si palier 0 PASS, aucune dégradation nette, et au moins un signal
  directionnel : `delta` moyen < 0, ou ≥ 2/3 graines meilleures, ou une sonde de mécanisme
  pré-enregistrée positive (pour une capacité qui ne se voit pas en 40–60 pas).
- **NON CONCLUANT** si `delta` moyen dans le bruit sans direction ni sonde : on ne dépense pas plus
  sans justification écrite ; la proposition peut être renvoyée au chercheur.

### 3.5 Limite franche de ce protocole

Avec 40–60 pas sur un checkpoint déjà entraîné, le bruit entre graines domine : **ce test ne peut pas
prouver un gain de 0,005–0,01 bpc**. Il sert à éliminer vite ce qui est cassé, non causal, trop
coûteux ou manifestement nuisible. Le gain du pont MLP (`−0,0107` bpc) n'est apparu qu'après
600 pas conjoints + 800 pas gelés : un test de 5 minutes qui le chercherait dans la phase conjointe
seule le manquerait. C'est dit et assumé : le filtre est un garde-fou, pas une conclusion.

### 3.6 Test complet (seulement après GO) — pour référence

Reprise du protocole exact de `v7` :
- **Ordre B** : 600 pas conjoints (lots 3601..4200) puis 800 pas couche seule sur socle figé
  (lots 2801..3600), lr socle 1,5e-3, lr couche 3e-3, AdamW wd 0,01, clip 1,0.
- **Contrôles** : `ctrl` (socle seul, 600 pas, mêmes lots/lr) et `d_mlp384` (642 978 p) avec le même
  protocole ; 5 graines minimum, 10 si l'effet attendu est < 0,005 bpc.
- **Bancs** : banc propre large et externe (CSV sha256 connus, `work/clean/`), `val_full`, et
  l'ancien banc seulement en secondaire. `val_full` toutes les 100 pas si le budget le permet.
- **Coût projeté** (à partir de 0,5755 s/pas mesuré, hors éval) : 3 graines × 1 400 pas ≈ **2 417 s
  ≈ 40 min par bras** ; 10 graines ≈ **8 057 s ≈ 2 h 14 par bras** ; le contrôle `ctrl` (600 pas)
  ≈ 17 min (3 graines) / 58 min (10 graines). À ajouter : évals et charge machine.
- **Verdict** : `réussi` si gain significatif (≥ 2 SE appariées et ≥ 4/5 graines, ou ≥ 8/10) sur le
  banc propre, sans fuite causale et sans dégradation d'une autre métrique ; `partiel` si direction
  cohérente mais < 2 SE ; `échoue` si dégradation ou absence d'effet. Le rapport final donne écart,
  SE, p, graines gagnantes et coût mesuré.

---

## 4. Fiche de notation (gabarit par proposition)

| Champ | À remplir |
|---|---|
| ID / nom | |
| Chercheur | |
| Claim en une phrase | |
| Sources (liens) | |
| Équation / mécanisme | |
| Point d'insertion | |
| Paramètres mesurés / formule | |
| C (mesuré ou estimé, classe 1–5) | |
| M (RSS estimé/mesuré, GiB) | |
| F (1–5) | |
| B (PASS/WARN/FAIL + preuve) | |
| G (1–5 + justification) | |
| I (1–5) | |
| R (1–5 + justification) | |
| S (0–3 + liens) | |
| Manque (checklist 12 points) | Complet / Partiel / Insuffisant (lister les manques) |
| Priorité `G/C` | |
| Verdict | Tester en priorité / À clarifier / Rejeter |
| Ce qui tient | |
| Ce qui ne tient pas | |
| Test exact recommandé | commande + graines + lots + lr + durée + contrôle |

---

## 5. Pièges déjà payés (mémo pour chaque notation)

- **Gain énorme = d'abord une fuite.** SG-JEPA annonçait −0,07/−0,13 bpc ; la causalité réparée
  donne +0,27/+0,31 bpc. Toute proposition dont le gain dépasse ~0,02 bpc doit d'abord passer le
  test de perturbation future.
- **La porte à 0 cache le gain réel.** Le pont MLP gagnait en phase gelée (800 pas) et perdait en
  phase conjointe seule ; ne pas juger sur 100 pas conjoints.
- **Plus de paramètres ≠ plus d'intelligence.** v2 : 2,07 M p pour +0,000 bpc vs contrôle à 0,60 M ;
  AXONE : 15,66 M p perd contre 37 440 p de MLP ; le spécialiste 1,44 M p + 2,9 Go est inerte.
- **Les pertes auxiliaires coûtent souvent.** `CE_key` : +0,0022 à +0,0036 bpc ; la softmax AXONE
  nuit de −0,0015 à −0,0032 bpc. Toute perte auxiliaire doit être justifiée par un gain mesuré.
- **Les mémoires ajoutées n'ont pas encore gagné.** Titans/mémoire : neutre ; le pont MLP reste seul
  responsable du gain bpc.
- **Le banc propre est petit.** 4 207 jetons côté large : la SE est ×1,73 par rapport à l'ancien banc ;
  les contrastes à n = 3 ont des p fragiles. Un effet < 0,002 bpc ne se tranche pas à 3 graines.
- **Un test de 5 minutes ne vaut pas une preuve.** Il élimine ; il ne consacre pas.
- **Bit-exact = 1 thread.** 4 threads change les SHA ; aucun gain multi-thread n'est acceptable.
- **Réponse générée fausse = capacité non acquise.** Les couches Wikipedia/AXONE améliorent une NLL
  locale mais les réponses restent fausses ; ne pas confondre baisse de perte locale et intelligence.
- **P.U.L.S.E. est causal (prédiction du jeton suivant).** Ne pas importer l'objectif de diffusion de
  HELIX (racine du workspace) ni un pooling bidirectionnel dans PULSE sans preuve de causalité.

---

## 6. Sources vérifiables (branche @ commit, fichier)

| Branche @ commit | Fichier / section | Ce que j'y ai pris |
|---|---|---|
| `freebuff/assemblage-v7-propre` @ `0b6a833` | `agents/assemblage-v7-propre/RAPPORT.md` (§3–§7) | banc propre, `d_mlp384` vs `ctrl` 10 graines, factoriel clé/`CE_key`, gel 3 200/4 000, largeur 512 |
| `freebuff/assemblage-v7` @ `1a21ede` | `agents/assemblage-v7/RAPPORT.md` | `d_mlp384` 10 graines, `val_full`, temps, factoriel, prolongation |
| `freebuff/assemblage-v6` @ `6259629` | `agents/assemblage-v6/RAPPORT.md` | 10 graines b vs d, mémoire neutre, largeur, prolongation 2 000 |
| `freebuff/assemblage-v5` @ `a0627c6` | `agents/assemblage-v5/RAPPORT.md` | pont MLP seul / dense seul, contrôle, p-values, suppression du spécialiste |
| `freebuff/assemblage-v4` @ `f411df5` | `agents/assemblage-v4/RAPPORT.md` | contribution ON−OFF du spécialiste ≈ −0,000003 bpc |
| `freebuff/assemblage-v3` @ `0b10f2` | `agents/assemblage-v3/RAPPORT.md` | ordre B/A, test élargi, sélection |
| `freebuff/socle-e1` @ `5278dd3` | `agents/socle-e1/RAPPORT.md` | socle 605 538 p, 1,972247 / 2,193953 bpc, E1/E4, E17, E19 |
| `freebuff/verif-v2` @ `c14a11a` | `agents/verif-v2/RAPPORT.md` | banc propre 116/4 207 et 232/10 818, fuite ancien banc 79,8 %/73,0 %, `d_mlp` vs `d_nokey` |
| `freebuff/moteur-ram` @ `4548dec` | `agents/moteur-ram/RAPPORT.md` (§2, §7) | machine 4c/8t, 17,12 Go, garde dynamique 7,85–8,30 Go, 0,731 → 0,5555 s/pas, 4 threads cassent le bit-exact |
| `freebuff/systeme-deux-phases` @ `9bfb92c` | `agents/systeme-deux-phases/RAPPORT.md` | 0,8356 s/pas, tranches 20k/40k (0,7656 / 0,5755 s/pas, pic 1 089,5 Mo), modèle 1 194 934 p |
| `freebuff/accelerateur-integration` @ `30bb6c2` | `agents/accelerateur-integration/RAPPORT.md` | ×1,18–1,25 boucle, ×1,07 éval, 4 085 fenêtres 49,66 → 46,51 s |
| `freebuff/accelerateur-paquets` @ `c29b621` | `agents/systeme-deux-phases/RAPPORT.md` | leviers bit-exacts, éval ~136 s, preuves d'identité |
| `freebuff/axone-couche` @ `ce25a71` (+ copie locale, `RAPPORT.md` §7bis modifié non commité) | `agents/axone-couche/RAPPORT.md` | AXONE 15,66 M p, 14,2275 M sans experts, ×1,51 temps, +0,0034 vs `d_mlp384`, aux nuisible |
| `freebuff/sg-jepa-verif` @ `49d8c0b` | `agents/sg-jepa-verif/RAPPORT.md` | fuite intra-mot, +0,2747/+0,3115 bpc après correction causale |
| `freebuff/wiki-couches` @ `f264b1e` | `agents/wiki-couches/RAPPORT.md` | 24/24, 5 pages × 200 époques, rétention dégradée, réponses fausses |
| `freebuff/sprint-reconnaissance` @ `6dfa134` | `agents/sprint-reconnaissance/RAPPORT.md` | jouet 64 neurones, clé 0,816 vs routeur 0,361, 201 s, aucun chiffre PULSE |
| `freebuff/axone-boucle` / `freebuff/axone-boucle-mesures` @ `aae30dd` | `agents/axone-boucle/RAPPORT.md` (§6) | banque 305 leçons, NLL test −0,858, like/dislike, 16/16 réponses fausses |

**Non lu** : le rapport de présentation en anglais de l'artefact `01a298df-037c-7573-bbd9-57c887d1dea7`
n'est pas un fichier du dépôt et n'a pas pu être ouvert ici. Aucun chiffre de cette grille n'en vient.
Les éléments de contexte du brief (AXONE 14,2 M, Wikipedia, reconnaissance, règles, échecs déjà
connus) ont été recoupés avec les RAPPORT ci-dessus ; l'écart 14,2 M / 15,66 M est expliqué au §1.4.

---

## 7. Statut

- Grille : **prête** ; évaluation du sprint reconnaissance : **§8** ; veille couches expérimentales : **§9** ; veille couches de raisonnement : **§10**.
- Propositions des deux chercheurs : **2 reçues et notées (§9 et §10)** ; classement global et tests prioritaires : **§10.4**.
- Calculs lancés : **aucun calcul lourd** pour ce rapport ; seuls des recalculs statistiques sur JSON et
  la lecture des journaux locaux (sans torch, 1 thread) ont été exécutés pour les §8 à §10. Tranche
  lourde en cours non touchée ; aucune branche d'un autre agent modifiée.
- Commit : seul `agents/evaluation-chercheurs/RAPPORT.md` est modifié ; aucun poids, aucun `__pycache__`.
- Les deux propositions sont évaluées. Pour chacune : notation avec la grille, ce qui tient et ce qui
  ne tient pas, classement, et au maximum 2 ou 3 recommandations de test avec la commande exacte.
  Aucune intégration n'est autorisée : les trois tests restants sont des tests de clarification.

---

## 8. Évaluation rétrospective — couche de reconnaissance (`sprint-reconnaissance`)

### 8.0 Périmètre et méthode

- Objet : commits `134fe92` (21/12 16:04:54) puis `6dfa134` (21/12 16:17:53) de la branche
  `freebuff/sprint-reconnaissance`, dossier `agents/sprint-reconnaissance/` (RAPPORT, code
  `bench.py`, `recon.py`, `run_sprint.py`, `followup_lib.py`, `run_followup.py`, agrégats et JSON).
- **Hors périmètre** : la copie locale de cette branche contient déjà deux commits postérieurs,
  `89a1d07` et `ce9982f` (« Suivi 2 », 16:27–16:28, tête MLP 10 versions + porte de confiance),
  que je n'évalue pas ici. La branche n'a pas été touchée.
- Tous les chiffres du §8 viennent des JSON commités à `6dfa134`, relus par mes soins. Les écarts
  appariés, SE, t et p marqués « recalcul » ont été calculés sur ces JSON avec `scipy 1.18.1`
  (test t bilatéral, ddof = n−1), 1 thread, sans torch, sans réentraînement.
- Ce qui est mesuré : 6 tâches synthétiques à 4 classes, entrée 16-D, 512 exemples train /
  256 test par tâche, un seul étage caché de **64 neurones**, 8 neurones marqués par tâche.
  Aucun chiffre du vrai P.U.L.S.E., aucun bpc.

### 8.1 Question 1 — les mesures sont-elles solides ?

**Ce qui est propre :**

- Bras appariés : mêmes graines (données + initialisation), même modèle de base, mêmes tâches ;
  les deltas par graine sont donc valides. Les tâches/graines sont indépendantes entre graines.
- Séparation train/test respectée pour **la comparaison principale clé vs routeur** : la tête de
  clé est entraînée sur `train_x[:256]` de chaque tâche et évaluée sur `test_x` (`run_sprint.py`,
  `_key_setup`). Pas de recouvrement direct.
- Fusion apprise : ajustée sur `train` et évaluée sur `test` (`run_followup.py`, `exp_fusion`) :
  propre.
- Marquage pondéré et stratégies de marquage : poids calculés sur les activations moyennes de
  **train** (`followup_lib.py`, `mean_train_activations`) ; test non utilisé pour fixer les poids.
- Les conclusions négatives du RAPPORT sont cohérentes avec ses JSON (voir §8.2).

**Ce qui affaiblit ou invalide (classé par gravité) :**

1. **Fuite train→test dans la reconnaissance de version à 2 versions (`exp_keys`).**
   La tête est entraînée sur `old_test_x[:128]` et `new_task.test_x[:128]`, puis évaluée sur
   `old_test_x` et `new_task.test_x` entiers (256 chacun) : **50 % des exemples d'évaluation ont
   servi à l'entraînement**. Le 0,715 (cumulatif) / 0,712 (par neurone) de `keys.json` est donc
   gonflé et **inutilisable comme estimation propre**. Aucun résultat propre à 2 versions n'existe
   à `6dfa134` (le 0,332 de `keys10` est un instantané à 10 versions, pas un flux en ligne).
2. **Sélection sur le test, sans jeu de validation.** `align_act` est choisi comme « meilleur
   routeur » dans `first_neuron` sur les mêmes graines/test, puis utilisé dans `routing_layer`,
   `neighbors`, `keys` et tous les essais de suivi — alors que le RAPPORT dit « changement non
   retenu ». De plus `align_act` fait baisser l'exactitude des tâches vs `id` : −0,102 (SE 0,036,
   p = 0,105, 0/3 graines ; recalcul `first_neuron.json`). Les 10 réglages voisins, les 6
   stratégies de marquage et les 5 bras de fusion sont comparés sur le même test, sans correction
   de multiplicité. Les gains principaux (≈ +0,40 à +0,45) résistent à ce biais ; les petits
   (+0,02) non.
3. **Confusion entre « reconnaissance symbole+chiffre » et sonde supervisée de tâche.** Dans
   la comparaison principale, chaque tâche a une seule clé (ex. `T1-10`) : le chiffre est
   constant et **non testé**. La tête linéaire (64 → K) est entraînée avec les **vraies étiquettes
   de tâche** ; les 0,816 mesurent une classification 6-way de la tâche à partir de l'état caché,
   pas une reconnaissance non supervisée ni une sortie de symbole+chiffre. De plus, l'état caché
   a été entraîné de façon supervisée sur ces tâches : qu'il soit linéairement décodable est
   attendu. Aucun contrôle sur l'entrée brute (`x → tâche`) n'est fourni.
4. **Seulement 3 ou 5 graines, pas de p-values dans le RAPPORT.** `routing_layer`, `hard`,
   `keys`, `keys10`, `neighbors`, `first_neuron` : 3 graines ; `marking` et `fusion` : 5 graines.
   Le RAPPORT donne moyenne ± écart-type et « graines meilleures », sans SE appariée ni p. Les
   p à n = 3 sont descriptives (2 degrés de liberté).
5. **Hétérogénéité cachée par la moyenne.** Sur `routing_layer.json` (`recon_only` par tâche),
   T3, T5 et T6 valent **1,0 sur les 3 graines** ; T4 ≈ 0,82–0,86 ; T1 varie de 0,18 à 0,71 et
   T2 de 0,35 à 0,88. Le 0,82 global est donc porté par 3 tâches faciles ; le banc dur ne publie
   pas le détail par tâche.
6. **Mémoire non mesurée.** `rss_mb = 0.0` dans les JSON : `/proc/self/status` est absent sous
   Windows (`recon.py`). Ce n'est pas « 0 Mo », c'est une mesure manquante (les tenseurs du jouet
   sont triviaux). Les temps du suivi ne sont pas rapportés (tranche lourde en parallèle).
7. **Biais de banc synthétique.** Les entrées sont 16-D, les tâches sont des motifs simples ;
   rien ne garantit le transfert vers un LM causal de 48-D sur du texte. Les hasards ne sont pas
   rappelés dans le RAPPORT : routage 6-way = 1/6 ≈ 0,167 ; paire proche = 0,50 ; version 10 = 0,10 ;
   pureté = 1/6 ≈ 0,167. Le routeur à 0,36 est 2,2× le hasard, pas « nul ».

### 8.1 bis Vérification chiffrée des annonces (recalcul apparié)

| Annonce | Valeur recalculée | Statut |
|---|---|---|
| Clé vs routeur, global (5 graines) | 0,815625 vs 0,360807 ; delta **+0,454818**, SE 0,015526, t = 29,29, p = 8,1e-6, 5/5 (`fusion.json`) | **tient** (sonde supervisée 6-way) |
| Clé vs routeur, global (3 graines) | 0,821181 vs 0,370877 ; delta **+0,450304**, SE 0,027689, t = 16,26, p = 0,0038, 3/3 (`routing_layer.json`) | **tient** |
| Banc dur, clé vs routeur | 0,669271 vs 0,264540 ; delta **+0,404731**, SE 0,029516, t = 13,71, p = 0,0053, 3/3 (`hard.json`) | **tient à n = 3** |
| Paire proche, clé vs routeur | 3 graines : delta +0,094401, SE 0,047580, p = 0,186 (3/3) ; 5 graines : clé 0,5363 vs 0,4438, delta +0,0926, SE 0,0264, p = 0,0249 ; clé vs hasard 0,50 = **+0,036** | **fragile** |
| Banc dur, paire proche | clé 0,6563 vs hasard 0,50 : +0,1563, SE 0,0195, p = 0,0153, 3/3 ; routeur 0,4017 (sous le hasard) | **tient à n = 3** |
| Marquage pondéré +0,021 (5/5) | +0,020573, SE 0,005670, t = 3,63, p = 0,0222, 5/5 ; mais exactitude des tâches **−0,032943** (SE 0,017592, p = 0,134, 1/5 meilleure) et pureté inchangée (0,4301) | **tient, mais gain minuscule avec coût** |
| Fusion jamais meilleure que la clé | clé vs scalaire : +0,055599 (SE 0,008468, p = 0,0028, 5/5) ; clé vs linéaire : +0,013281 (SE 0,007157, p = 0,137, 4/5) | **partiel** : scalaire pire, linéaire non distingué |
| 10 clés distinctes, 0 collision | 10/10, 0 collision, 3/3 ; +1 080 modifications par version (`keys10.json`) | **tient (propriété mécanique)** |
| 10 versions reconnues à 0,33 | instantané 0,332292 ± 0,038287 vs hasard 0,10 : +0,232, p = 0,0089 ; sonde finale **0,124479** vs 0,10 : +0,0245, p = 0,031, 3/3 | **fragile / non utilisable** |
| 2 versions reconnues à 0,715 | 0,715495 (cumulatif), 0,712240 (neurone), 0,50 (session) — mais 50 % du test vu à l'entraînement (`run_sprint.py`, `exp_keys`) | **invalide (fuite)** |
| Pureté ≈ 0,43 non corrigée | 0,430078 ± 0,034427 (5 graines, standard) ; dur : 0,315321 / 0,3040–0,3581 selon graine (`hard.json`) | **tient ; faible** (hasard 0,167) |
| Routeur marqué + voisins | 0,3608 (5 graines) ; `w50_a0.05` : +0,015556, SE 0,017882, p = 0,476, 2/3 (`neighbors.json`) | **faible / pas de gain robuste** |
| `align_act` « non retenu » mais utilisé partout | tâche −0,102214 vs `id` (SE 0,035969, p = 0,105, 0/3) ; routeur +0,048828 (SE 0,035035, p = 0,298, 2/3) ; pureté +0,022569 (p = 0,094, 3/3) | **incohérence de méthode** |

### 8.2 Question 2 — ce qui résiste, ce qui est fragile, ce qui est faux

**Affirmations qui résistent (dans le jouet seulement) :**

- Une tête linéaire supervisée sur l'état caché sépare les 6 tâches bien mieux que le routeur
  par neurones marqués + 25 % de voisins : +0,450 global (3 graines, p = 0,0038), confirmé
  +0,455 (5 graines, p = 8,1e-6), et +0,405 sur le banc dur (3 graines, p = 0,0053).
- Le routeur proposé est faible : 0,361 (5 graines) pour un hasard de 1/6 ≈ 0,167 ; 0,265 sur
  le banc dur ; 0,44–0,45 sur la paire proche (hasard 0,50) ; pureté des marques 0,43 (hasard
  0,167). Les neurones marqués n'isolent pas les tâches.
- Les variantes de marquage plus fines (`top4`, `top2`, `contrast4`) dégradent fortement
  l'exactitude des tâches (−0,148 / −0,339 / −0,201 ; 0/5 graines) et dégradent aussi la pureté
  (jusqu'à −0,073 pour `top2` ; 0/5).
- Le marquage pondéré `weighted8` donne un gain réel mais minuscule (+0,021 routeur, 5/5,
  p = 0,022) sans améliorer la pureté et en baissant l'exactitude des tâches (−0,033, 4/5 graines
  moins bonnes ; 1/5 meilleure). Le routeur reste à 0,381 : inutilisable comme routeur fiable.
- L'adaptation en ligne des voisins n'apporte aucun gain robuste (`w50_a0.05` : +0,016, 2/3,
  p = 0,476) ; la fusion scalaire est pire que la clé seule (−0,056, 5/5), la fusion linéaire
  ne fait pas mieux (+0,013, p = 0,137, 4/5). « Pas de gain observé » est juste ; « prouvé pire »
  ne l'est pas pour la fusion linéaire.
- Le chiffre cumulatif élimine les collisions de clés : 10/10 clés distinctes, 0 collision, 3/3,
  contre 1/10 et 9 collisions pour le chiffre de session. C'est une propriété **mécanique** du
  compteur monotone (`total_mods` augmente de 1 080 à chaque version, 3/3), pas une preuve
  d'intelligence. Utile pour la traçabilité/rollback, pas pour la qualité des réponses.

**Affirmations fragiles :**

- « 0,816 = couche de reconnaissance symbole+chiffre » : c'est une **sonde linéaire supervisée
  de classification 6-way de la tâche** (hasard 1/6), pas une couche non supervisée, et le chiffre
  n'est pas testé dans cette comparaison (une seule clé par tâche). Sans contrôle sur l'entrée
  brute, on ne sait pas ce que la « clé » apporte de plus qu'un simple classifieur des entrées.
- « La paire proche est résolue (0,544 vs 0,450) » : sur 5 graines la clé est à 0,536, soit
  seulement +0,036 au-dessus du hasard 0,50 ; l'écart clé−routeur à 3 graines n'est pas significatif
  (p = 0,186) ; sur le banc dur la clé monte à 0,656 mais n = 3. La séparation des tâches proches
  reste faible.
- « 5 graines » : vrai pour `fusion` et `marking` (5 graines) ; `routing_layer`, `hard`, `keys10`,
  `keys`, `neighbors`, `first_neuron` sont à 3 graines. Le 0,816/0,361 à 5 graines vient de
  `fusion.json` ; `routing_layer.json` à 3 graines donne 0,821/0,371.
- « 0,33 sur 10 versions » : uniquement en **instantanés** d'activations par version ; la sonde
  dans l'espace final des poids tombe à **0,1245** contre un hasard de 0,10. Ce n'est pas un
  reconnaisseur de version utilisable, et le RAPPORT le reconnaît lui-même.
- « weighted8 » : gain réel mais 0,381 de routage, exactitude des tâches en baisse ; à jeter,
  pas à retenir comme option.

**Affirmations invalides ou fausses :**

- **0,715 / 0,712 de reconnaissance de version à 2 versions** : fuite train→test (50 % des
  exemples d'évaluation utilisés pour entraîner la tête, `run_sprint.py` `exp_keys`). À jeter
  jusqu'à un nouveau run propre ; le chiffre ne doit plus être cité.
- « 0 collision = résultat de reconnaissance » : propriété du compteur cumulatif, pas une mesure
  d'apprentissage.
- « `align_act` non retenu » suivi de son utilisation dans tous les essais : incohérence de
  méthode et biais de sélection sur le test ; `align_act` baisse l'exactitude des tâches de
  10 points vs `id` (0/3 graines meilleures).
- Mémoire « 0 Mo » : mesure absente (`/proc` absent sous Windows), pas une mesure de zéro.

### 8.3 Question 3 — passer au vrai P.U.L.S.E. : conditions et coût projeté

**Le blocage n'est pas le calcul, c'est l'objectif.** P.U.L.S.E. est un LM causal mono-corpus
(prédiction du jeton suivant, BPE 1024, d = 48, seq 128). Il n'a pas de tâches étiquetées ni de
besoin de routage démontré. Avant tout portage, il faut :

1. **Définir une tâche réelle à router** (domaine, expert, type de question) et des étiquettes
   exploitables ; les 16 leçons de test AXONE sont trop peu, les 24 questions Wikipedia aussi.
2. **Définir la métrique cible** : bpc sur banc propre (large 116 phrases / 4 207 jetons, externe
   232 / 10 818) ou exactitude d'une tâche avec hasard et SE. Une tête de routage seule n'a
   aucune raison d'améliorer le bpc ; si elle est injectée dans l'état caché, elle doit battre
   `d_mlp384` (642 978 p) à budget égal.
3. **Contrôles obligatoires** : sonde linéaire sur l'**entrée brute** vs sur l'état caché ; porte
   à 0 bit-exacte (`torch.equal`, écart 0,0) ; test de causalité (aucun token futur) ; 1 thread ;
   re-run propre des versions à 2 et 10 ; au moins 5 graines pour un effet < 0,01 bpc.
4. **Ordre recommandé** : socle v6 (`d_mlp384`) d'abord ; réseau 350 couches plus tard, seulement
   si l'idée survit sur le socle.

**Pilote socle v6 (recommandé, léger) :**

- Extraire les états cachés de PULSE (48-D, après `emb + memory`, avant CTM) sur un sous-ensemble
  fixe du train et sur `val_sub256` ; entraîner une sonde linéaire 48→K (K tâches), avec contrôle
  entrée brute et contrôle sans sonde. Coût de la sonde : 48K + K paramètres (K = 6 → 294 p ;
  K = 72 → 3 528 p) ; négligeable devant 642 978 p (estimation).
- Extraction des états : débit d'évaluation mesuré 522 880 jetons en 49,66 s (accéléré) ≈
  10 529 jetons/s, soit ≈ 47 s pour 500 000 jetons et ≈ 7,3 min pour les 4 603 786 jetons de
  train (projection à partir de `accelerateur-integration` @ `30bb6c2` ; les features peuvent être
  extraites une fois sur disque, puis la sonde s'entraîne en secondes).
- Pré-filtre apparié ≤ 5 min (protocole §3) : 3 graines × 2 bras × 60 pas à 0,5755 s/pas =
  207 s + 6 évaluations `val_sub256` (≈ 3–9 s chacune, 18–54 s) + 30 s de contrôles ≈
  **255–291 s** ; à ×1,3 de coût par pas, réduire à 49 pas.
- Test complet seulement si le pilote est positif **et** qu'une tâche réelle existe : 3 graines ×
  1 400 pas × 0,5755 s = **2 417 s ≈ 40 min par bras** ; 2 bras ≈ 1,3 h ; avec le contrôle
  `ctrl` (600 pas) ≈ **1,6 h pour 3 graines** ; 10 graines, 3 bras ≈ **5,4 h** (projections hors
  évaluations, à 0,5755 s/pas mesuré dans `systeme-deux-phases` @ `9bfb92c`). C'est pourquoi le
  filtre ≤ 5 min est obligatoire avant tout run complet.

**Réseau 350 couches × 350 dimensions (P14) : pas maintenant.**

- Mesuré dans `freebuff/reseau-350-couches` @ `f4068fa` : 350 couches, 4 096 neurones/couche,
  1 433 600 neurones, RSS **2,898 Go** (sous la garde dynamique 7,85–8,30 Go, mais laisse moins
  de marge) ; phase 1 : exactitude moyenne 0,2885 après 10 500 cycles de couche (517,7 s),
  soit très faible ; après phase 2, test : langue 0,17, compte 0,5092, assoc 0,32. Le routeur
  par identités fait 1,0 sur 3 tâches (360 exemples), mais la tâche elle-même est encore mal
  apprise. Dans `freebuff/neurones-routeur` @ `9c968ae`, le routeur 0,907 global tombe à 0,542
  sur la paire proche T11/T12 et il faut 256 à 1 024 exemples non étiquetés.
- Passer de 64 neurones (8 marqués/tâche = 12,5 %) à 1 433 600 neurones (350 couches) n'est pas
  un portage : le schéma de marquage, la tête de clé et le coût de routage seraient à réinventer
  (I = 5). Et ce serait du calcul dépensé sur un réseau dont la phase 1 est encore à 0,29
  d'exactitude. À écarter avant d'avoir un résultat socle v6.

### 8.4 Question 4 — classement et verdict de la grille

| Critère | Note | Justification |
|---|---|---|
| G — gain d'intelligence attendu | **2** | proxy jouet uniquement ; aucun bpc, aucune capacité PULSE |
| C — coût par pas | **1 sur jouet / non mesuré sur PULSE** | 201 s pour tout le sprint 1 (3 graines) ; tête linéaire 48→K négligeable en estimation ; aucun chiffre PULSE |
| M — mémoire | **non mesuré** | `rss_mb = 0.0` = mesure absente ; tenseurs jouets triviaux ; P14 = 2,898 Go |
| F — faisabilité sans GPU | **1 sur jouet / 2 sur socle v6** | jouet déjà exécuté ; pilote v6 ≤ 5 min ; P14 lourd |
| B — bit-exact / architecture | **non évaluable en l'état** | aucune couche PULSE ; portage exige porte 0, causalité, 1 thread |
| I — difficulté d'intégration | **3 socle v6 / 5 P14** | tâche/labels à définir, tête + protocole ; P14 = nouveau design |
| R — risque de faux espoir | **4** | jouet + sélection sur test + fuite 2 versions + aucun chiffre PULSE |
| S — qualité des sources | **1** | code et mesures internes vérifiables, aucune source externe/lien |
| Manque pour trancher | **Insuffisant pour PULSE** | pas de tâche/label PULSE, pas de contrôle entrée brute, pas de validation, 2 versions propre manquant, mémoire non mesurée |
| Priorité `G/C` | **2,0 (jouet)** | gain/coût jouet seulement ; ne justifie pas un run PULSE complet |

**Verdict :** **rejeter comme couche d'intelligence à intégrer maintenant** (règle de la grille :
G ≤ 2 sans mesure cible crédible sur P.U.L.S.E.). **Garder comme outil de diagnostic** et deux
acquis précis : compteur cumulatif de clés, tête linéaire comme sonde de séparabilité.

**Ce qu'on garde :**
1. le **chiffre cumulatif** de clé (unicité de version, 0 collision, coût nul) pour le versionnage
   et le rollback ;
2. la **sonde linéaire** sur état caché comme outil de mesure (pas comme couche) ;
3. les **résultats négatifs documentés** : routeur marqué faible, marquage fin nuisible, voisins
   sans gain, fusion sans gain — ils évitent de refaire ces essais.

**Ce qu'on teste en premier (un seul test, et seulement si une tâche PULSE existe) :**
le diagnostic ≤ 5 min sur le socle v6 : sonde linéaire 48→K sur états cachés vs sonde sur entrée
brute vs contrôle sans sonde, porte à 0, causalité, 3 graines, aucune exigence de bpc. Sans tâche
réelle définie, **aucun test PULSE** : on demande d'abord le libellé des tâches et la métrique.

**Ce qu'on jette :**
- le routeur par neurones marqués + 25 % de voisins comme mécanisme principal (0,36 ; paire proche
  ~0,44 < hasard ; pureté 0,43) ;
- `weighted8`, `top4`, `top2`, `contrast4` (gain minuscule ou dégradation de l'exactitude) ;
- l'adaptation en ligne des voisins et la fusion apprise (aucun gain robuste) ;
- la reconnaissance de versions telle que mesurée : 2 versions 0,715 **invalide par fuite**,
  10 versions 0,33 en instantané seulement et 0,1245 en sonde finale ;
- toute présentation de 0,816 comme « intelligence » ou « reconnaissance symbole+chiffre » ;
- le portage sur le réseau 350 couches avant tout résultat sur le socle v6.

### 8.5 Sources du §8

- `freebuff/sprint-reconnaissance` @ `134fe92` et `6dfa134` : `agents/sprint-reconnaissance/RAPPORT.md`,
  `code/{bench,recon,run_sprint,followup_lib,run_followup,aggregate,aggregate_followup}.py`,
  `mesures/{first_neuron,routing_layer,neighbors,keys,marking,fusion,keys10,hard}.json`.
- Recalcul apparié (moyenne, SD, SE, t, p bilatéral Student, graines gagnantes) exécuté sur ces
  JSON avec scipy 1.18.1, 1 thread, sans torch ; formules identiques à celles de la grille.
- `freebuff/reseau-350-couches` @ `f4068fa` : `agents/reseau-350-couches/RAPPORT.md` (RSS 2,898 Go,
  phase 1 0,2885, phase 2, routeur 1,0 / 3 tâches).
- `freebuff/neurones-routeur` @ `9c968ae` : `agents/neurones-routeur/RAPPORT.md` (routeur 0,907
  global, 0,542 sur T11/T12, 256 à 1 024 exemples non étiquetés).
- Coûts et machine : `freebuff/moteur-ram` @ `4548dec` ; `freebuff/systeme-deux-phases` @ `9bfb92c`
  (0,5755 s/pas) ; `freebuff/accelerateur-integration` @ `30bb6c2` (4 085 fenêtres en 49,66 s) ;
  `freebuff/assemblage-v7-propre` @ `0b6a833` (référence `d_mlp384`, bancs propres).

---

## 9. Évaluation — veille « couches expérimentales » (`freebuff/veille-couches-plasticite` @ `6f16e59`)

### 9.0 Périmètre et méthode

- Objet : commit `6f16e59` (21/12 16:44:11), dossier `agents/veille-couches-plasticite/` :
  `RAPPORT.md` (729 lignes), `code/proto.py`, copies `bench.py`, `recon.py`, `run_sprint.py`,
  `mesures/proto_{faast,sae,snr}.json`. Branche basée sur `origin/main` `de5fe94` (pas sur la
  branche sprint) ; les trois copies ont les **mêmes blobs** que `6dfa134` (hashes vérifiés).
  Worktree propre à `6f16e59` ; aucun commit postérieur.
- 5 graines 0–4, 1 thread, 3 prototypes ; somme des `wall_sec` = 47,254 + 40,297 + 54,703 =
  **142,254 s = 2 min 22 s** (le RAPPORT écrit 2 min 29 s : écart de 7 s à corriger).
- Recalcul apparié sur les JSON avec scipy 1.18.1 (t bilatéral, ddof = n−1), 1 thread, sans torch ;
  aucun réentraînement, aucun calcul lourd. Les références externes (arXiv, GitHub) sont celles du
  rapport ; je ne les ai pas rouvertes. Les chiffres internes sont vérifiés dans le code et les JSON.
- Le rapport cite le « Suivi 2 » local `ce9982f` (porte de confiance) : chiffres vérifiés dans le
  `RAPPORT.md` local de `ce9982f` (lignes 381–469), hors `6dfa134`.
- **Sélection** : λ est choisi sur un quart déterministe des lignes d'**entraînement**, puis refit
  sur tout l'entraînement (léger biais optimiste, reconnu par l'auteur) ; le test n'est pas utilisé
  pour λ. En revanche les bras sont comparés sur le test sans validation séparée, sans correction
  de multiplicité ; et le choix de P1 comme « retenue » s'appuie sur le chiffre de version fuité.

### 9.1 Vérification chiffrée des annonces

**A. FAAST (proposition 1)**

| Annonce | Vérification (JSON + code) | Verdict |
|---|---|---|
| Clé de tâche 0,802 vs Adam 0,816 ; 0/5 devant | 0,801953 vs 0,815625 ; delta **−0,013672**, SE 0,005543, t = −2,47, p = 0,069, **0/5** ; paire01 0,496875 vs 0,536328 (delta −0,039453, SE 0,013664, p = 0,0447, 1/5). Tête entraînée sur `train_x[:256]`, évaluée sur `test_x` (`proto.py` 154–181) : **split propre** | **tient** : perte légère, 0/5, non significative à 0,05 ; paire01 à 0,497 ≈ hasard |
| Versions old/new 0,997 vs 0,759 ; 5/5 | Valeurs 0,996875 vs 0,758594 ; delta +0,238281, SE 0,013644, p = 6,3e-5, 5/5. **Mais** `proto.py` 193–217 entraîne et évalue sur les **mêmes** `old_x`/`new_x` (128+128 exemples) : **100 % de recouvrement** pour Adam, ridge et ridge+ReLU. `old_x` et `new_x` passent par le modèle **après** `finetune_marked` ; ce n'est pas une comparaison de deux versions du modèle. 2 versions seulement, aucun split tenu à l'écart | **invalide** : 0,997 = précision d'entraînement (256 exemples, 2 classes, 321 features), pas une généralisation |
| Temps 0,115 s vs 0,444 s | Tête 6 tâches : Adam 0,443997 s, ridge 0,018707 s, RFF 0,115218 s (0,097–0,166) → ×3,85 et ×23,7 : **vérifié pour la tête de tâche**. Pour la version : Adam 250 pas = 0,335119 s, ridge = 0,007294 s ; **temps RFF version non enregistré** | chiffres OK pour la tête de tâche ; « mise à jour de version à ~0,1 s au lieu de 0,44 s » n'est pas mesurée |
| 11,6 k MACs/jeton ≈ 2,5 % de l'adaptateur | 48×192 + 240×10 = **11 616** ; 11 616/464 832 = **2,499 %** ; params W_r 9 216 + lecture 241×10 = 2 410 ; A 241×241 = 58 081 scalaires (~232 Ko). K = 10 supposé ; sur le jouet K = 6 → 10 656 MACs | arithmétique OK ; multiplicateur du pas 1,01–1,02 = **estimation** non mesurée sur PULSE |
| 0 collision old/new, 5 graines | Clés `T1-1500` vs `T1-10350`/`10345`/`10500` ; `collision` = false 5/5 | tient ; propriété **mécanique** du compteur, pas une mesure de reconnaissance |

**B. PKM / MoE (proposition 2)**

| Annonce | Vérification (formules) | Verdict |
|---|---|---|
| Adaptateur = 77,6 % des paramètres | 48→4842→48 = 469 722 p sur 605 538 = **77,57 %** ; MACs 464 832 | tient |
| PKM 2–6,5 k MACs, MoE ~13 k, vs 465 k | PKM : 1 920 sans projection ; **4 224** avec une projection 48×48 ; **6 528** avec deux projections (le RAPPORT écrit « + 48×48 ≈ 6 530 » : faux, 1 920 + 2 304 = 4 224 ; 6 530 = deux projections). MoE : **13 056** MACs (13 200 annoncé, ~1 % près). Paramètres : ~16 176 (PKM), ~32 296 (MoE) | ordres de grandeur OK ; **arithmétique PKM à corriger** ; MACs théoriques, aucun temps CPU mesuré |
| Remplacer l'adaptateur libère du budget | Après remplacement : total ≈ **152 016 p** (PKM) ou **168 116 p** (MoE) au lieu de 605 538 p, soit **3,6–4,0× moins de paramètres** ; l'adaptateur passe de 469 722 à 16 200/32 300 p (14,5–29× moins) | **faux en l'état** : c'est une compression, pas un budget réinvesti ; le RAPPORT ne rajoute pas d'experts/slots pour compenser |
| Test minimal ≤ 5 min | Non exécuté. Le protocole gèle la base (qui **garde** l'adaptateur 469 722 p) et entraîne un pont `DenseBridgeMLP(48,384)` (37 296 p) vs MoE/PKM (32 300/16 200 p) : ne teste pas le remplacement ; bras non appariés (36 864 MACs vs 13 056 vs 4 224–6 528) ; le critère temps/pas ≤ 0,7× ne peut pas venir du seul pont | **protocole invalide** pour la question posée |

**C. SAE TopK (proposition 3)**

| Annonce | Vérification (JSON + code) | Verdict |
|---|---|---|
| Pureté 0,794 vs 0,762 ; contraste 0,599 vs 0,469 ; 4/5 | Moyennes vérifiées. Apparié : pureté **+0,032161**, SE 0,036385, t = 0,88, p = 0,427, 4/5 ; contraste **+0,129427**, SE 0,051281, t = 2,52, p = 0,065, 4/5 ; graine 3 négative (−0,0749 ; −0,0078). Métrique « purity-analogue » (top-8 sélectionné sur train, part des entrées test dont la feature la plus active est dans ce top-8) **différente** de la pureté 0,43 du sprint ; SAE 256 features top-8 vs brut 64 features denses : ensembles et hasard non comparables sans normalisation | tient comme moyenne descriptive ; **pas significatif** à 0,05, pas comparable à la pureté du sprint |
| Reste sous Adam 0,816 | Concat ridge 0,780469 vs Adam 0,815625 ; brut ridge 0,764193 ; SAE seule 0,684896 ; concat−brut +0,016276, SE 0,012783, p = 0,272, 4/5 ; paire01 concat 0,505469 vs 0,498828 (p = 0,543, 3/5) ; SAE−brut −0,079297, p = 0,015, 0/5 | tient ; aucun gain de clé, et sous RFF 0,801953 |
| Coût 9,2 k MACs (~2 %), 2,4 s/graine | 48×192 = 9 216 ; 9 216/464 832 = **1,98 %** ; encodeur 9 408 p ; jouet : 33 088 p, 2,3885 s/graine ; MSE 1,500 calculé **avant top-k** (`proto.py` 378–380), pas sur les features top-k utilisées en inférence | arithmétique OK ; MSE mal défini ; coût PULSE non mesuré |
| Split | SAE entraînée sans étiquettes sur `H` = états cachés de `train_x` uniquement (`proto.py` 366–375) ; top-8 et λ sur train ; évaluation sur `test_x` | **propre** (pas de fuite test) ; mais aucun test du routeur/marques en aval |

**D. Calibration (proposition 4)**

- Aucun code ni JSON pour cette proposition : **hypothèse**. Température scaling préserve l'argmax : le gain d'exactitude top-1 est **exactement 0**, pas « faible » ; SRTS-BCe préserve aussi l'argmax d'après la description du rapport. Seuls ECE, NLL et la courbe abstention/exactitude peuvent changer.
- Preuve citée (Suivi 2 local `ce9982f` : abstention 0,3 % sur les tâches, 97,8–100 % sur les versions pour 80 % de précision) **vérifiée** dans le RAPPORT local (lignes 429–451, 468–469) ; la porte de confiance y est déjà écartée. Aucun ECE/NLL mesuré ici ; code SRTS-BCe introuvable.
- « ~0 calcul d'entraînement » : il faut quand même ajuster 10 scalaires sur un jeu de calibration séparé (coût négligeable, mais pas nul).

**E. SNR + AdaLin (proposition 5)**

| Annonce | Vérification (JSON + code) | Verdict |
|---|---|---|
| SNR nul sur 6 tâches ; 0 neurone mort | Ctrl vs SNR : tâche 0,767708 vs 0,766406 (delta −0,001302, SE 0,009098, p = 0,893, 2/5) ; routeur 0,360807 vs 0,370703 (+0,009896, SE 0,011716, p = 0,446, 4/5) ; paire01 0,443750 vs 0,430859 (−0,012891, p = 0,554, 2/5) ; pureté 0,430078 vs 0,416146 (−0,013932, p = 0,410, 1/5) ; morts 0/0 (5/5) ; 27 resets ([5,9,1,8,4]) ; temps ~5,5 s/graine dans les deux bras | **tient** ; « 4/5 routeur » non significatif ; effet nul à légèrement négatif |
| Contrôle = protocole du sprint | Les valeurs ctrl (tâche 0,767708 ; routeur 0,360807 ; pureté 0,430078) sont identiques à `marking.json` (`all8`) ; `train_all_snr` reprend `train_all` avec le reset en plus | comparaison appariée propre |
| AdaLin non testé | Aucun code/JSON ; +4 842 p (+0,8 % de 605 538), ~2 ops/neurone ; change l'activation existante (GELU → `tanh(z)+α⊙z`) | hypothèse ; compatibilité bit-exact à prouver |
| 5 graines, 1 thread, 2 min 29 s | Seeds 0–4 dans les trois JSON ; `torch.set_num_threads(1)` ; somme `wall_sec` = 142,254 s = **2 min 22 s**, pas 2 min 29 s | 5 graines/1 thread OK ; **total à corriger** |

### 9.2 Notation des cinq propositions avec la grille

| # | Proposition | G | C | M | F | B | I | R | S | Manque | P = G/C | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Tête à poids rapides (ridge + ReLU aléatoires) | 2 | 1 | 1 | 1 | WARN | 3 | 4 | 2 | Partiel | 2,0 | **Rejeter comme couche d'intelligence** ; test de clarification n°1 |
| 2 | PKM / petit MoE à la place de l'adaptateur | 2 | 1 | 1 | 2 | **FAIL** (remplacement) / WARN (pont) | 4 | 4 | 2 | Insuffisant | 2,0 | **Rejeter en l'état** ; test de clarification n°2 seulement si budget |
| 3 | SAE TopK post-hoc pour marques/clé | 2 | 1 | 1 | 1 | WARN | 3 | 4 | 2 | Partiel | 2,0 | **Rejeter comme gain de reconnaissance** ; option interprétabilité |
| 4 | Calibration post-hoc (10 scalaires) | 1 | 1 | 1 | 1 | WARN | 2 | 4 | 1 | Insuffisant | 1,0 | **Rejeter** (aucun gain top-1) |
| 5 | SNR + AdaLin | 2 | 1 | 1 | 2 | WARN | 2 | 4 | 2 | Partiel | 2,0 | **Rejeter en l'état** |

Notes communes : C = 1 si ≤ ×1,10 (ici estimations : P1 ≈ ×1,01–1,02 ; P2 ≤ 1 mais temps CPU inconnu ;
P3 ≈ 2 % de l'adaptateur ; P4 ≈ 0 ; P5 ≈ 0–0,005). M = 1 = estimation (poids négligeables ; **RSS non
mesuré sur PULSE**) ; F = 1 pour un test jouet ou une sonde < 2 h, F = 2 pour un A/B complet 2–12 h.
Aucune des cinq ne passe les portes dures comme couche à intégrer : toutes ont G ≤ 2 sans mesure
cible PULSE, P2 a B = FAIL en remplacement et Manque Insuffisant, P4 a S = 1 et R = 4.

**P1 — Tête à poids rapides en forme fermée (FAAST + ReLU aléatoires).**

- **Tient** : sur la clé de tâche, split propre, 0,802 vs 0,816 Adam (0/5, p = 0,069) ; le coût est
  réellement faible (11 616 MACs/jeton = 2,5 % des MACs de l'adaptateur ; tête 6 tâches 0,115 s
  contre 0,444 s ; ridge pur 0,0187 s) ; 0 collision old/new (propriété du compteur).
- **Ne tient pas** : le chiffre vedette **0,997 vs 0,759 est invalide** (entraînement et évaluation
  sur les mêmes 128+128 exemples, 100 % de recouvrement, deux versions seulement, modèle d'après
  finetune). Ce n'est pas une mesure de généralisation ; 0,997 est une précision d'entraînement
  attendue d'une ridge à 321 features sur 256 points. Le prototype ne reproduit pas FAAST :
  c'est une régression ridge sur features ReLU aléatoires (ELM), sans test-time training.
  La paire proche est à 0,497 (hasard 0,50) ; la référence Adam reste devant sur la tâche
  et sur la paire ; le temps « version » compare 0,444 s (tête 6 tâches) à 0,115 s alors que la
  version Adam 250 pas mesurée est à 0,335 s et que le temps RFF version n'est pas enregistré.
  Aucun test PULSE, aucune porte 0, aucun test de causalité, aucun contrôle entrée brute.
- **Sur PULSE** : utilisable seulement comme **sonde de diagnostic** ; il faut des étiquettes de
  tâche (ou de version) et un split tenu à l'écart ; la sonde sur états 48-D coûte < 5 min
  (49,66 s pour 4 085 fenêtres ; ≈ 47 s pour 500 k jetons ; fit < 1 s). Le test de version sur PULSE
  exigerait 10 versions réellement fine-tunées : coût non chiffré, à ne pas lancer.

**P2 — PKM / petit MoE à la place de l'adaptateur 48→4842→48.**

- **Tient** : l'adaptateur est bien 77,57 % des paramètres (469 722 / 605 538) et 464 832 MACs/jeton ;
  les ordres de grandeur des modules proposés sont ~16 k p / ~4,2–6,5 k MACs (PKM) et ~32 k p /
  ~13 k MACs (MoE) ; la mémoire ajoutée est négligeable. L'idée de tester une compression éparse
  de ce poste est légitime.
- **Ne tient pas** : aucune mesure de bpc ni de temps CPU ; c'est une **hypothèse**. Le remplacement
  fait passer le modèle de 605 538 à ~152 000–168 000 p (3,6–4,0× moins) : ce n'est pas « libérer du
  budget pour plus de capacité », c'est retirer 93–97 % des paramètres de l'adaptateur. Les gains
  Memory Layers/DeepSeekMoE sont rapportés à grande échelle, pas à 605 k p. L'arithmétique PKM est
  fausse (« + 48×48 ≈ 6 530 » : une projection donne 4 224, deux donnent 6 528). Le test ≤ 5 min
  proposé **ne teste pas le remplacement** (base gelée avec l'adaptateur conservé + pont ajouté,
  bras non appariés) et son critère temps/pas ≤ 0,7× est inatteignable par le seul pont. Enfin,
  remplacer l'adaptateur rend impossible la porte à 0 identique au modèle de référence : nouveau
  module à 0 ⇒ base sans adaptateur, logits différents ⇒ **B = FAIL** en remplacement.
- **Sur PULSE** : A/B complet avec contrôle dense réduit obligatoire (h = 64 : 6 256 p / 6 144 MACs ;
  h = 128 : 12 464 p / 12 288 MACs) et point de départ déclaré ; 3 graines × 3–4 bras × 1 400 pas
  ≈ **2,0–2,7 h** (10 graines : **6,7–8,9 h**) à 0,5755 s/pas ; pas un test ≤ 5 min.

**P3 — SAE TopK post-hoc pour les marques / la clé.**

- **Tient** : SAE entraînée sans étiquettes sur les seuls états de `train_x` (split propre) ;
  pureté-analogue 0,794 vs 0,762 (4/5) et contraste 0,599 vs 0,469 (4/5) ; concat ridge 0,780 vs
  0,764 brut (4/5) ; encodeur 48→192 = 9 408 p, 9 216 MACs/jeton (1,98 % de l'adaptateur) ;
  2,39 s/graine sur le jouet.
- **Ne tient pas** : p = 0,427 (pureté) et p = 0,065 (contraste) : **non significatif** ; graine 3
  négative ; la métrique n'est pas la pureté 0,43 du sprint et n'est pas comparable telle quelle
  (256 features top-8 vs 64 features denses : taille du top-8 et hasard différents). Aucun test du
  routeur ou des marques en aval ; la clé concat reste **sous Adam 0,816** et sous RFF 0,802 ; la
  paire01 est à 0,505 (hasard 0,50) ; SAE seule perd (−0,079, p = 0,015, 0/5). Le MSE 1,500 est
  calculé avant top-k, pas sur les features réellement utilisées. Aucun chiffre PULSE.
- **Sur PULSE** : SAE hors ligne 48→192, k = 8, sur 100 k–200 k jetons d'activations (quelques
  minutes CPU projetées, non mesurées), puis évaluation sur une tâche réelle avec labels ; sans
  tâche réelle, aucune mesure de routage possible. À garder seulement si l'objectif devient
  l'interprétabilité/pureté ; pas un gain de reconnaissance.

**P4 — Calibration post-hoc (10 scalaires, SRTS-BCe / temperature scaling).**

- **Tient** : coût quasi nul (10 scalaires, quelques opérations, aucun poids du modèle modifié) ;
  la calibration peut améliorer ECE/NLL et la courbe abstention/exactitude ; le constat de
  surconfiance du Suivi 2 est réel.
- **Ne tient pas** : **aucun gain d'exactitude top-1** : la température préserve l'argmax (gain
  exactement 0, pas « faible ») et SRTS-BCe préserve aussi l'argmax d'après le rapport. Aucun code
  ni JSON ; code SRTS-BCe introuvable ; aucun ECE/NLL mesuré ; recoupe la fusion et la porte de
  confiance déjà écartées ; S = 1 (préprint sans code public).
- **Sur PULSE** : uniquement si un produit a besoin d'une confiance/abstention calibrée ; ajuster
  sur un jeu de calibration séparé, mesurer ECE/NLL/abstention ; le top-1 reste identique ; coût
  négligeable. À rejeter comme gain d'intelligence.

**P5 — SNR + AdaLin.**

- **Tient** : SNR mesuré nul sur 6 tâches (tâche −0,0013, p = 0,893 ; routeur +0,0099, p = 0,446,
  4/5 ; paire01 −0,0129 ; pureté −0,0139, 1/5) ; 0 neurone mort dans les deux bras ; 27 resets
  ([5,9,1,8,4]) ; contrôle identique au sprint ; temps ≈ 5,5 s/graine dans les deux bras ; coût
  quasi nul (SNR : 0 MAC, 4 842 scalaires ~19 Ko ; AdaLin : +4 842 p = +0,8 % des 605 538 p,
  ~2 ops/neurone).
- **Ne tient pas** : 6 tâches seulement, pas de flux long ; « 4/5 routeur » n'est pas significatif
  et s'accompagne d'une baisse de la paire et de la pureté ; il n'y a aucun neurone mort à secourir
  sur cet horizon ; AdaLin n'est **pas testé** et changerait l'activation existante (GELU →
  `tanh(z)+α⊙z`), donc bit-exactitude à prouver. Aucun chiffre PULSE.
- **Sur PULSE** : SNR est training-only (0 MAC ; 4 842 scalaires) ; AdaLin +4 842 p (+0,8 %) ;
  il faudrait un flux séquentiel long (≥ 12 tâches) ou une mesure de neurones morts sur
  l'adaptateur 4 842 de PULSE. Un test court 2 bras × 3 graines × 600 pas coûterait ~35 min
  (projection à 0,5755 s/pas) mais ne montrerait pas la plasticité long terme. Pas prioritaire.

### 9.3 Ce qu'il faudrait pour tester sur le vrai P.U.L.S.E. (socle v6) et coût projeté

| Prop. | Ce qu'il faut sur le socle v6 (`d_mlp384`, 642 978 p) | Coût projeté |
|---|---|---|
| **P1** | Une tâche/version réelle avec labels ; extraire les états 48-D au point `KeyBridge` (ou `base.norm`), split train/val tenu à l'écart ; sonde ridge+ReLU vs Adam linéaire vs entrée brute ; porte 0, causalité, 1 thread. Pour les versions : 10 versions fine-tunées, split disjoint (non budgété) | Sonde : 49,66 s pour 4 085 fenêtres ; ≈ 47 s pour 500 k jetons à 10 529 jetons/s (projection) ; fit < 1 s → **< 5 min**. Tête seule : 11 616 MACs/jeton, ≈ 2,5 % des MACs de l'adaptateur (estimation). Test complet si intégration : 3 graines × 1 400 pas ≈ 40 min/bras (référence §3.6) |
| **P2** | Remplacer l'adaptateur (469 722 p) ; définir le point de départ (base sans adaptateur ou réinit + réchauffement identique) ; contrôles denses réduits h = 64 (6 256 p / 6 144 MACs) et h = 128 (12 464 p / 12 288 MACs) ; protocole v7 (600 pas conjoints + 800 pas couche seule) ; bancs propres large/ext + `val_full` | Palier 0 ≈ 30 s. A/B 3 graines × 3–4 nouveaux bras × 1 400 pas × 0,5755 s/pas ≈ **2,0–2,7 h** ; 10 graines ≈ **6,7–8,9 h** (hors évals ; à multiplier par le ratio de temps mesuré). **Pas ≤ 5 min** ; le test « pont gelé » du rapport est à écarter |
| **P3** | SAE hors ligne 48→192, k = 8, sur 100 k–200 k jetons d'activations de train ; évaluation pureté + clé + routage sur une tâche réelle avec labels ; comparaison à Adam et à l'entrée brute | Entraînement SAE : quelques minutes CPU projetées (non mesurées ; jouet 2,39 s/graine) ; inférence 9 216 MACs/jeton (1,98 % de l'adaptateur) ; aucun gain bpc attendu |
| **P4** | Split de calibration séparé ; mesurer ECE, NLL, abstention/exactitude sur une tâche réelle ; le top-1 reste identique par construction | Négligeable : < 1 min sur le jouet ; quelques passes avant sur PULSE (secondes à minutes) ; aucun test prioritaire sans objectif de confiance |
| **P5** | Flux séquentiel long (≥ 12 tâches) ou mesure des neurones morts sur l'adaptateur 4 842 ; SNR training-only : 4 842 scalaires (~19 Ko) ; AdaLin : +4 842 p (+0,8 %), ~2 ops/neurone | Test court 2 bras × 3 graines × 600 pas ≈ **34,5 min** (projection 0,5755 s/pas), non concluant pour la plasticité long terme ; test long non budgété |

### 9.4 Classement gain / coût et recommandation (au plus 2 tests)

**Classement (ordre de test recommandé, pas le seul ratio brut) :**

1. **P1** — meilleur rapport coût/gain **comme sonde** : C = 1, tête 6 tâches 0,802 vs 0,816,
   coût 11,6 k MACs/jeton, 0,115 s contre 0,444 s ; mais le gain principal annoncé (0,997) est
   invalide et il n'y a aucun gain PULSE. Test de clarification n°1.
2. **P2** — seul levier crédible de **coût/bpc** (adaptateur = 77,6 % des paramètres, MACs
   divisés par 35–200 en théorie) ; mais hypothèse non testée, compression de capacité 3,6–4×,
   B = FAIL en remplacement et test proposé invalide. Test de clarification n°2 si un budget
   de calcul est disponible.
3. **P3** — gain de pureté modeste (p = 0,427/0,065), aucun gain de clé, aucune mesure du
   routage en aval ; option interprétabilité seulement.
4. **P5** — effet nul sur 6 tâches, AdaLin non testé, aucun protocole long ; ne pas rouvrir
   maintenant.
5. **P4** — aucun gain d'exactitude top-1 par construction, S = 1, recoupe un échec connu ;
   outil de confiance uniquement.

Le ratio brut `G/C` vaut 2,0 pour P1, P2, P3 et P5 ; le départage mécanique par I seul mettrait
P5 devant, mais son effet mesuré est nul. Je classe par intérêt réel de test. **Aucune des cinq
ne passe les portes dures comme couche à intégrer** : G ≤ 2 sans mesure cible PULSE, P2 a
B = FAIL en remplacement et Manque Insuffisant, P4 a S = 1 et R = 4. Ce sont donc des tests de
clarification, pas des feux verts d'intégration.

**Recommandation n°1 — P1 : réparer la mesure de version, puis sonde PULSE (diagnostic).**

- **Étape A (jouet, 1 thread, < 5 min, estimation) :** reprendre le protocole `keys10` du sprint
  (10 versions, 128 exemples train / 96 test par version, 3–5 graines 0–4) ; entraîner chaque tête
  **sur le train seul** et l'évaluer sur le test **disjoint** ; comparer Adam 250–300 pas, ridge et
  ridge+ReLU ; λ choisi sur le quart d'entraînement seulement ; aucun exemple de test dans
  l'entraînement. Rapport obligatoire : delta apparié, SE, p descriptif, graines gagnantes, et le
  contrôle 2 versions avec split propre. **Critère d'arrêt** : si ridge+ReLU ne bat pas Adam sur
  10 versions avec split propre (ou s'il reste sous Adam sur la tâche), on arrête ; le 0,997 actuel
  ne doit plus être cité.
- **Étape B (PULSE v6, seulement si A est positif et qu'une tâche/version réelle avec labels
  existe) :** extraire les états 48-D au point `KeyBridge` (ou `base.norm`), split train/val
  tenu à l'écart ; comparer sonde ridge+ReLU, Adam linéaire et sonde sur l'entrée brute ; vérifier
  la porte à 0 (`torch.equal`, écart 0,0), la causalité (perturber `x[t+1]` ne change pas les
  logits à `t`) et le 1 thread. Coût : 49,66 s pour 4 085 fenêtres, ≈ 47 s pour 500 k jetons,
  fit < 1 s → **< 5 min** pour la sonde. **Ne pas lancer** de fine-tune de 10 versions PULSE :
  coût non chiffré. Aucun gain d'intelligence ne peut être conclu d'une sonde seule.

**Recommandation n°2 — P2 : contrôle dense réduit puis A/B complet (coût/bpc).**

- **Étape A (palier 0, ~30 s) :** implémenter MoE et PKM ; corriger l'arithmétique PKM (4 224 MACs
  avec une projection, 6 528 avec deux) ; compter les paramètres exacts (`sum(p.numel())`) ;
  vérifier déterminisme 1 thread, 8 pas chronométrés vs adaptateur dense, RSS ; aucun bpc supposé.
- **Étape B (A/B complet, seulement si A est propre) :** bras = `d_mlp384` (référence), dense réduit
  h = 64 (6 256 p / 6 144 MACs), dense réduit h = 128 (12 464 p / 12 288 MACs), MoE (~32 300 p /
  ~13 056 MACs) et PKM (~16 200 p / ~4 224–6 528 MACs) ; **même point de départ** pour tous les bras
  (base sans adaptateur, ou réinit de l'adaptateur avec réchauffement identique déclaré) ; protocole
  v7 (600 pas conjoints + 800 pas couche seule), 3 graines (10 si l'effet attendu est < 0,005 bpc) ;
  bancs propres large/ext et `val_full` ; critère pré-enregistré : bpc ≤ +0,005 vs `d_mlp384` avec
  temps/pas ≤ 0,7×, ou bpc meilleur à temps égal ; sinon arrêt.
- **Coût** : 3 graines × 3 nouveaux bras × 1 400 pas × 0,5755 s/pas ≈ **2,0 h** (4 bras ≈ 2,7 h) ;
  10 graines ≈ **6,7–8,9 h** (hors évals ; multiplier par le ratio de temps mesuré). Si le budget
  est limité, ne tester d'abord que le contrôle dense h = 64 sur 3 graines : s'il égale MoE/PKM,
  la sparsité n'apporte rien. **Ne pas lancer** le test « pont gelé » du rapport : il ne remplace
  pas l'adaptateur.

**Ce qu'on jette :** P3 comme gain de reconnaissance (option interprétabilité seulement) ; P4
comme gain d'exactitude (confiance seulement) ; P5 en l'état (SNR nul, AdaLin non testé) ; le
chiffre 0,997/0,759 ; le nom FAAST comme preuve (c'est ridge + ReLU aléatoires) ; le test
≤ 5 min de P2 (pont gelé) et son calcul PKM de 6 530 MACs.

### 9.5 Sources du §9

- `freebuff/veille-couches-plasticite` @ `6f16e59` : `agents/veille-couches-plasticite/RAPPORT.md`
  (729 lignes), `code/proto.py`, `code/{bench,recon,run_sprint}.py` (blobs identiques à
  `freebuff/sprint-reconnaissance` @ `6dfa134`), `mesures/proto_{faast,sae,snr}.json`.
- Recalcul apparié (moyenne, SD, SE, t de Student bilatéral, p, graines gagnantes) sur ces JSON
  avec scipy 1.18.1, 1 thread, sans torch ; script temporaire supprimé après usage.
- `freebuff/sprint-reconnaissance` @ `ce9982f` (local, Suivi 2) : `RAPPORT.md` lignes 381–469
  (MLP 0,464/0,332 sur 10 versions ; porte de confiance 0,3 % / 97,8–100 %).
- Coûts et références : `freebuff/systeme-deux-phases` @ `9bfb92c` (0,5755 s/pas ; 0,454 s/pas
  socle ; 605 538 p ; adaptateur 469 722 p = 77,57 %) ; `freebuff/accelerateur-integration` @
  `30bb6c2` (4 085 fenêtres en 49,66 s) ; `freebuff/assemblage-v7-propre` @ `0b6a833` (`d_mlp384`
  642 978 p, bancs propres) ; `freebuff/moteur-ram` @ `4548dec` (machine).
- Références externes : celles du RAPPORT évalué (§3, §4, §5, §6, §8) ; non rouvertes ici. Les
  liens et le statut du code (officiel / absent) y sont détaillés ; ils ne remplacent pas les
  mesures internes ci-dessus.

---

## 10. Évaluation — veille « couches de raisonnement » (`freebuff/veille-couches-raisonnement` @ `744d980`)

### 10.0 Périmètre et méthode

- Objet : commit `744d980`, dossier `agents/veille-couches-raisonnement/` : `RAPPORT.md`
  (421 lignes), `src/proto_attn.py`, `src/proto_distill.py`, `src/couts.py`, `src/profile_temps.py`,
  `src/aggregate_proto.py`, `mesures/couts.json`, `profile_temps.json`,
  `proto_attn_attn_s{0,1}.json`, `proto_attn_loopmem_s0.json`, `proto_distill_s0.json`,
  `synthese_proto_attn.json`, `synthese_proto_loopmem.json`. Worktree propre à `744d980` ;
  aucune branche d'un autre agent modifiée.
- Recalcul apparié sur les JSON avec scipy 1.18.1 (t bilatéral, ddof = n−1), 1 thread, sans torch ;
  aucun réentraînement, aucun calcul lourd. Les contrôles sont les JSON commités
  `sprint-ponts/agents/sprint-ponts/mesures/arm_base384_s{0,1,2}.json` ; les journaux locaux
  `sprint-ponts/.../work/logs/` (non versionnés) servent uniquement à vérifier les premières pertes
  et les pertes finales.
- Références externes : celles du RAPPORT évalué (§8) ; non rouvertes ici. Les chiffres internes
  sont vérifiés dans le code et les JSON.
- **Aucune fuite train/test ni causalité cassée n'est trouvée dans les trois prototypes** : le
  masque d'attention est causal (`tril`, `proto_attn.py` 98–101), l'entraînement utilise seulement
  `data.train_ids` (`tokenizer.py` 485–497), et les bancs propres sont évalués séparément. En
  revanche, sept annonces chiffrées ou étiquetages sont faux ou imprécis (§10.1 D).

### 10.1 Vérification chiffrée (découpage, contrôle, causalité, coûts, MACs)

**A. Découpage, contrôle et validité**

| Point | Vérification (code + JSON) | Verdict |
|---|---|---|
| Découpage entraînement/test | 400 pas, lots 2801..3200, `token_batch(data, 8, 128, 2800+step, seed=seed)` ; `token_batch` lit `data.train_ids` / `train_lens` uniquement (`vendor/socle_e1/pulse/tokenizer.py` 474–497). Évaluation sur `work/clean/test_large_v3_clean.csv` (116 phrases, 4 207 jetons) et `test_ext_v6_clean.csv` (232 phrases, 10 818 jetons) et `val_sub256` (256 fenêtres). Aucun jeton de test dans les lots | **propre** |
| Contrôle apparié | `arm_base384_s{0,1,2}.json` : même `base_s{seed}.pt` (2 800 pas), même protocole (pont 384 seul, 400 pas, lots 2801..3200, lr 3e-3, AdamW wd 0,01, clip 1,0, 1 thread), mêmes bancs. Valeurs contrôle retrouvées : s0 1,8960998799 / 2,0544981849 / 1,9268931842 ; s1 1,8998236086 / 2,0573755896 / 1,9284670838 | **valide** |
| Init du pont | Dans le contrôle, `build_model(cfg)` appelle `torch.manual_seed(cfg.seed)` (`pulse/langue.py` 161–163), puis `PulseSprint` construit `DenseBridgeMLP`. Dans `PulseAttn`, le MLP est construit avant `torch.manual_seed(seed*7919+13)` réservé à l'attention (`proto_attn.py` 119–125) : même chemin RNG, même init MLP. Première perte contrôle s0 **3,5885513** (log local non versionné), attention s0 **3,5890596** (+0,000508, cohérent avec une porte d'attention à 0,1) ; s1 contrôle **3,6542630**, attention **3,6548374** (+0,000574) | **identique à la porte près** |
| Distillation | Enseignant = `sprint_base384_s0.pt` (contrôle s0, même init, mêmes 400 lots) ; élève = pont neuf, même init que le contrôle. Première perte totale 3,6297345 = CE ≈ 3,5885 + KL 0,0412 ; le gradient KL est bien actif (`if not kl.requires_grad: raise`, `proto_distill.py` 110–112). 1 graine | **contrôle valide ; test born-again seulement** |
| 2e passe DeltaNet | `DeltaNetMemory.forward` crée un état `zeros` à chaque appel (`vendor/socle_e1/pulse/memory.py` 70) : la 2e passe est une passe fraîche, pas un état persistant caché. Causalité OK | **proxy valide, pas la boucle entraînée** |
| Porte à 0 / causalité | Attention : masque causal et RoPE vérifiés dans le code ; mais porte initialisée à **0,1** (pas 0), aucun test unitaire de perturbation future dans le dossier. Loopmem : porte 0,1. MoE/SDM : non implémentés | **B = WARN** (pas de PASS bit-exact) |

**B. Résultats recalculés**

| Bras | n | Δ clean_large (moyenne ; graines gagnantes ; SE ; p) | Δ clean_ext (moyenne ; gagnantes ; SE ; p) | Δ val_sub256 (moyenne ; gagnantes ; SE ; p) | Entraînement vs contrôle | Total ; RSS |
|---|---:|---|---|---|---|---|
| Attention causale | 2 | **+0,000755** ; 0/2 ; SE 0,000421 ; p = 0,324 | **−0,000238** ; 1/2 ; SE 0,000290 ; p = 0,563 | **−0,000565** ; 2/2 ; SE 0,000119 ; p = 0,132 | 270,608 s contre 271,485 s (×0,997) | 147,002 + 149,525 s ; 0,591–0,592 GiB |
| 2e passe DeltaNet | 1 | **−0,000083** | **−0,000142** | **+0,000008** | 223,083 s contre 146,856 s (**+51,9 %**, ×1,519) | 239,485 s ; 0,601 GiB |
| Distillation born-again | 1 | **+0,000225** | **+0,000084** | **−0,000314** | 218,445 s contre 146,856 s (**+48,7 %**, ×1,487) | 231,529 s ; 0,607 GiB |

- Attention, deltas par graine (recalculés depuis les JSON) : clean_large s0 **+0,0003343**, s1
  **+0,0011764** ; clean_ext s0 **−0,0005284**, s1 **+0,0000521** ; val s0 **−0,0006843**, s1
  **−0,0004457**. Tous les chiffres du RAPPORT §4.1 sont retrouvés.
- Portes après 400 pas : attention |g| moyen 0,0551 (s0) et 0,0502 (s1), init 0,1 ; loopmem |g|
  moyen 0,01914, init 0,1 → l'optimiseur réduit la contribution de la greffe. Chiffres vérifiés.
- Loopmem et distillation : les deltas du RAPPORT §4.2–4.3 sont retrouvés au chiffre près ; le CE
  final de l'élève est 3,459422 (`proto_distill_s0.json`).
- Puissance : le contrôle sur 3 graines a un écart-type inter-graines de **0,004215** (clean_large),
  **0,005577** (clean_ext) et **0,002482** (val_sub256) ; l'écart seeds 0–1 est 0,003725 / 0,002877 /
  0,001574. Le RAPPORT écrit « ±0,002–0,003 » : c'est optimiste d'un facteur ~2 sur clean_ext. Avec
  n = 2 (attention) et n = 1 (loopmem, distillation), les p avec df = 1 sont descriptifs et ne
  prouvent rien ; tous les deltas mesurés (< 0,001 bpc) sont 3 à 6 fois sous l'écart-type du
  contrôle. « Nul » signifie ici **non détecté**, pas « prouvé nul ». L'auteur l'écrit lui-même
  (§4.4) : c'est correct.

**C. Coûts, paramètres et MACs**

| Annonce | Recalcul | Statut |
|---|---|---|
| Socle 605 538 p ; adaptateur 469 722 p = 77,57 % ; pont 384 = 37 440 p ; v7 = 642 978 p | Identique dans `couts.json` et les JSON d'armes ; part adaptateur MACs 77,74 % | **tient** |
| Attention +9 312 p, total 652 290 p | 3×48×48 (6 912) + 48×48 (2 304) + biais sortie 48 + porte 48 = **9 312** ; 605 538 + 37 440 + 9 312 = **652 290** | **tient** |
| Attention +21 552 MACs/jeton = +3,4 % de v7 | 6 912 + 12 288 (QK/AV à L=128) + 2 304 + 48 = **21 552** ; v7 = 597 955,5 + 36 864 = **634 819,5** ; 21 552/634 819,5 = **+3,395 %** (×1,034) ; +3,604 % sur le socle | **tient** |
| Attention : +8,6 ms et ×1,13 sur le forward | `profile_temps.json` : full_v7 **171,510 ms**, full_v7_attn **193,476 ms** → **×1,128** et **+21,966 ms**. Les 8,622 ms sont le coût isolé de `attn_bridge` (`stage_ms`), pas le surcoût du forward complet | **×1,13 tient ; « +8,6 ms » est faux comme surcoût complet** |
| Loopmem : forward ×1,46 « 2e passe DeltaNet après le pont » | `profile_temps.py` 108–117 : `full_v7_loop_mem2` fait `base.memory(h)` **deux fois avant le MLP** (donc DeltaNet + n-gramme), alors que `proto_attn.py` 145 fait `memory.delta(h)` **après le MLP**. 251,158/171,510 = ×1,464 : le chiffre est juste pour le profil, mais ce n'est pas le bras testé ni « après le pont ». Le coût forward du vrai `loopmem` n'est pas isolé. Le +51,9 % d'entraînement, lui, est mesuré sur le vrai bras | **chiffre mal étiqueté** |
| Loopmem +48 p, total 643 026 p ; gate 0,01914 | 48 p ; total vérifié ; 223,083 s / 146,856 s = ×1,519 | **tient** |
| Distillation : 0 p inférence, +1 forward enseignant, +49 % entraînement | 642 978 p ; 218,445/146,856 = ×1,487 (+48,7 %) ; KL finale 0,001734 ; premier total 3,6297 = CE 3,5885 + KL 0,0412 | **tient** |
| MoE : +56 836 p (94 276 p), +57 k, total 699 814 p (+8,8 %) | 5 × 18 816 + routeur 196 = **94 276** p ; 94 276 − 37 440 = **56 836** ; 56 836/642 978 = **+8,84 %** ; 642 978 + 56 836 = **699 814** p. Mais 18 816 = `97h + 192` inclut LayerNorm 96 + porte 48 **par expert** ; avec 5 MLP simples (97h + 48 = 18 672) + une LN 96 + une porte 48 + routeur 196 = **93 700 p** (delta 56 260, total 699 238). L'écart de 576 p vient de la structure ; `sum(p.numel())` obligatoire à l'implémentation | **ordre de grandeur OK ; comptage à fixer** |
| MoE top-1 : FLOPs constants, +196 MACs/jeton | experts partagé + top-1 = 2 × 18 432 = 36 864 MACs = pont dense ; routeur 48×4 = **192** MACs (196 p avec biais) ; total 37 056, soit +192 MACs/jeton = **+0,03 %** de v7 | **tient** |
| MoE top-2 : +18 432 MACs (+2,9 %), **+131 k params (+20 %)** | +18 432 MACs = +2,9 % de v7 : **tient**. Avec E = 4, top-2 ne change **aucun** paramètre (seuls les MACs changent) ; +131 k correspond à **E = 8** (8×18 816 + partagé + routeur). L'annonce top-2 est fausse pour E = 4 | **MACs OK ; +131 k p faux** |
| SDM/PKM : état 49 152 valeurs (×85,3), 0,19 Mo, ~+8 900 p, ~9–10 k MACs | 4×1 024×12 = **49 152** valeurs = 196 608 o = 0,1875 Mio fp32 ; 49 152/576 = **85,33** ; params 1 536 + 2 304 + 2 304 + 392 + 2 352 + 48 = **8 936** p (+1,39 % de 642 978) ; MACs 1 536 (scores) + 384 (lecture/écriture) + 4 608 (q/v) + 2 304 (sortie) + 392 (α/β) + 48 (porte) = **9 272** (+1,46 % de v7) ; ×2 pour le backward non compté ; wall ×1,05–1,2 **estimé**, non mesuré | **arithmétique OK ; temps non mesuré** |
| Distillation : CE finale contrôle 3,4597 | Le log local du contrôle s0 donne **3,459428** ; l'élève 3,459422. Le 3,4597 du RAPPORT §4.3 est une coquille (aucune source ne le donne) | **coquille** |
| Temps d'entraînement attention « identique » 270,6 vs 271,5 s | Sommes exactes : 134,069 + 136,539 = 270,608 s ; 146,856 + 124,629 = 271,485 s. Mais le contrôle varie de 118,309 (s2) à 146,856 s (s0), soit +24 % selon la charge machine : l'égalité des sommes n'est pas une preuve d'absence de surcoût ; le ×1,13 du forward est la mesure fiable | **arithmétique OK ; conclusion fragile** |

**D. Erreurs, faux chiffres et étiquetages à corriger**

1. **« E1 : 0/200 suites exactes »** : faux. E1 est la tâche de copie (longueur fixe 33,
   tête de copie) ; sans mécanisme dédié elle plafonne à **0,833** de génération libre, et avec la
   tête de copie positionnelle elle atteint **1,000** (`socle-e1` @ `5278dd3`, `RAPPORT.md` 38–39,
   `docs/RESULTS.md`). Le **0/200** appartient au banc de suites exactes de 4 jetons BPE
   (E14–E18 : 200 segments de validation, continuation exacte de 4 jetons) ; le top-1 position 1 de
   2,5–6,0 % et les 0/200 sont dans `docs/LANGUE14.md` à `LANGUE18.md`. La faiblesse de contenu est
   réelle, mais la cible et le futur « banc identique à E1 » sont mal nommés : le banc sensible est
   celui des 200 segments de E14–E18, pas E1.
2. **« +8,6 ms » pour l'attention** : c'est le coût isolé du module ; le forward complet augmente
   de **+21,966 ms** (×1,128). Le ×1,13 est correct, le +8,6 ms ne l'est pas comme surcoût total.
3. **Loopmem « 2e passe DeltaNet après le pont = ×1,46 »** : le profil mesure **deux passes de
   `base.memory` complètes avant le MLP** (DeltaNet + n-gramme), pas la 2e passe DeltaNet après le
   pont. Le bras testé ajoute `memory.delta` après le MLP ; son coût forward propre n'a pas été
   mesuré. Seul le +51,9 % d'entraînement est mesuré sur le bras réel.
4. **« première perte sans attention identique au contrôle commité (3,588551) »** : la valeur est
   exacte dans le log local `work/logs/sprint_base384_s0.jsonl` (3,5885513) mais **absente des JSON
   commités** (`arm_base384_s0.json` n'a pas de `first_step_loss`). À dire : « log local non
   versionné », pas « contrôle commité ».
5. **MoE top-2 : +131 k p** : faux pour E = 4 ; top-2 ne change pas les paramètres. +131 k
   correspond à E = 8. Le total 94 276 p suppose une LayerNorm et une porte par expert ; compter
   exactement à l'implémentation.
6. **CE contrôle 3,4597** : le log local donne 3,459428 ; coquille sans impact sur le résultat.
7. **« bruit inter-graines ±0,002–0,003 »** : les écarts-types 3 graines du contrôle sont
   0,00248 (val), 0,00422 (clean_large), 0,00558 (clean_ext). Corriger à ±0,0025–0,0056 ; cela ne
   change pas la conclusion (deltas < 0,001 non interprétables), mais évite de sous-estimer le bruit.

### 10.2 Notation des cinq propositions avec la grille

| # | Proposition | G | C | M | F | B | I | R | S | Manque | P = G/C | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Pont d'attention causale multi-tête | 2 | 2 | 1 | 2 | WARN | 2 | 4 | 2 | Partiel | 1,0 | **Rejeter en l'état** ; test de clarification n°3 sur le bon banc |
| 2 | Sparse Delta Memory / PKM | 2 | 2 | 1 | 2 | WARN | 4 | 4 | 2 | Insuffisant | 1,0 | **Rejeter en l'état** ; pas de code CPU, pas de calcul PULSE |
| 3 | Boucle du mixer + profondeur adaptative | 2 | 3 | 1 | 2 | WARN | 4 | 4 | 2 | Partiel | 0,67 | **Rejeter en l'état** ; proxy nul, coût ×1,5, adaptatif non testé |
| 4 | MoE fin sur le pont | 2 | 2 | 1 | 1 | WARN | 3 | 4 | 2 | Partiel | 1,0 | **Rejeter en l'état** ; test de clarification n°1 |
| 5 | Auto-distillation progressive / EMA | 2 | 1 inf. / 3 entr. | 1 | 2 | WARN | 2 | 4 | 2 | Partiel | 2,0 inf. / 0,67 entr. | **Rejeter en l'état** ; born-again nul, progressif/EMA non testé |

Notes communes : G = 2 partout car aucun gain cible mesuré sur PULSE (au mieux un proxy, souvent nul) ;
C = 2 pour l'attention (forward ×1,13 mesuré ; pas de médiane 3 lots), pour SDM (wall ×1,05–1,2
estimé) et pour MoE (+192 MACs top-1 mais dispatch ×1,05–1,2 estimé) ; C = 3 pour la boucle
(entraînement ×1,519 mesuré) ; C = 1 à l'inférence pour la distillation mais 3 à l'entraînement
(×1,487 mesuré). M = 1 partout (poids et état négligeables ; RSS mesuré seulement pour les trois
prototypes, 0,59–0,61 GiB). F = 2 pour un test complet 2–12 h (attention conjointe 3 graines ≈
4,3 h ; SDM et boucle ; distillation progressive/EMA), F = 1 pour le test court MoE 3 graines
< 20 min. S = 2 (arXiv + code officiel ; les références externes ne sont pas rouvertes ici).
**Aucune des cinq ne passe les portes dures comme couche à intégrer** : G ≤ 2 sans mesure cible,
R = 4 partout, et SDM a Manque Insuffisant. Ce sont des tests de clarification, pas des feux verts.

**Bilan en une phrase** : aucune des cinq n'est invalide par une fuite ou une non-causalité ; P1
(attention) est **fragile** (nul non concluant, justification E1 fausse), P4 (MoE) est **fragile
mais testable** (non testé, arithmétique top-2 fausse), P2 (SDM) est **incomplète** (pas de code
CPU, pas de mesure), P3 (boucle) et P5 (distillation) sont **rejetées en l'état** (proxy nul, coût,
version réelle non testée). Les seules annonces **invalides** sont les sept points du §10.1 D.

**P1 — Pont d'attention causale multi-tête (9 312 p).**

- **Tient** : arithmétique des paramètres et des MACs (21 552 MACs, +3,4 % de v7) ; masque causal
  et RoPE dans le code ; protocole et contrôle appariés valides ; aucune fuite test ; vitesse
  forward ×1,128 mesurée ; les six valeurs par graine et les agrégats du RAPPORT sont exacts ;
  l'auteur reconnaît n = 2 et « rien n'est prouvé ».
- **Ne tient pas** : aucun gain sur le critère principal (clean_ext −0,000238, p = 0,56, 1/2),
  dégradation sur clean_large (+0,000755, 0/2), val −0,000565 (2/2, p = 0,13) : les trois
  directions se contredisent et tout est sous le bruit du contrôle. p avec df = 1 non
  interprétable. Porte initialisée à 0,1 (pas de bit-exact), pas de test de causalité exécuté.
  La justification « E1 : 0/200 » est fausse (§10.1 D1), la cible de copie doit être le banc
  4 jetons E14–E18 ou un banc neuf. Le +8,6 ms est faux comme surcoût complet. Le test court
  (2 graines, 400 pas gelés) ne teste ni la copie ni l'apprentissage conjoint : il ne condamne
  pas l'idée, mais il ne la soutient pas non plus.
- **Sur PULSE** : le seul test sensible est conjoint, avec le bon banc : 3 graines × ≥ 4 000 pas
  × 0,5755 s/pas × 1,13 ≈ **2,2 h par bras** ; deux bras ≈ **4,3 h** (hors évals). C'est un
  investissement lourd pour G = 2 sans aucun signal BPC ; à ne faire que si un objectif copie/
  rappel est explicitement prioritaire. Coût : voir §10.4.

**P2 — Sparse Delta Memory / PKM (état 49 152, ~8 936 p).**

- **Tient** : le diagnostic de la mémoire (576 valeurs) et le calcul d'état (49 152, ×85,3,
  0,19 Mo fp32) ; les paramètres ~8 936 et les MACs ~9 272 (+1,46 % de v7) sont cohérents ;
  les risques sont honnêtement listés (avantage long contexte hors 128, code CUDA-only, licence
  CC-BY-NC 4.0, cases mortes, effets mixtes publiés).
- **Ne tient pas** : ce n'est **pas testable en l'état** sur ce PC (pas de code CPU, pas de JSON,
  pas de porte 0, pas de test causal, pas de temps mesuré) ; le ×1,05–1,2 est une estimation ;
  le test PULSE proposé à 2 graines × 400 pas coûte en réalité ~5,5–6,5 min avec le surcoût
  d'adressage (les contrôles seuls prennent déjà 4,5 min d'entraînement pour 2 graines, 5,3 min
  avec leurs évals), donc dépasse 5 min et reste très sous-puissant ; le protocole gelé 400 pas est structurellement inadapté (les clés
  n'ont pas le temps de se répartir, l'auteur le reconnaît). « ×1,01–1,02 » en FLOPs est juste,
  mais le coût réel CPU de `topk`/`gather`/`scatter` sur 1 024 cases n'est pas mesuré.
- **Ce qu'il faudrait / coût** : voir §10.3 (implémentation CPU + test synthétique, puis test
  PULSE) ; aucun calcul PULSE n'est justifié avant un test synthétique positif.

**P3 — Boucle du mixer + profondeur adaptative.**

- **Tient** : DeltaNet réinitialise son état à chaque appel, donc la 2e passe est une vraie passe
  fraîche ; +48 p ; entraînement mesuré ×1,519 (+51,9 %) ; porte apprise 0,019 ; l'auteur écrit
  lui-même que le test ne valide pas la version entraînée avec porte d'arrêt et supervision.
- **Ne tient pas** : le bras testé n'est **pas** la proposition (pas de bloc partagé entraîné, pas
  de `step_emb`, pas de porte d'arrêt, pas de supervision profonde, pas de BPTT) ; c'est un proxy
  à 1 graine, effet nul (|Δ| ≤ 0,00015) ; le ×1,46 du profil est mal étiqueté et porte sur un
  graphe différent (§10.1 D3) ; l'optimiseur réduit la porte à 0,019 ; l'échec du raffineur de
  profondeur E1/E4 (+1,6 point pour une cible de +5, boucle retirée) reste un antécédent proche ;
  le coût mural ×1,5 même avec un seul passage DeltaNet gelé rend la boucle coûteuse avant même
  l'optimisation chunkwise.
- **Sur PULSE** : un test réel exige un bloc partagé entraîné, 3 graines, ≥ 4 000 pas, BPTT
  complet : 3 × 4 000 × 0,5755 × ~1,5 ≈ **2,9 h par bras** (hors contrôle), soit ~5,8 h pour
  deux bras ; à ne pas lancer avant d'avoir chunké DeltaNet et montré un gain sur un proxy plus
  fidèle. Rejet en l'état.

**P4 — MoE fin sur le pont (94 276 p revendiqués, ~93 700–94 276 p selon structure).**

- **Tient** : top-1 à FLOPs quasi constants (36 864 + 192 MACs, +0,03 % de v7) ; +18 432 MACs
  (+2,9 %) pour top-2 ; paramètres +8,8 % (56 836 p sur 642 978, total 699 814 p) ; insertion
  simple à la place de `self.mlp` ; perte d'équilibrage λ_lb = 0,01 ; risque de routage et
  d'échelle à 600 k correctement signalé ; c'est la proposition la plus simple à tester.
- **Ne tient pas** : aucun code ni JSON ; `+131 k p` en top-2 est faux pour E = 4 (§10.1 C) ;
  le comptage 94 276 p suppose LN + porte par expert ; pas de porte 0 ni de test causal ;
  le test proposé à 2 graines × 400 pas est ~5–6,5 min avec le dispatch (pas garanti ≤ 5 min) et
  n = 2 ne peut rien conclure ; 400 pas gelés laissent peu de temps au routeur pour se spécialiser ;
  AXONE a déjà montré qu'un pont épars coûteux ne bat pas un MLP dense 384 (ici le MoE est bien
  plus petit, mais le risque de coût de dispatch est réel).
- **Ce qu'il faudrait / coût** : voir §10.3 ; c'est le test de clarification n°1.

**P5 — Auto-distillation progressive / EMA.**

- **Tient** : zéro paramètre et zéro coût à l'inférence ; enseignant = contrôle s0, élève de même
  init ; gradient KL actif et vérifié dans le code ; +48,7 % d'entraînement mesuré ; résultat
  born-again nul sur les bancs propres (clean_large +0,000225, clean_ext +0,000084,
  val −0,000314) ; correction du bug `no_grad` documentée.
- **Ne tient pas** : seul le born-again 400 pas a été testé, à 1 graine ; ce n'est ni le
  progressif ni l'EMA de la proposition ; l'enseignant est un pont de même taille entraîné sur
  les **mêmes 400 lots** que l'élève, donc très corrélé ; aucun test long ; la variante EMA
  exige un run dédié 2 × 4 000 pas, 3 graines, que le RAPPORT renvoie après le run lourd ;
  G = 2 sans cible PULSE. Le zéro coût d'inférence ne compense pas +49 % d'entraînement sans gain.
- **Sur PULSE** : test EMA 3 graines × 4 000 pas × 0,5755 × ~1,35 ≈ **2,6 h par bras** ;
  progressif 2 passes ≈ **3,8 h par bras** ; à rouvrir seulement si un budget long existe et que
  le run 100 M jetons montre une limite de signal. Rejet en l'état.

### 10.3 Ce qu'il faudrait pour tester les deux non testées (coût projeté sur le socle v6)

Base de projection : 1 thread, 0,5755 s/pas pour le modèle complet (`systeme-deux-phases` @
`9bfb92c`), contrôle `base384` 400 pas mesuré à 146,856 / 124,629 / 118,309 s selon la graine
(§10.1), soit ~2,0–2,5 min par graine ; évaluations et installation en plus (~8–20 s par bras).
Les coûts sont des projections, marquées comme telles ; aucun de ces runs n'a été lancé ici.

| Prop. | Étape | Ce qu'il faut / protocole exact | Coût projeté |
|---|---|---|---|
| **MoE pont** | Palier 0 | Écrire `MoEBridge` : expert partagé 48→192→48 + 4 experts 48→192→48, routeur `Linear(48,4)` top-1, `λ_lb = 0,01`, LN + porte 48 init 0,1 (comme `base384`), `sum(p.numel())` affiché, test porte 0 vs PULSE de base (`torch.equal`), causalité `x[t+1]` → aucun logit à `t` ne change, gradient non nul, 2 + 8 pas chronométrés ; 1 thread | ~1–2 min (hors écriture du module) |
| **MoE pont** | Pré-filtre 3 graines | Contrôle `arm_base384_s{0,1,2}.json` ; bras `MoEBridge` vs `base384`, socle `base_s{seed}.pt` gelé, 400 pas, lots 2801..3200, batch 8, seq 128, lr 3e-3, AdamW wd 0,01, clip 1,0 ; bancs clean_large, clean_ext, val_sub256. **Seuil go pré-enregistré** : Δ clean_ext ≤ −0,001 bpc, ≥ 2/3 graines meilleures, tous les experts utilisés (pas d'effondrement du routeur) ; sinon stop | **7–10 min** (3 graines ; 2 graines ~5–6,5 min, sous-puissant) |
| **MoE pont** | Confirmation | Si go : 10 graines × 400 pas, même protocole ; revendication seulement si Δ ≤ −0,001 bpc, ≥ 8/10 graines meilleures, cohérent sur clean_large et val_sub256 | **~23–28 min** |
| **MoE pont** | Test complet (si confirmation) | Protocole v7 : 600 pas conjoints + 800 pas pont seul, 3 graines, 1 400 pas ; contrôle `d_mlp384` déjà mesuré avec ce protocole (`assemblage-v7-propre` @ `0b6a833`) ; multiplier par le surcoût dispatch mesuré (1,05–1,2 supposé) | **42–48 min par bras** (3 graines) ; 10 graines ≈ **2,4–2,7 h par bras** |
| **SDM/PKM** | 0. Implémentation CPU | Écrire `SDMBridge` (4 têtes, `d_k = d_v = 12`, N = 1 024 cases, k = 4, clés-produit 2×32×6, lecture softmax, écriture delta gated, sortie + porte 48 init 0,1) ~80–120 lignes PyTorch ; test d'équivalence numérique sur N = 16 ; vérifier déterminisme 1 thread, `topk`/`gather`/`scatter`, porte 0 et causalité. Le code officiel est CUDA/Triton/Linux, licence CC-BY-NC 4.0 : inutilisable ici | Développement non budgété en calcul ; **pas de run PULSE avant ce palier** |
| **SDM/PKM** | 1. Test synthétique de rappel | 8 paires clé→valeur dans 128 jetons, prédire la valeur quand la clé réapparaît ; comparer `DeltaNetMemory` (état 576) à `SDMBridge` (état 49 152), même `d_model = 48` ; 3 graines, 200 pas ; accuracy top-1 aux positions requête ; seuil pré-enregistré : ≥ +5 points et ≥ 2/3 graines (proposition) | **~2–3 min** (estimation de l'auteur, non mesurée) |
| **SDM/PKM** | 2. Pré-filtre PULSE | Seulement si le synthétique est positif : `SDMBridge` résiduel après `memory` (avant le pont dense) vs `base384`, 3 graines × 400 pas, même protocole que ci-dessus ; le surcoût `topk`/`gather` CPU n'est pas mesuré (×1,05–1,2 supposé) ; 2 graines = ~5,5–6,5 min, donc **hors budget 5 min** et sous-puissant | **~7,5–9,5 min** (3 graines) |
| **SDM/PKM** | 3. Test complet | Si go : 3 graines × 1 400 pas, protocole v7, bras SDM vs `d_mlp384` ; remplacer `memory.delta` dans le socle exigerait un réentraînement complet du socle (2 800 pas ou plus, non budgété) et n'est pas justifié à L = 128 avant un signal synthétique | **42–48 min par bras** (3 graines) ; 10 graines ≈ **2,4–2,7 h par bras** ; remplacement mémoire = non budgété |

- Les deux tests à 2 graines (MoE ~5–6,5 min, SDM ~5,5–6,5 min) dépassent ou frisent les 5 min une
  fois le dispatch/`topk` et les évaluations ajoutés ; aucun ne peut conclure avec n = 2. Le
  protocole §3 plafonne à 60 pas ; ces runs à 400 pas sont donc des pré-filtres, pas des tests
  complets.
- MoE est le seul des deux à ne demander ni nouveau banc ni nouvelle donnée : même contrôle, même
  protocole, un module à écrire. SDM demande d'abord une implémentation CPU et un test synthétique.

### 10.4 Classement global des deux chercheurs réunis et tests prioritaires

Tableau global (C1 = `veille-couches-plasticite` @ `6f16e59`, §9 ; C2 =
`veille-couches-raisonnement` @ `744d980`, §10). Le classement ordonne la **valeur du prochain test**
(réponse falsifiable sur PULSE, coût, mécanisme neuf), pas le seul ratio P : plusieurs idées à
P = 2,0 sont déjà mesurées nulles ou sans cible.

| Rang | Idée | G/C/P | Établi / manquant | Décision |
|---:|---|---|---|---|
| 1 | **C2-P4 MoE fin sur le pont** | 2/2/**1,0** | Non testé ; module simple, FLOPs constants, contrôle existant ; comptage à corriger | **Test de clarification n°1** — 3 graines ~7–10 min |
| 2 | **C1-P2 PKM/MoE à la place de l'adaptateur** | 2/1/**2,0** | Hypothèse ; 77,6 % des paramètres ; test 5 min invalide ; B = FAIL en remplacement | **Test de clarification n°2** si budget 2–3 h ; contrôle dense h = 64/128 obligatoire |
| 3 | **C2-P1 Attention causale** | 2/2/**1,0** | n = 2 nul sur BPC ; cible copie réelle mais banc E1 mal cité ; forward ×1,13 | **Test de clarification n°3** seulement sur le bon banc (E14–E18) et en conjoint (~4,3 h deux bras) |
| 4 | **C2-P2 SDM/PKM** | 2/2/**1,0** | Non testé ; pas de code CPU ; avantage long contexte hors L = 128 | **Rejeter en l'état** ; test synthétique après implémentation CPU uniquement |
| 5 | **C1-P1 Tête à poids rapides** | 2/1/**2,0** | 0,997 invalide (fuite) ; tâche 0,802 < Adam 0,816 ; coût faible | **Diagnostic optionnel** (10 versions propres, < 5 min) ; pas un gain d'intelligence |
| 6 | **C1-P3 SAE TopK** | 2/1/**2,0** | Pureté p = 0,427/0,065 ; aucun gain de clé ; sous Adam | **Rejeter comme gain de reconnaissance** ; interprétabilité seulement |
| 7 | **C2-P5 Auto-distillation** | 2/1 inf./3 entr. | Born-again n = 1 nul ; progressif/EMA non testés ; +49 % entraînement | **Rejeter en l'état** ; rouvrir avec budget long seulement |
| 8 | **C2-P3 Boucle du mixer** | 2/3/**0,67** | Proxy n = 1 nul ; ×1,52 entraînement ; adaptatif non testé ; échec E1/E4 proche | **Rejeter en l'état** ; chunkwise DeltaNet d'abord |
| 9 | **C1-P5 SNR + AdaLin** | 2/1/**2,0** | SNR nul sur 6 tâches ; AdaLin non testé ; pas de flux long | **Rejeter en l'état** |
| 10 | **C1-P4 Calibration post-hoc** | 1/1/**1,0** | Aucun gain top-1 par construction ; S = 1 ; ECE/NLL non mesurés | **Rejeter comme gain** ; outil de confiance seulement |

**Liste finale — 2 à 3 tests à faire en priorité (tous des tests de clarification, aucune intégration) :**

1. **C2-P4 — MoE fin sur le pont (priorité 1, le moins cher).**
   - **Protocole** : §10.3 ligne « MoE pont » ; `MoEBridge` (partagé + 4 experts 48→192→48,
     routeur 48→4 top-1, λ_lb = 0,01, porte 48 init 0,1), comptage exact, porte 0 bit-exacte vs
     PULSE de base, causalité, déterminisme 1 thread ; contrôle `arm_base384_s{0,1,2}.json` ;
     socle gelé, 400 pas, lots 2801..3200, lr 3e-3, wd 0,01, clip 1,0 ; 3 graines ; bancs
     clean_large et clean_ext et val_sub256. **Critère d'arrêt** : Δ clean_ext ≤ −0,001 bpc avec
     ≥ 2/3 graines meilleures et experts tous utilisés ; sinon rejet du MoE pont (ou renvoi avec
     la charge du routeur comme diagnostic). Si go : 10 graines (~25 min) ; puis test complet
     1 400 pas (42–48 min/bras).
   - **Coût** : palier 0 ~1–2 min ; pré-filtre 3 graines **7–10 min** ; 10 graines **23–28 min** ;
     test complet **42–48 min/bras** (3 graines). Commande prévue : script à écrire sur le harnais
     de `proto_attn.py`, `python src/proto_moe.py --seed {0,1,2} --steps 400`.
   - **Ce que ce n'est pas** : ni un test top-2 (commencer top-1), ni une preuve à 3 graines ;
     le +131 k p top-2 doit disparaître du rapport du chercheur.

2. **C1-P2 — PKM/MoE à la place de l'adaptateur (priorité 2, si budget 2–3 h).**
   - **Pourquoi** : l'adaptateur reste **77,57 % des paramètres** et **77,74 % des MACs**
     (469 722 p, 464 832 MACs) ; c'est le seul levier de coût structurel proposé par les deux
     chercheurs. Mais c'est une compression de 3,6–4,0×, pas un budget réinvesti.
   - **Protocole** (§9.4, complété) : palier 0 ≈ 30 s (paramètres exacts, porte 0, déterminisme,
     8 pas chronométrés) ; puis A/B complet, même point de départ déclaré pour tous les bras,
     contrôles denses réduits **h = 64** (MLP 6 256 p / 6 144 MACs) et **h = 128** (12 464 p /
     12 288 MACs), MoE ~32 300 p, PKM ~16 200 p ; protocole v7 (600 pas conjoints + 800 pas
     couche seule), 3 graines, bancs propres large/ext et val_full. **Critère pré-enregistré** :
     bpc ≤ +0,005 vs `d_mlp384` avec temps/pas ≤ 0,7×, ou bpc meilleur à temps égal ; sinon arrêt.
     Ne pas lancer le test « pont gelé » de 5 min du chercheur : il ne remplace pas l'adaptateur et
     ses bras ne sont pas appariés.
   - **Coût** : 3 graines × 3–4 nouveaux bras × 1 400 pas × 0,5755 s/pas ≈ **2,0–2,7 h** ;
     10 graines ≈ **6,7–8,9 h** (hors évals, multiplier par le ratio de temps mesuré).
     Si le budget est plus petit : commencer par le seul contrôle dense **h = 64** sur 3 graines
     (~40 min) ; s'il égale MoE/PKM, la sparsité n'apporte rien.

3. **C2-P1 — Attention causale sur le bon banc (priorité 3, conditionnelle).**
   - **Pourquoi** : c'est le seul mécanisme qui attaque le rappel par contenu ; le test BPC à
     n = 2 était aveugle (socle gelé, 400 pas, sous-puissant) et ne doit pas servir de verdict.
   - **Protocole exact** : corriger la cible — banc de **200 segments de validation** avec
     continuation exacte de 4 jetons BPE (E14–E18, `socle-e1` @ `5278dd3`, 0/200), plus bancs
     propres large/ext ; **pas E1** (tâche de copie séparée : 0,833 sans mécanisme, 1,000 avec
     tête de copie positionnelle). Si des poids attention sont disponibles, les évaluer d'abord
     sur ce banc (minutes) ; sinon entraîner conjointement socle + pont 384 + attention
     (porte 48 à 0 pour l'identité bit-exacte, ou déclarer 0,1), 3 graines × ≥ 4 000 pas, même
     protocole pour le contrôle apparié sans attention ; mesurer suites exactes, top-1 p1 et
     clean_large/clean_ext. **Critère** : gain de suites exactes ≥ 5 points et/ou top-1 p1
     ≥ +5 points, avec bpc non dégradé ; sinon rejet.
   - **Coût** : 3 graines × 4 000 pas × 0,5755 × 1,13 ≈ **2,2 h par bras** ; deux bras ≈ **4,3 h**
     (hors évals). C'est le test le plus cher des trois pour le signal le plus incertain ; ne le
     lancer qu'après 1 (et 2 si possible), ou si l'objectif copie devient prioritaire.

**Ce qu'on ne refait pas maintenant** : le test attention 2 graines × 400 pas sur BPC ; le test
SDM/PKM sur PULSE sans code CPU ni synthétique ; la boucle `loopmem` comme si elle testait la
profondeur adaptative ; la distillation born-again comme si elle testait le progressif/EMA ; le
test « pont gelé » de remplacement d'adaptateur ; le chiffre 0,997 de la tête rapide ; le 0/200
attribué à E1 ; le +8,6 ms de l'attention ; le ×1,46 « après le pont » ; le +131 k p top-2 ;
le « contrôle commité » 3,588551 (c'est un log local).

### 10.5 Sources du §10

- `freebuff/veille-couches-raisonnement` @ `744d980` : `agents/veille-couches-raisonnement/RAPPORT.md`
  (421 lignes), `src/{proto_attn,proto_distill,couts,profile_temps,aggregate_proto}.py`,
  `mesures/{couts,profile_temps,proto_attn_attn_s0,proto_attn_attn_s1,proto_attn_loopmem_s0,proto_distill_s0,synthese_proto_attn,synthese_proto_loopmem}.json`.
- Contrôles et code du socle : `sprint-ponts/agents/sprint-ponts/mesures/arm_base384_s{0,1,2}.json` ;
  `src/train_sprint.py` (37–100), `src/common.py` (84–103), `vendor/socle_e1/pulse/langue.py`
  (161–163), `vendor/socle_e1/pulse/tokenizer.py` (474–497), `vendor/socle_e1/pulse/memory.py`
  (35–90) ; journaux locaux non versionnés `work/logs/sprint_base384_s{0,1,2}.jsonl` (première
  perte et CE finale). Enseignant de distillation déclaré : `work/full/sprint_base384_s0.pt`.
- Recalcul apparié (moyenne, SD, SE, t de Student bilatéral df = n−1, p descriptif, graines
  gagnantes) sur ces JSON avec scipy 1.18.1, 1 thread, sans torch ; script temporaire supprimé
  après usage. Aucun réentraînement.
- Correction E1 / 0/200 : `freebuff/socle-e1` @ `5278dd3`, `agents/socle-e1/RAPPORT.md` (37–50),
  `docs/RESULTS.md` (E1), `docs/LANGUE14.md` à `docs/LANGUE18.md` (banc de 200 segments,
  0/200 suites exactes de 4 jetons).
- Coûts et références : `freebuff/systeme-deux-phases` @ `9bfb92c` (0,5755 s/pas ; 0,454 s/pas
  socle ; 605 538 p ; adaptateur 469 722 p = 77,57 %) ; `freebuff/assemblage-v7-propre` @
  `0b6a833` (`d_mlp384` 642 978 p, bancs propres, protocole v7) ; `freebuff/accelerateur-integration`
  @ `30bb6c2` (évaluation 4 085 fenêtres) ; `freebuff/moteur-ram` @ `4548dec` (machine).
- Références externes : celles du RAPPORT évalué (§8) ; non rouvertes ici. Les liens et le statut
  du code officiel (CUDA-only pour SDM, pas de code pour MixerLoop/MoD) y sont détaillés ; ils ne
  remplacent pas les mesures internes ci-dessus.
