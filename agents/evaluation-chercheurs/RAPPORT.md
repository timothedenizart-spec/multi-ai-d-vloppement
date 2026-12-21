# Évaluation des propositions de couches — grille, références et protocole

- Date : 21 décembre 2026.
- Branche : `freebuff/evaluation-chercheurs` (créée depuis `freebuff/assemblage-v7-propre`, `0b6a833`).
- Dossier : `agents/evaluation-chercheurs/`.
- Statut : **grille prête ; évaluation rétrospective du sprint reconnaissance ajoutée au §8 ; en attente des propositions**.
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

- Grille : **prête** ; évaluation du sprint reconnaissance : **§8**.
- Propositions des deux chercheurs : **0 reçue**.
- Calculs lancés : **aucun calcul lourd** ; seul un recalcul statistique sur JSON (sans torch, 1 thread)
  a été exécuté pour le §8. Tranche lourde en cours non touchée ; aucune branche d'un autre agent modifiée.
- Commit : seul `agents/evaluation-chercheurs/RAPPORT.md` est modifié ; aucun poids, aucun `__pycache__`.
- J'attends les propositions des chercheurs. Pour chacune : notation avec la grille, ce qui tient et
  ce qui ne tient pas, classement `G/C`, et au maximum 2 ou 3 recommandations de test avec la
  commande exacte.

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
