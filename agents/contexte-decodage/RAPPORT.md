# Rapport contexte-decodage — MTP récurrent + décodage spéculatif auto-vérifié

Branche `freebuff/contexte-decodage`, depuis `freebuff/assemblage-v6` (`6259629`).
Tous les chiffres viennent des JSON commités dans `mesures/` (`arm_*_s*.json`,
`decode_s*.json`, `resume_ctx.json`), produits par les commandes de `launch.sh`
exécutées sur ce PC Windows (Python 3.12, torch 2.15.0+cpu, 1 thread par processus,
garde mémoire 5,80 Gio).

## Piste (5 lignes)

1. Le socle P.U.L.S.E. (605 538 p, seq 128) décode un jeton par passe complète : la
   mémoire récurrente DeltaNet reboucle sur toute la longueur à chaque jeton
   (~39 jetons/s mesurés en glouton sur CPU, 1 thread).
2. J'ajoute un objectif **multi-jetons (MTP)** : une tête récurrente partagée
   (14 448 p, +2,39 %) prédit 3 jetons futurs à partir de l'état caché `h_t` et du
   jeton précédent, en réutilisant `emb`, `norm`, `head` et `aux_scale` du socle.
3. Au décodage, la tête **propose** des brouillons et le socle les **vérifie** ;
   seuls les jetons acceptés sont émis, le premier désaccord est corrigé par le socle.
   Deux variantes mesurées : deux passes par tour (vérification puis brouillon, 4
   brouillons dont 1 par le socle) et roulement en une passe (style EAGLE : les
   brouillons suivants partent de l'état caché de la passe de vérification).
4. Ce n'est pas un pont sur les logits : la distribution décodée est exactement celle
   du socle (sortie gloutonne identique jeton à jeton, vérifiée sur les 3 graines et
   les 2 variantes), et la tête n'entre pas dans le calcul de la bpc.
5. À budget égal (ordre B : 600 pas conjoints + 800 pas tête seule, mêmes graines,
   lots et lr), je compare bpc, exactitude top-1, jetons/s et pic RSS au contrôle
   socle seul et à la référence v6 retenue (MLP dense 384 seul). J'ajoute l'ablation
   `mtp_detach` (perte MTP stop-gradient vers le socle, y compris `emb`/`norm`/`head`)
   pour séparer l'effet d'entraînement de l'effet tête.

## Ce qui a été repris de la recherche

Voir `notes/RECHERCHE.md`. En bref : MTP séquentiel partagé de DeepSeek-V3 (tête
récurrente légère, poids `emb`/`head`/`norm` partagés, `λ_MTP = 0,3`), EAGLE (brouillon
autorégressif dans l'espace des états cachés à partir de `h_t` + embedding du jeton,
roulement sur la passe de vérification), vérification spéculative gloutonne exacte.
Écartés : Medusa à têtes indépendantes (moins adapté à un état récurrent partagé),
cache KV / compression de contexte / attention longue fenêtre (le socle n'a ni
attention ni positionnement, sa mémoire récurrente est déjà de taille fixe, seq 128).

## Protocole

- **Socles** : `base_s0..2.pt` (2 800 pas, lr 2e-3, lot 64), copiés de
  `assemblage-v7/work/base` (même `e10_tok.pt`, sha256 du test externe vérifié :
  `1ee1481996335e327ba8a84088218603fc75c02f763a1427f05c20d96c6fe4c8`).
- **Ordre B** : conjoint 600 pas (batchs 3601..4200, lr socle 1,5e-3, lr tête/MLP
  3e-3) puis 800 pas tête/MLP seule (batchs 2801..3600, socle gelé, lr 3e-3),
  AdamW wd 0,01, clip 1,0, λ_MTP = 0,3.
- **Bras** (3 graines chacun, 12 entraînements complets) :
  - `ctrl` : socle seul, 600 pas, CE_LM (605 538 p).
  - `ref` : référence v6 retenue = `DenseBridgeMLP 48→384→48` seul, sans clé ni
    mémoire, CE_LM (642 978 p, +37 440).
  - `mtp` : socle + `MTPHead` (depth 3, hidden 96, 14 448 p ; total 619 986 p),
    perte conjointe `CE_LM + 0,3·CE_MTP` puis `CE_MTP` seul.
  - `mtp_detach` : même tête et même calendrier que `mtp`, mais la perte MTP est
    stop-gradient vers tout le socle (emb/norm/head/adaptateur) ; le socle reçoit
    donc exactement le gradient CE_LM du contrôle.
- **Bancs** : `val_full` (toutes les fenêtres de val.txt), `val_sub256`, `test40`
  (40 phrases), test élargi v3 (275 phrases / 24 827 tokens), test externe v6
  (462 phrases / 40 620 tokens), bpc et exactitude top-1 des jetons réels.
- **Décodage** : 8 prompts fixes (32 jetons, tirés des premières lignes de
  `test_large_v3.csv`) × 48 jetons générés = 384 jetons par bras et par graine,
  batch 1, 1 thread. Mesure du temps mural (perf_counter) et du temps CPU
  (process_time, robuste à la charge des autres agents), 3 graines ; contrôle
  d'égalité exacte avec le glouton du même modèle ; taux d'acceptation par brouillon,
  jetons par tour, pic RSS.
- **Statistiques** : deltas appariés par graine (X − Y), SE = écart-type ddof=1 / √n,
  t bilatéral Student df = n−1, p bilatéral ; 3 graines minimum. Avec n = 3, les
  p-values sont descriptives.

## Résultats

### 1. Qualité (moyenne ± écart-type sur 3 graines)

| bras | params | val_full bpc | test40 bpc | test élargi bpc | test externe bpc | top-1 val | top-1 ext |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ctrl` | 605 538 | 1,921774 ± 0,005226 | 2,165541 ± 0,015151 | 1,940689 ± 0,008875 | 1,908649 ± 0,004928 | 0,263999 | 0,256417 |
| `ref` (v6, MLP384) | 642 978 | 1,910571 ± 0,004566 | 2,145957 ± 0,012602 | 1,929808 ± 0,006941 | 1,898113 ± 0,004241 | 0,268508 | 0,260528 |
| `mtp` (conjoint) | 619 986 | 1,925415 ± 0,003986 | 2,160910 ± 0,019645 | 1,943507 ± 0,006717 | 1,912125 ± 0,002686 | 0,263161 | 0,256007 |
| `mtp_detach` | 619 986 | 1,921774 ± 0,005226 | 2,165541 ± 0,015151 | 1,940689 ± 0,008875 | 1,908649 ± 0,004928 | 0,263999 | 0,256417 |

`mtp_detach` est identique à `ctrl` au chiffre près (au-delà de 6 décimales) sur tous
les bancs et toutes les graines : la branche MTP ne touche pas l'inférence du socle.

### 2. Deltas appariés (X − Y ; bpc plus bas = mieux, top-1 plus haut = mieux)

| comparaison | métrique | delta moyen | SE | graines gagnantes | t | p |
|---|---|---:|---:|---:|---:|---:|
| `mtp − ctrl` | val_full bpc | +0,003640 | 0,001065 | 0/3 | +3,42 | 0,076 |
| | test40 bpc | −0,004631 | 0,002717 | 3/3 | −1,70 | 0,230 |
| | test élargi bpc | +0,002819 | 0,001652 | 0/3 | +1,71 | 0,230 |
| | test externe bpc | +0,003476 | 0,001356 | 0/3 | +2,56 | 0,124 |
| | top-1 val_full | −0,000838 | 0,000037 | 0/3 | −22,44 | 0,0020 |
| | top-1 ext | −0,000410 | 0,000245 | 0/3 | −1,68 | 0,236 |
| `ref − ctrl` | val_full bpc | −0,011204 | 0,000453 | 3/3 | −24,72 | 0,0016 |
| | test40 bpc | −0,019584 | 0,001473 | 3/3 | −13,30 | 0,0056 |
| | test élargi bpc | −0,010881 | 0,001212 | 3/3 | −8,97 | 0,0122 |
| | test externe bpc | −0,010536 | 0,000593 | 3/3 | −17,77 | 0,0032 |
| | top-1 val_full | +0,004509 | 0,000062 | 3/3 | +73,20 | 0,00019 |
| `mtp − ref` | val_full bpc | +0,014844 | 0,000623 | 0/3 | +23,84 | 0,0018 |
| | test40 bpc | +0,014953 | 0,004121 | 0/3 | +3,63 | 0,068 |
| | test élargi bpc | +0,013700 | 0,000565 | 0/3 | +24,24 | 0,0017 |
| | test externe bpc | +0,014012 | 0,000899 | 0/3 | +15,59 | 0,0041 |
| | top-1 val_full | −0,005347 | 0,000046 | 0/3 | −115,25 | 7,5e-5 |
| `mtp_detach − ctrl` | tous bancs | +0,000000 | 0,000000 | — | 0,00 | 1 |
| `mtp_detach − mtp` | val_full bpc | −0,003640 | 0,001065 | 3/3 | −3,42 | 0,076 |
| | test élargi bpc | −0,002819 | 0,001652 | 3/3 | −1,71 | 0,230 |
| | test externe bpc | −0,003476 | 0,001356 | 3/3 | −2,56 | 0,124 |
| | top-1 val_full | +0,000838 | 0,000037 | 3/3 | +22,44 | 0,0020 |
| `mtp_detach − ref` | val_full bpc | +0,011204 | 0,000453 | 0/3 | +24,72 | 0,0016 |
| | test externe bpc | +0,010536 | 0,000593 | 0/3 | +17,77 | 0,0032 |

### 3. Décodage (moyenne sur 3 graines, 384 jetons/bras/graine, 1 thread)

Temps mural (jetons/s) et temps CPU (jetons/s, process_time) ; `spec2` = deux passes
par tour, `roll` = roulement une passe.

| bras | mode | jetons/s mural | jetons/s CPU | acc./brouillon | jetons/tour | vitesse vs propre glouton (CPU) | égalité exacte |
|---|---|---:|---:|---:|---:|---:|---|
| `ctrl` | glouton | 39,23 ± 0,67 | 41,26 ± 0,59 | — | — | 1,00 | — |
| `ref` | glouton | 36,43 ± 2,29 | 40,70 ± 0,77 | — | — | 0,99 | — |
| `mtp` | glouton | 36,40 ± 3,97 | 41,03 ± 1,29 | — | — | 1,00 | — |
| `mtp` | `spec2` | 42,09 ± 1,34 | 47,08 ± 2,43 | 0,376 | 2,46 | ×1,148 | oui (3/3) |
| `mtp` | `roll` | 57,63 ± 17,14 | 63,09 ± 13,75 | 0,257 | 1,76 | ×1,538 | oui (3/3) |
| `mtp_detach` | glouton | 37,87 ± 2,63 | 41,70 ± 0,22 | — | — | 1,00 | — |
| `mtp_detach` | `spec2` | 44,14 ± 3,55 | 47,65 ± 4,92 | 0,380 | 2,46 | ×1,143 | oui (3/3) |
| `mtp_detach` | `roll` | 49,15 ± 9,94 | 57,03 ± 7,59 | 0,194 | 1,57 | ×1,368 | oui (3/3) |

Deltas appariés des jetons/s :

| comparaison | murale (delta, SE, gagnantes, t, p) | CPU (delta, SE, gagnantes, t, p) |
|---|---|---|
| `mtp spec2 − ctrl glouton` | +2,86, SE 0,72, 3/3, t 4,00, p 0,057 | +5,81, SE 1,45, 3/3, t 4,00, p 0,057 |
| `mtp roll − ctrl glouton` | +18,40, SE 9,72, 3/3, t 1,89, p 0,199 | +21,83, SE 8,01, 3/3, t 2,72, p 0,113 |
| `mtp spec2 − ref glouton` | +5,66, SE 1,98, 3/3, t 2,86, p 0,103 | +6,38, SE 1,33, 3/3, t 4,79, p 0,041 |
| `mtp roll − ref glouton` | +21,20, SE 8,61, 3/3, t 2,46, p 0,133 | +22,39, SE 8,18, 3/3, t 2,74, p 0,112 |
| `ref glouton − ctrl glouton` | −2,80, SE 1,26, 0/3, t −2,21, p 0,157 | −0,57, SE 0,17, 0/3, t −3,26, p 0,082 |
| `mtp spec2 − propre glouton` | +5,70, SE 3,05, 3/3, t 1,87, p 0,203 | +6,04, SE 1,75, 3/3, t 3,46, p 0,074 |
| `mtp roll − propre glouton` | +21,24, SE 9,02, 3/3, t 2,35, p 0,143 | +22,06, SE 7,95, 3/3, t 2,77, p 0,109 |
| `mtp_detach spec2 − ctrl glouton` | +4,91, SE 1,97, 3/3, t 2,49, p 0,130 | +6,39, SE 3,05, 3/3, t 2,09, p 0,172 |
| `mtp_detach roll − ctrl glouton` | +9,92, SE 5,84, 3/3, t 1,70, p 0,232 | +15,77, SE 4,64, 3/3, t 3,40, p 0,077 |

Détail par graine (mural / CPU, jetons/s) :

| graine | ctrl glouton | ref glouton | mtp glouton | mtp spec2 | mtp roll | detach glouton | detach spec2 | detach roll |
|---|---|---|---|---|---|---|---|---|
| 0 | 39,78 / 40,69 | 35,19 / 40,16 | 31,93 / 39,64 | 43,52 / 48,67 | 52,20 / 57,42 | 34,78 / 41,51 | 47,77 / 52,97 | 41,38 / 58,24 |
| 1 | 38,48 / 41,87 | 35,03 / 41,58 | 37,74 / 42,15 | 41,88 / 48,28 | 43,87 / 53,08 | 39,36 / 41,94 | 43,97 / 46,72 | 45,45 / 48,86 |
| 2 | 39,43 / 41,23 | 39,08 / 40,35 | 39,52 / 41,30 | 40,88 / 44,28 | 76,84 / 78,77 | 39,46 / 41,65 | 40,67 / 43,27 | 60,61 / 64,00 |

L'écart mural entre le même socle (`ctrl` vs `mtp` glouton) montre la charge des autres
agents sur le PC ; d'où la mesure CPU en complément. Le premier passage du banc
avant correction avait un décalage d'un jeton dans le roulement (sur-comptage de
tokens acceptés) ; le bug est corrigé (`processed = base_pos + acc`) et tous les
chiffres ci-dessus viennent du banc relancé après correction.

### 4. Mémoire

| bras | pic RSS entraînement (Gio) | pic RSS décodage (Gio) |
|---|---:|---:|
| `ctrl` | 1,082 ± 0,054 | 0,299 |
| `ref` | 1,067 ± 0,149 | 0,300 |
| `mtp` | 1,040 ± 0,115 | 0,301 |
| `mtp_detach` | 1,104 ± 0,002 | 0,301 |

Garde 5,80 Gio jamais approchée ; aucun déclenchement. `mtp − ctrl` en décodage :
+0,0017 Gio (SE 0,0013, p 0,33).

## Ce qui n'a pas marché

- **Aucun gain bpc avec MTP** : le bras conjoint dégrade `val_full` (+0,00364, 0/3,
  p 0,076), le test élargi (+0,00282) et le test externe (+0,00348, 0/3, p 0,124) par
  rapport au contrôle, avec une perte significative sur `val_sub256` (+0,00454,
  p 0,032). Seul `test40` bouge dans l'autre sens (−0,00463, 3/3, p 0,23), banc
  le plus petit (40 phrases).
- **L'ablation `mtp_detach`** confirme que c'est l'entraînement conjoint qui coûte :
  sans gradient MTP vers le socle, la bpc est identique au contrôle ; mais elle reste
  ~0,011 bpc derrière la référence v6 (`ref`), sur les 4 bancs (0/3, p ≤ 0,006 sauf
  test40 p 0,068). La tête MTP ne compense donc pas le pont MLP384.
- **Gain de décodage réel mais modeste** : en deux passes, seul ~15 % de jetons/s en
  plus (le socle vérifie une séquence plus longue et la passe brouillon s'ajoute) ;
  le roulement en une passe monte à ~1,5× en temps CPU (+54 % sur `mtp`, +37 % sur
  `mtp_detach`), mais avec une forte variance inter-graines (acceptation 18–40 % par
  brouillon selon la graine, p = 0,11 contre le contrôle, 3/3 graines). Sur CPU, le
  coût du contrôle n'est pas dominé par le nombre de passes de la même façon que sur
  GPU : la vérification d'une séquence plus longue coûte presque une passe complète.
- **La référence v6 ralentit le glouton** d'environ 0,57 jetons/s CPU (−1,4 %, p 0,08)
  du fait des 37 440 paramètres supplémentaires du pont.

## Limites

- 3 graines seulement (p-values descriptives, df = 2) ; le pré-enregistrement v6
  demandait 10 graines, impossible ici en budget machine partagé.
- Test élargi v3 : fuite de recouvrement d'entraînement de 0,56 % connue (vérifiée par
  l'agent assemblage) ; les conclusions externes reposent surtout sur le test externe
  v6 (sha256 vérifié, 462 phrases / 40 620 tokens).
- Banc de décodage : 8 prompts × 48 jetons, domaine unique (`test_large_v3`), seq 80
  au plus, batch 1 ; charge des autres agents → temps mural bruité, temps CPU ajouté
  a posteriori et banc relancé.
- Le roulement n'a été testé qu'avec un seul brouillon glouton par pas de tête (pas
  d'arbre EAGLE-2/Medusa), profondeur 3 fixe, λ = 0,3 non exploré.

## Verdict : **partiel**

Le traitement du **décodage** est réel et vérifié : le socle décode exactement la même
sortie gloutonne en acceptant des brouillons MTP (égalité jeton à jeton 3/3 graines,
2 variantes), avec un gain mesuré de ~15 % (deux passes) à ~54 % (roulement, CPU) de
jetons/s sur le bras MTP, soit ~1,5× le glouton du même modèle, et un surcoût mémoire
nul (~1,7 Mio). En revanche, la piste **n'améliore pas la qualité** : MTP conjoint
perd ~0,0036 bpc sur val/test externe face au contrôle et reste ~0,014 bpc derrière
la référence v6 ; l'ablation détachée garde la bpc du contrôle mais reste ~0,011
derrière v6. Le gain combiné n'atteint pas la référence v6 sur la qualité, et le
gain de vitesse reste sous le seuil de signification à 3 graines face au contrôle
(p ≈ 0,11 en CPU) même s'il est gagnant sur 3/3 graines.

## Reste / pistes suivantes

- Tester le roulement avec des brouillons en arbre (EAGLE-2) et une tête plus large /
  profondeur 2–5, et balayer λ_MTP.
- Implémenter un cache d'état récurrent incrémental (DeltaNet) : mêmes logits, mais
  supprime le recalcul des positions passées et multiplierait le gain du spéculatif
  sans coût qualité ; non fait ici.
- Combiner MTP et pont MLP384 (référence v6) à budget égal, et évaluer sur des
  générations > 128 jetons.
- Passer à 5–10 graines pour trancher le gain de vitesse et le delta bpc test40.
