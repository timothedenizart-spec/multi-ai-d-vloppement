# SG-JEPA exécution — couche, tests, mesure 50 pas, mini-essai

Branche : `freebuff/sg-jepa-exec` — dossier `agents/sg-jepa-exec/` (créé depuis
`freebuff/sg-jepa-conception`, commit `5ebf4ed`). Aucun poids, corpus brut ni `__pycache__`
dans le commit. Le run palier 2 (`work10/.../run_palier2`) n'a pas été touché.

## 1. Ce qui est implémenté

| fichier | rôle |
|---|---|
| `src/sgjepa_model.py` | `WordEncoder` (LayerNorm48 + 48→256→256 = **78 432 p**), `ActionGravityEncoder` (Conv1d(40→128,k=3)+SiLU+Linear(128→256) = **48 512 p**), `GRUPredictor` (2 couches résiduelles largeur 128, prep 512→128 + GRU(128→128), in 256→128, out 128→256 = **395 392 p**), `Injector` (Linear 256→48 + porte 48 init **0,0 exactement** = **12 384 p**), `PulseSGJEPA` avec injection après `emb + memory`, reste du socle inchangé. |
| `src/sgjepa_loss.py` | `rollout_loss` (K=4, γ=0,9, pondéré γ^(k−1)), `composition_loss` (composition, inverse, non-commutativité à charnière), `SIGReg` (256 projections aléatoires, 17 nœuds, Epps–Pulley trapézoïdal). |
| `src/actions.py` | 16 actions one-hot, gravité 24 one-hot (relation 8 + famille 8 + registre 4 + schéma 4), tables de composition/inverse, mapping des lignes du banc. |
| `src/sgjepa_data.py` | Chargement du banc avec sha256 vérifié (`61e0f5e7…`), découpage tokens BPE → mots + pooling `s_w`, paires texte/cible du banc, splits G1/G2/G3 (`assets/splits_gravite.json`), contrôle d'étanchéité indépendant 8-grammes. |
| `src/train_sgjepa.py` | Boucle réutilisable phase A conjointe (600 pas, lots 3601..4200, lr socle 1,5e-3 / couche 3e-3) puis phase B socle gelé (800 pas, lots 2801..3600, lr couche 3e-3), AdamW wd 0,01, clip 1,0, graine, reprise exacte, garde 5,80 Gio, drapeau `--accel` désactivé par défaut, JSON par run. Perte : `CE_LM + 1,0·L_rollout (corpus K=4 + paires banc) + 0,5·L_comp + 0,18·SIGReg`. |
| `src/eval_sgjepa.py` | bpc `val_full` / `val_sub256` / bancs propres large (116 ph., 4 207 jetons) et externe (232 ph., 10 818 jetons) avec le même protocole que v7 ; retrieval exact des tâches logiques, sondes linéaires (catégorie, ordre, temps, négation), composition/inverse/non-commutativité, splits G1/G2/G3. |
| `src/bench_50pas.py` | Mesure réelle 50 pas par config dans un processus fils isolé : `ctrl`, `d_mlp384`, `sgjepa_gru` × sans/avec accélérateur bit-exact ; vérifie l'accélérateur sur 10 pas avant usage. |
| `src/test_sgjepa.py` | 10 tests exécutés, sortie `mesures/tests.json`. |
| `src/accelerateur.py` | Copie de l'accélérateur bit-exact de `freebuff/accelerateur-integration` (drapeau, désactivé par défaut). |
| `vendor/socle_e1/pulse/` | Socle P.U.L.S.E. réel copié de `assemblage-v7` (inchangé). |
| `assets/` | Banc logique (sha256 vérifié), tokeniseur BPE, `splits_gravite.json`. Données non commitées lues dans l'espace de travail : `fresh/agents/assemblage-v6/work/{e10_tok.pt,train.txt,val.txt,clean/*.csv}` et `repo/agents/assemblage-v7/work/base/base_s*.pt` (sha256 des bancs propres `db247058…` / `c56cb312…` et de train/val `1372c826…` / `84903d80…` vérifiés par `sha256sum`). |

### Écarts par rapport au PLAN (signalés)

1. **Nom de branche/dossier** : `freebuff/sg-jepa-exec` / `agents/sg-jepa-exec/` comme demandé
   dans la consigne (le PLAN §6 nommait `sg-jepa-exec-code`).
2. **Prédicteurs SSM et Transformer non implémentés** : seul le GRU (référence) tourne réellement ;
   `PulseSGJEPA` refuse les autres variantes. C'est le seul prédicteur demandé par le rappel de
   mission ; SSM/Transformer restent à faire pour la variante du protocole §5.1.
3. **Composition/inverse** : la condition composée est encodée par la séquence
   `[cond(T1), cond(T2)]` passée dans la Conv1d(k=3), donc l'ordre compte ; l'inverse utilise
   `[cond(T), cond(inverse)]` (ou la même action pour la négation, involution). L'id 15
   `composition` est réservé mais l'encodage séquentiel porte la composition.
4. **G3** : le banc n'a qu'une gravité `ordre_svo` (45 lignes, dont 30 altérées étiquetées
   `altere`) ; G3 = les 30 lignes `altere`, donc le train ne contient que des lignes `correct`.
   Le retrieval G3 est sans objet (`ordre` n'a pas de cible) et la sonde binaire G3 n'est pas
   calculable (une seule classe dans le train). G1 = 238 lignes, G2 = 20, G3 = 30, train = 236,
   disjoints (0 fuite).
5. **Coût réel** : l'hypothèse « +15 à +30 % par pas » est **fausse** sur cette implémentation
   mesurée : +121 % (référence) et +136,8 % (accéléré), voir §3.
6. **Diagnostic 4-grammes** : mon contrôle indépendant donne 351/461 phrases (texte seul) et
   363/461 en incluant la cible, contre 358/461 dans la conception ; les 8-grammes sont bien à
   zéro (train et `val_sub256`).

## 2. Tests exécutés — `python src/test_sgjepa.py` → `mesures/tests.json`

Résultat : **10/10 OK**. Commande : `cd sg-jepa-exec/agents/sg-jepa-exec && python src/test_sgjepa.py`.

| test | résultat mesuré |
|---|---|
| `gate_zero_logits_bitexact` | écart max logits socle vs SG-JEPA = **0,0** (`torch.equal=True`), `gate=48` paramètres tous à 0, lot réel pas 3601 (8×128, 78 mots max) |
| `parametres_exacts` | base 605 538 + encodeur mot 78 432 + action/gravité 48 512 + GRU 395 392 + pont 12 384 = couche **534 720**, total **1 140 258** = chiffrage |
| `determinisme` | 2 runs neufs même graine/pas : perte `4.515581130981445` égale au bit, hash modèle `6bb21c979b4cf9c9` identique |
| `reprise_checkpoint` | continu 2 pas vs checkpoint pas 1 + reprise : perte pas 2 `4.501752853393555` égale, hash `ece2ff19e0438626` identique |
| `socle_sans_couche_identique` | un pas socle seul vs wrapper à porte 0 (CE seule, couche gelée) : perte `3.5056684017181396`, norme gradient `0,4630020558834076`, hash base `b5d80b237df9f1e4` identiques |
| `pertes_comp_sigreg` | SIGReg = `0,17852` > 0, gradient vers z `2,547` ; `L_rollout` gradient `1,945` ; `L_comp` réel sur prédicteur : `0,125539 → 0,001602` en 40 itérations, gradient initial `71,35` |
| `gradient_couche` | après 2 pas réels, gradient non nul dans les 4 modules (word encoder 78 432 élem., action 37 632, prédicteur 395 392, injecteur 12 384) ; `‖gate‖=0,0346` |
| `anti_fuite_n_grammes` | contrôle indépendant : **0** 8-gramme dans train, **0** dans `val_sub256` ; 4-grammes texte seul 351/461 ; splits sans chevauchement (G1∩G2∩G3∩train = 0) |
| `banc_sha256` | `61e0f5e7eb67bc958043e0ccf561f0a37a92318cb761ef005d32a1e48547581a`, 524 lignes |
| `eval_smoke` | évaluation bpc (8 fenêtres) + logique complète tourne sur modèle neuf, sha banc OK |

## 3. Mesure réelle 50 pas — `python src/bench_50pas.py` → `mesures/bench_50pas.json`

Protocole : socle `base_s0`, lot 8×128, 1 thread, 2 pas d'échauffement puis 50 pas mesurés
(lots 3601..3652, graine 0), un processus fils isolé par configuration, 1 seul processus lourd
à la fois. Accélérateur vérifié **bit-exact sur 10 pas réels** pour `ctrl`, `d_mlp384` et
`sgjepa_gru` : pertes identiques et hash modèle identique, `max_diff=0,0` dans les 3 cas.

| config | paramètres comptés | médiane ms/pas | moyenne | p90 | total 50 pas | pic RSS |
|---|---:|---:|---:|---:|---:|---:|
| `ctrl_ref` | 605 538 | **398,86** | 405,34 | 423,54 | 20,27 s | 0,498 GiB |
| `d_mlp384_ref` | 642 978 | 408,42 | 416,94 | 451,29 | 20,85 s | 0,503 GiB |
| `sgjepa_gru_ref` | **1 140 258** | **881,62** | 881,18 | 923,18 | 44,06 s | **0,577 GiB** |
| `ctrl_acc` | 605 538 | 332,49 | 336,86 | 351,74 | 16,84 s | 0,490 GiB |
| `d_mlp384_acc` | 642 978 | 348,11 | 348,52 | 362,56 | 17,43 s | 0,505 GiB |
| `sgjepa_gru_acc` | 1 140 258 | 787,50 | 794,91 | 835,84 | 39,75 s | 0,570 GiB |

Ratios mesurés : `sgjepa_ref/ctrl_ref = 2,210` (**+121,0 %**) ; `sgjepa_acc/ctrl_acc = 2,368`
(**+136,8 %**) ; accélérateur sur ctrl = 0,834 (1,20× plus rapide), sur SG-JEPA = 0,893 (1,12×).
`d_mlp384_ref/ctrl_ref = 1,024`. **Hypothèse « +15 à +30 % » corrigée** : dans cette
implémentation, la couche coûte environ **+0,47 s par pas joint** (pooling mots + encodeur,
rollout K=4, paires banc, L_comp, SIGReg, banque de latents du banc). Le pic RSS mesuré
(0,577 GiB) est très en dessous de l'estimation 1,0–1,3 GiB.

Conséquence pour l'agent 2 (estimation dérivée des mesures, pas un run) : un pas joint
~0,88 s réf (~0,79 s accéléré) et un pas gelé mesuré sur le mini-essai ~0,57 s (10 pas =
5,66 s) → environ **16 min/graine** pour 600+800 pas sans accélérateur (~14–15 min avec),
soit ~48 min pour 3 graines d'un bras complet, avant évaluation. Le budget PLAN de
12,9 min/graine est donc dépassé d'environ 25 %.

## 4. Mini-essai réel de bout en bout — `mesures/mini_run.json`

Commande : `python src/train_sgjepa.py --arm sgjepa_gru --seed 0 --joint-steps 30 --frozen-steps 10 --log-every 5 --ckpt-every 10 --out mesures/mini_run.json --log work/logs/mini_run.jsonl`

- 30 pas conjoints (lots 3601..3630) + 10 pas socle gelé (lots 2801..2810) = **40 pas réels**,
  32,1 s, pic RSS **0,576 GiB**, aucune perte NaN/inf, aucune erreur.
- Conjoint : perte totale `4,5176` (pas 1) → `3,9717` (pas 30) ; `CE_LM` ~3,51–3,69 ;
  `rollout_corpus` 0,0287 → 0,1981 ; `rollout_bank` ~0,02–0,035 ; `L_comp` ~0,024–0,049 ;
  `SIGReg` 5,18 → 1,08 ; `‖gate‖` 0 → 0,279.
- Gelé : perte `3,9552` (pas 1) → `4,1244` (pas 10), `‖gate‖` 0,379, gradients couche seulement.
- Évaluation de contrôle sur le checkpoint du mini-essai (`python src/eval_sgjepa.py --variant
  sgjepa_gru --checkpoint work/checkpoints/sgjepa_gru_s0.pt --max-windows 16 --out
  mesures/eval_mini.json`) : le pipeline complet tourne (bpc `val_full` 16 fenêtres = 1,9919,
  `val_sub256` = 1,9229, banc large = 1,8927, externe = 2,0481 ; retrieval global 0,031,
  G1 0,033, G2 0,10 ; composition MSE 0,00424, inverse 0,0707, non-comm 0,00279 ; sondes
  internes catégorie 0,111, ordre/temps/négation 1,0 sur ces lignes). **Aucune prétention de
  qualité** : 40 pas ne suffisent pas, ce sont des sorties de contrôle du code.

## 5. Ce qui marche / ce qui ne marche pas / ce qui reste

- **Marche** : couche réelle sur le socle réel, paramètres exacts, porte 0 bit-exacte,
  déterminisme, reprise exacte, non-régression socle, gradients dans toutes les composantes,
  pertes calculables/différentiables et décroissantes sur mini-essai, accélérateur bit-exact
  activable par `--accel`, entraînement conjoint + gelé sans NaN, évaluation bpc/logique.
- **Ne marche pas / limite** : variantes SSM/Transformer absentes ; sonde G3 non calculable
  avec le banc actuel (une seule classe `correct` dans le train après retrait des `altere`) ;
  le coût par pas dépasse l'hypothèse du PLAN.
- **Reste pour l'agent de lancement (`sg-jepa-exec-runs`)** :
  1. Créer sa branche depuis `freebuff/sg-jepa-exec` et copier/vérifier les données non
     commitées (train.txt, val.txt, e10_tok.pt, CSV propres verif-v2) — sha256 déjà contrôlés
     ici côté espace de travail.
  2. Lancer d'abord `ctrl`, `d_mlp384`, `sgjepa_gru` graines 0,1,2 (9 runs), au plus 2 workers,
     1 thread, garde 5,80 Gio, sans toucher au palier 2. Chaque run :
     `python src/train_sgjepa.py --arm <arm> --seed <s> --joint-steps 600 --frozen-steps 800 --ckpt work/checkpoints/<arm>_s<s>.pt --log work/logs/<arm>_s<s>.jsonl --out mesures/runs/<arm>_s<s>.json`
     (`--arm ctrl` ne fait pas la phase gelée avec ce script ; pour `ctrl` et `d_mlp384`,
     utiliser la boucle v7 déjà validée ou ajouter un mode ctrl/dmlp — le script
     `bench_50pas.py` contient les pas réels `ctrl` et `d_mlp384`, à extraire en boucle de run
     avec reprise si besoin). `--accel` peut être ajouté après vérification bit-exacte (déjà
     faite ici sur 10 pas pour les 3 configurations).
  3. Évaluer chaque checkpoint par `python src/eval_sgjepa.py --variant sgjepa_gru --seed <s>
     --checkpoint <ckpt> --out mesures/eval_<arm>_s<s>.json` (bpc complet sans
     `--max-windows`), puis agréger (moyennes ± écart-type, deltas appariés, verdict §5.4).
  4. Prévoir ~16 min/graine pour SG-JEPA (et ~10 min/graine pour ctrl/d_mlp d'après v7) ;
     reprendre sur checkpoint toutes les 50–100 pas en cas de coupure de tour ; si le tour de
     2 h s'arrête, noter le pas courant et le JSON de progression.
  5. Si la variante SSM/Transformer ou une sonde G3 binaire est exigée avant publication,
     les implémenter dans une branche dédiée (ne pas modifier la conception ici).
