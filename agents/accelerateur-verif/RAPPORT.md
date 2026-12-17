# Vérification indépendante des deux couches « accélérateur » (17 décembre 2026)

Branches vérifiées :
- `freebuff/accelerateur-conception` — commit `7c1f8b4a584ffe2e406dd425ca444de50d40a643` (`agents/accelerateur-conception/`).
- `freebuff/accelerateur-exec` — commit `875d6b50a6ebcb6854a461fcfabd676325af1f12` (`agents/accelerateur-exec/`).

Travail : branche `freebuff/accelerateur-verif`, dossier `agents/accelerateur-verif/` (scripts, mesures JSON/CSV, ce rapport).
Machine : Windows, Python 3.12.10, torch 2.15.0+cpu, 1 thread (`torch.set_num_threads(1)`, `OMP/OPENBLAS/MKL_NUM_THREADS=1`), 8 CPU logiques, 16,7 Go de RAM totale (~6,2 Go disponibles), PC partagé avec le run « palier 2 » et d'autres entraînements. Aucun de ces processus n'a été touché ; un seul processus lourd lancé à la fois.
Toutes les mesures ci-dessous ont été refaites par mes propres scripts ou par les tests fournis relancés ; les JSON de l'auteur n'ont servi qu'à comparer les revendications.

## Verdicts

| Couche | Verdict | Ce qui tient | Ce qui casse / limites |
|---|---|---|---|
| `accelerateur-conception` | **Réussi sur le cœur, partiel sur la robustesse** | Journal binaire + CRC32, reprise/rejeu, rotation, garde disque, invariance bit à bit, gains paquets réels | Corruption au milieu du journal : `merge_parts` avant reprise rend un résultat partiel **silencieux**. Plage à pas négatif : 24 unités au lieu de 10. Gain fort seulement sur petits paquets (×1,6–1,7 sur les gros) ; aucun gain mesurable sur le socle 10.1 en l'état |
| `accelerateur-exec` | **Réussi sur le socle 10.1 actuel (batch 8) et la boucle palier 2 `socle+r1`, partiel en généralité** | Identité bit à bit 20 pas réels, variantes lr/wd, reprise 4 sens, ABBA ×1,23 mural/CPU, éval 512 et val complète 4085 égales, RSS ~0,5 Gio, boucle palier 2 réelle ×1,23 | DeltaNet isolé **pas bit-exact pour batch=1** et pour `(d=16, heads=1)` (gradients). Sur le modèle réel, batch=1 donne des logits différents (3,8e-6) même si les métriques agrégées testées restent égales par arrondi float32. Non testé sous Linux/CUDA. Taille de checkpoint 370 o différente de la revendication |

Conclusion courte : **les gains sont réels, pas magiques**. Le ×1,24–1,27 sur la boucle d'entraînement est confirmé à ~×1,23 sur ma machine (mural et CPU). Le ×4–16 sur les paquets est confirmé sur les petits paquets (`micro2000`, `range_ps64`, `payload_ps16`) ; sur les gros paquets (`range_ps512`, `payload_ps256`) le gain mesuré est de ~×1,6–1,7, comme l'auteur l'indiquait d'ailleurs partiellement (1,84 et 1,49). Le socle 10.1 ne profite pas de la couche conception en l'état : la gestion ne représente que ~2,4 % d'un pas direct, et le mode paquets donne ×0,88–1,06 selon le mode, dans le bruit.

## 1. Inspection du code livré

- Les commits n'ajoutent que leur dossier (`git diff --name-status` : 37 fichiers pour conception, 333 pour exec, tous sous `agents/accelerateur-*`).
- `git diff --stat 875d6b5^ 875d6b5 -- agents/etape10-exec/vendor` est **vide** : `vendor/socle_e1` est intact.
- `git diff --stat 7c1f8b4^ 7c1f8b4 -- agents/paquets-calcul` est **vide** : le moteur de référence n'est pas modifié.
- Aucun fichier interdit dans `git ls-tree -r` : pas de `.pt/.pth/.ckpt/.bin/.so/.pyc/.npy/.npz`, pas de `__pycache__`, pas de `work/` suivi (les plus gros fichiers suivis sont des JSON de tokenizer ~687 Ko).
- Opt-in : `accelerateur.py` n'active le chemin rapide que sur appel explicite (`activer_modele`, `Accelerateur`) par monkeypatch d'instance ; sans appel, les modules d'origine restent utilisés. Côté conception, le chemin de référence reste disponible et les tests comparent les deux moteurs.
- Les scripts de l'auteur `bench_palier2.py` / `bench_avant_apres.py` réimplémentent la boucle et supposent un chemin de worktree précis ; je ne les ai pas utilisés comme preuve. J'ai rejoué la vraie `palier2.stages.run_phase` en lecture seule.

## 2. Commandes principales exécutées

Depuis `accelerateur-verif/` (worktree de vérification) :

```bash
# couche conception (script indépendant)
PYTHONDONTWRITEBYTECODE=1 python agents/accelerateur-verif/scripts/verif_conception.py \
  --out agents/accelerateur-verif/mesures/conception.json
# tests fournis conception, relancés dans accelerateur-conception/agents/accelerateur-conception
python run_tests.py
python bench_packets.py --run-all
python run_measure_socle.py --reps 1
# couche exec (script indépendant)
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python agents/accelerateur-verif/scripts/verif_exec.py --out agents/accelerateur-verif/mesures/exec.json \
  --steps-identite 20 --abba-blocs 4 --abba-pas 10 --eval-windows 512
# tests fournis exec, relancés dans accelerateur-verif/agents/accelerateur-exec
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python src/verifier.py --steps 5 --eval-val-windows 64 \
  --sortie ../../accelerateur-verif/mesures/exec_verifier_auteur.json
# boucle palier 2 réelle (stages.run_phase, 2 pas réf vs 2 pas acc + reprise 1+1)
python agents/accelerateur-verif/scripts/verif_palier2.py \
  --out agents/accelerateur-verif/mesures/palier2.json --steps 2
# évaluation val complète 4085 fenêtres
python agents/accelerateur-verif/scripts/verif_eval_complet.py \
  --out agents/accelerateur-verif/mesures/eval_complet.json
```

Sorties : `mesures/conception.json`, `conception_run_tests.json`, `conception_packets.json/.csv`, `conception_socle_reps1.json/.csv`, `exec.json`, `exec_run.log`, `exec_verifier_auteur.json`, `palier2.json`, `palier2_run.log`, `eval_complet.json`, `eval_complet_run.log`.
Les entrées de travail copiées pour lancer exec (`base_s0.pt`, `e10_tok.pt`, `task_labels.npy`, `test_ext_v6.csv`, `e10_test_phrases.csv`, `test_large_v3.csv`) sont ignorées par Git et **non commitées**.

## 3. Couche `accelerateur-conception`

### 3.1 Invariance et robustesse (script indépendant, 4,6 s)

- Synthétique `range` et `payload` / `payload_dicts`, paquets 1, 17, 64, 1, 16, 64, 1, 33 : **8/8 identiques** (contenu, SHA, chunks 101 o et défaut), pending final = 0.
- Réduction flottante ordonnée (6000 doubles, tailles de paquet 37 et 501) : **bits identiques** (`45f348456fa59ac2`).
- Reprise après panne au milieu du 4e paquet : pending 105, parts 3→24, 3 fichiers de parties, SHA final OK, pas de SQLite, journal présent.
- Troncature de fin, junk en queue, OOM avec 1 retry, fichier vide, garde disque : OK (`DiskLimitExceeded` levée avec message clair).
- Rotation : 256 unités, paquet 16, 2048 o → 16 fichiers, 48 chunks, SHA `2f2b7974…` et chunks `8044e676…` identiques à la référence.
- **Anomalies trouvées** :
  - Corruption au milieu du journal (2e PACKET) : seuls 1 part / 160 o sont indexés, 55 unités restent pending ; `merge_parts` appelé **avant** la reprise complète rend ce résultat partiel sans erreur. Après reprise complète, le SHA final est bon.
  - Plage à pas négatif (`range(10,0,-1)`) : accel produit 24 unités (768 o) au lieu des 10 attendues ; la référence lève `RuntimeError('file incohérente: attendu 3, chargé 0')`.
  - Plage à pas positif ≠ 1 (pas 2) : accel est correct (100 unités, SHA OK) ; la référence renvoie `sha_ok=false` car son moteur suppose pas=1.

Le `run_tests.py` fourni relancé : `all_passed=true` en 16,0 s (synthétique, réduction ordonnée, reprise, socle). Il ne couvre pas les deux anomalies ci-dessus.

### 3.2 Banc paquets (relancé, 3 répétitions, médianes)

| Cas | Gain mural auteur | Gain mural recalculé | Gain CPU recalculé | Bit-identical |
|---|---:|---:|---:|---|
| `micro2000` | ×16,3 | **×10,86** | ×12,63 | oui |
| `range_ps64` | ×4,32 | **×5,23** | ×4,11 | oui |
| `range_ps512` | ×1,84 | **×1,70** | ×1,38 | oui |
| `payload_ps16` | ×6,60 | **×5,32** | ×8,25 | oui |
| `payload_ps256` | ×1,49 | **×1,64** | ×2,75 | oui |

Les 5 cas sont bit-identiques (5/5). Les valeurs absolues diffèrent (charge machine), mais les ordres de grandeur confirment l'auteur : gain fort sur les petits paquets et les micro-lots ; **pas de ×4–16 sur les gros paquets** (≈×1,6–1,7), ce qui est cohérent avec les chiffres de l'auteur eux-mêmes pour `range_ps512` et `payload_ps256`.

### 3.3 Socle 10.1 réel (`run_measure_socle.py --reps 1`)

- Invariance 4 pas réels (2801–2804) : `state_sha256=952c1eec…`, `snapshots_sha256=b3b6c353…`, pertes hex `0x1.cb51ca0000000p+1`, `0x1.c13a9a0000000p+1`, `0x1.d8ed760000000p+1`, `0x1.c8ba7e0000000p+1` → **bit à bit identique**.
- Direct : **0,8318 s/pas mural**, 0,8008 s/pas CPU, gestion 0,0198 s/pas = **2,38 %** du pas, pic RSS ~0,50 GiB (garde 5,80 Go loin d'être atteinte). L'auteur mesure 0,7539 s/pas ; l'écart absolu est dû à la charge partagée.
- Mode paquets : ps1 0,7482 → 0,8475 s/pas (mural ×0,883, CPU ×1,023) ; ps2 0,7742 → 0,7619 s/pas (mural ×1,016, CPU ×1,060). **Aucun gain exploitable sur le socle 10.1 en l'état** : la gestion est trop petite (~2,4–4,8 %) pour dépasser le bruit sur cette machine partagée.

## 4. Couche `accelerateur-exec`

### 4.1 Lots, CTM et DeltaNet isolés

- `FluxLots` : 5 configs (seed/batch/seq : 0/8/128, 3/8/128, 0/1/128, 0/64/128, 2/8/64), 22 pas chacune dont 500 et 2800 → **tous identiques** (x, y, y_lens).
- `ctm_forward_accel` : 3 configs, `use_sync` vrai/faux, sorties et `return_states` → **toutes identiques**.
- DeltaNet isolé (7 formes) :

| b, L, d, heads, shift | Sortie | Grad x | Grads params | return_state |
|---|---|---|---|---|
| 1, 1, 48, 2, 0 | **non** (7,45e-9) | non | non | oui (délègue) |
| 1, 128, 48, 2, 1 | **non** (5,96e-8) | non | non | oui |
| 2, 7, 48, 2, 1 | oui | oui | oui | oui |
| 8, 128, 48, 2, 1 | oui | oui | oui | oui |
| 4, 33, 64, 4, 0 | oui | oui | oui | oui |
| 8, 128, 96, 4, 1 | oui | oui | oui | oui |
| 3, 5, 16, 1, 0 | oui | **non** | **non** | oui |

Le modèle réel a `d_model=48, n_heads=2, key_shift=1`. Test direct sur le modèle réel : batch=1 → logits différents jusqu'à **3,81e-6** ; dernière ligne d'un lot de 33 (donc traitée seule) → logits identiques à la référence. Sur les fenêtres 33 et les phrases 17 (dernier lot b=1), les métriques agrégées restent égales au bit près (`val_loss=3,6929275050307764`, `test_bpc=2,1048438240578315`) car la somme float32 de la dernière fenêtre tombe sur le même arrondi, même si les logits intermédiaires diffèrent. **Ne pas généraliser l'identité bit à bit à b=1 ou à d'autres tailles de DeltaNet.**

### 4.2 Identité, variantes, reprise

- **20 pas réels** (mêmes graines, lots, lr=3e-3, wd=0,01, AdamW) : pertes, gnorms et hash d'état après chaque pas **tous égaux** ; hash final modèle `d766124e088097ef63c6dc2d8c679fb1e4ed70481a0fe3f818cc9f4354fcecb2`, optimiseur `52afaee6f0827482c7c1274fdc9fa38879a9edca6f7f7d6eefaa75f41d28199d`, gradients `4b88b5f228c94617b015868aeac57158644f9d8430bfa8de8ae9ccdafde81fe2`. Première perte `3,682584047317505`, dernière `3,6540277004241943`, 20 représentation hex dans `exec.json`.
- **Variantes** 4 pas chacune : `lr=1e-3`, `wd=0`, `lr=1e-2/wd=0` → pertes, gnorms, hash modèle/opt/gradients **tous égaux**.
- **Reprise** : checkpoint milieu de course réf/acc identique (`7 326 489` o, mêmes hash modèle/optimiseur) ; 4 sens testés (réf depuis réf, réf depuis acc, acc depuis réf, acc depuis acc) sur 4 pas : pertes, gnorms, hash modèle/opt/gradients **tous égaux**. Le `verifier.py` de l'auteur relancé (`--steps 5 --eval-val-windows 64`, 22 s) confirme aussi tout égal ; son checkpoint de reprise fait `7 327 243` o (370 o d'écart avec les 7 327 613 o annoncés ; contenu et reprise identiques, écart de métadonnées/sauvegarde, à noter sans impact sur les maths). Il émet un simple `UserWarning` sur `float((out_ref-out_acc).abs().max())` sans `.detach()`.

### 4.3 Temps avant/après en blocs alternés ABBA

8 blocs de 10 pas (2 pas d'échauffement par mode, ordre R-A-A-R-R-A-A-R) :

| Bloc | Mode | ms/pas mural | ms/pas CPU | RSS après (Gio) |
|---:|---|---:|---:|---:|
| 1 | réf | 650,7 | 578,1 | 0,499 |
| 2 | acc | 526,4 | 459,4 | 0,503 |
| 3 | acc | 531,9 | 485,9 | 0,496 |
| 4 | réf | 650,0 | 575,0 | 0,534 |
| 5 | réf | 653,0 | 592,2 | 0,497 |
| 6 | acc | 554,5 | 485,9 | 0,502 |
| 7 | acc | 519,1 | 484,4 | 0,497 |
| 8 | réf | 661,8 | 604,7 | 0,498 |

- Médiane mural : **647,8 ms → 524,9 ms = ×1,234** ; total : 26,154 s → 21,317 s = **×1,227**.
- Médiane CPU : 593,8 → 484,4 ms = **×1,226** ; total CPU 23,500 → 19,156 s = ×1,227.
- Identité après ABBA : pertes, gnorms, hash modèle et optimiseur égaux.
- RSS par bloc 0,484–0,548 Gio ; pic processus mesuré 0,607 Gio (le processus de vérification cumule plusieurs modèles). Très en dessous de la garde 5,80 Go ; le run palier 2 en parallèle n'a pas été perturbé.
- La revendication ×1,236 mural / ×1,242 CPU / ×1,245 total est **confirmée à ~×1,23** près.

### 4.4 Évaluations

| Éval | Phrases/fenêtres | Égales | Réf | Acc froid | Acc chaud | Gain froid | Gain chaud |
|---|---:|---|---:|---:|---:|---:|---:|
| val 512 fenêtres | 512 | oui | 10,124 s | 9,362 s | 9,553 s | **×1,081** | ×1,060 |
| test40 | 40 | oui | 0,129 s | 0,093 s | — | ×1,391 (sub-seconde, bruit) | — |
| test_large | 275 | oui | 5,738 s | 5,109 s | — | ×1,123 | — |
| test_ext | 462 | oui | 9,662 s | 8,381 s | — | ×1,153 | — |
| val complète | 4085 | oui | 73,533 s | 63,592 s | 58,129 s | **×1,156** | ×1,265 |

Métriques identiques au bit près : val 512 `val_loss=3,8074938356876373`, `val_bpc=1,9518569422406686` ; val complète `val_loss=3,8244730245527174`, `val_bpc=1,9722341276047364` ; test40 `test_bpc=2,2068437078491847` ; test_large `test_bpc=1,9863009277890258` ; test_ext `test_bpc=1,960755260063929`. Cas limites dernier lot de taille 1 : val 33 fenêtres `3,6929275050307764` égale, phrases 17 `test_bpc=2,1048438240578315` égale.
Le cache d'évaluation ne saute pas les forwards : il évite seulement de reconstruire les tenseurs `xs/ys/yls` (et éventuellement l'encodage des phrases avec `items_cache`). Le gain honnête est donc le **froid** (×1,08 sur 512, ×1,16 sur la val complète) ; le chaud (×1,06–1,27) inclut l'économie de préparation. La revendication auteur de ×1,12 sur 512 est du même ordre, un peu au-dessus de mon ×1,08.

### 4.5 Boucle palier 2 réelle (`palier2.stages.run_phase`)

Importée en lecture seule depuis `work10/agents/etape10-palier2`, construction des modèles/teacher interceptée par monkeypatch de `build_pair` pour activer la couche, état `socle+r1` (`phase=joint`, `step_in_phase=0`, `global_step=3`), 2 pas (un sans rejeu, un avec rejeu 1/5 et KD) :

- **Identité** : CE, KD, loss, grad_norm égaux pas par pas (pas 4 : CE 3,6271068155765533, KD 0, loss 3,6271068155765533, gnorm 0,189350888133049 ; pas 5 avec rejeu : CE 3,5998817086219788, KD 0,00013732784827880096, loss 3,599950372546118, gnorm 0,19543816149234772) ; hash modèle, teacher, optimiseur et EMA (`ema=None` pour `socle+r1`) égaux.
- **Reprise 1+1** : arrêt après 1 pas, rechargement du checkpoint, 1 pas supplémentaire → loss et hash modèle/teacher/optimiseur égaux au run continu de 2 pas.
- **Temps de boucle seule** (hors construction des modèles, mesuré du premier `token_batch` au `_pack_state` final) :

| Mode | Boucle 2 pas murale | ms/pas mural | Boucle 2 pas CPU | ms/pas CPU | RSS pic |
|---|---:|---:|---:|---:|---:|
| réf | 13,797 s | 6 898,5 | 12,359 s | 6 179,7 | 0,567 Gio |
| acc | 11,190 s | 5 594,8 | 10,516 s | 5 257,8 | 0,544 Gio |

Gain boucle : **×1,233 mural**, **×1,175 CPU**. En incluant la construction des modèles (constante d'environ 5 s non accélérée), le total 2 pas passe de 19,637 s à 16,674 s (×1,178) : c'est cette dilution qui explique un chiffre plus bas si on chronomètre tout le script. La revendication ×1,268 de l'auteur est proche ; mon ×1,233 sur la vraie boucle reste dans la fourchette ×1,23–1,27.

## 5. Ce qui casse, ce qui reste à faire

### Limites confirmées
1. **Conception, corruption milieu de journal** : une fusion avant reprise complète retourne un fichier partiel **sans lever d'erreur** (1 part / 160 o, 55 unités pending). Le SHA final redevient bon après reprise complète, mais un appelant qui fusionne trop tôt peut croire le résultat complet. Il faut refuser la fusion si le journal signale des unités pending/corrompues, ou lever une exception explicite.
2. **Conception, plage à pas négatif** : résultat silencieusement faux (24 unités au lieu de 10). Ajouter une validation `step > 0` (et documenter le cas pas=1 pour la référence).
3. **Conception, portabilité** : tout a été testé sous Windows. `resources_nt.peak_rss_bytes` sous Linux retombe sur le RSS courant (pas un vrai pic) ; pas de test Linux.
4. **Exec, DeltaNet** : l'échange `einsum` → `matmul` n'est pas bit-exact pour toutes les formes (batch=1, `(d=16, heads=1)` en backward). Sur le socle actuel batch=8 et les lots d'éval 32/16, les métriques testées restent égales, mais un usage futur en batch=1 ou avec d'autres dimensions peut dériver de quelques ulp dans les logits (la métrique agrégée peut masquer l'écart par arrondi float32). Prévoir un repli automatique vers le chemin d'origine hors des formes validées, ou des tests de forme bloquants.
5. **Exec, portabilité** : aucun test Linux ni CUDA (torch CPU seulement ici) ; l'ordre de réduction `matmul` peut dépendre du backend/kernel. À tester sous Linux avant de généraliser.
6. **Chiffres à ne pas surinterpréter** : gains temporels variables avec la charge (machine partagée, pas de CPU pinning) ; le ×1,24–1,27 est un ordre de grandeur solide (~×1,23–1,24 ici), pas une garantie par pas. Le ×4–16 des paquets ne vaut que pour les petits paquets ; les gros restent à ~×1,6–1,7. Le gain d'éval honnête est ×1,08–1,16 hors cache de préparation.
7. **Divergences mineures de reproduction** : checkpoint exec mesuré `7 326 489` o (et `7 327 243` o via le `verifier.py` de l'auteur) vs `7 327 613` o annoncés ; hashs de contenu et reprises identiques. `bench_palier2.py` / `bench_avant_apres.py` de l'auteur ne sont pas directement portables (chemins codés en dur) et réimplémentent la boucle ; j'ai utilisé la vraie `stages.run_phase`.

### Ce qui n'a pas été testé
- Run long palier 2 sur des dizaines/centaines de pas (seulement 2+1+1 pas dans la vraie `run_phase` en lecture seule) ; le run long en cours n'a pas été modifié.
- Linux, CUDA, autres versions de torch, autres machines.
- Le banc `bench_avant_apres.py` complet de l'auteur (j'ai fait mon propre ABBA 8 blocs ×10 pas).
- Les 50 pas de référence de l'auteur (j'ai fait 20 pas d'identité + variantes + 84 pas-mode ABBA, ce qui couvre davantage de pas au total mais pas exactement le même découpage).

### Prochaines étapes proposées
1. Intégrer `accelerateur.py` dans la boucle palier 2 derrière le drapeau opt-in, avec repli sur le chemin d'origine pour les formes DeltaNet non validées (en particulier batch=1) et un test d'identité par forme.
2. Corriger les deux gardes de `accel/` (refus de fusion partielle, rejet des pas négatifs/non gérés) et ajouter les tests correspondants.
3. Lancer une validation Linux (CPU, puis CUDA si disponible) des deux couches et corriger `resources_nt.peak_rss_bytes` sous Linux.
4. Pour le socle 10.1, découper plus finement les unités de la boucle (le pas est trop gros pour que 2,4 % de gestion fassent une différence) avant d'attendre un gain de la couche conception.
