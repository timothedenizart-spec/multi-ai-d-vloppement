# Réseau 350 couches × 4096 : exécution par étapes et par paquets

Date : 15 décembre 2026. Branche : `freebuff/reseau-350-couches`.
Dossier : `agents/reseau-350-couches/etapes/`. Aucune modification de `state/` (lecture seule).
Tous les chiffres de ce rapport viennent des JSON de `mesures/`, produits par les commandes
`run_etapes.py` listées plus bas.

## 1. Ce qui a été récupéré et branché

- Moteur copié depuis la branche distante `freebuff/etapes` (commit
  `349932b4e9af4d0b4b66a18dfce8cf7533bdeef5`) : `pulse_essaim/engine.py`, `ckpt.py`,
  `measure.py`. Ajout local : garde-fou disque (`free_disk_bytes`, seuil
  `disk_guard_bytes` = 2,0 Go par défaut) vérifié par le parent avant chaque étape et par
  le worker avant de calculer.
- La branche `freebuff/paquets-calcul` n'existe pas sur le dépôt distant au moment de la
  récupération (`ls-remote --heads` ne la liste pas). Les paquets de couches ont donc été
  codés ici, avec les corrections connues : ordre exact des additions, gros paquets,
  garde-fou disque, marge avant l'OOM.
- Adaptateur `etapes_reseau/` :
  - `stages.py` : préparation de sonde, étape réseau par paquet de couches, étape
    spécialiste (groupe entraîné, vote par neurone), étapes de sélection (1re sélection
    identités + 25 % voisins, puis cinq critères et score).
  - `baseline.py` : exécution normale (un seul processus) pour la référence d'invariance.
  - `scale_stages.py` : poids de test sur disque pour les largeurs ×2, ×4, ×8, et mode
    « tout d'un coup » qui copie les poids en RAM.
  - `plans.py` : construction des plans ; `run_etapes.py` : orchestration et mesures.
- Mesures publiées : `mesures/network.json`, `packets.json`, `specialistes.json`,
  `selection.json`, `scaling.json`, `disk_guard.json`, `resume.json`, `summary.json`.

## 2. Invariance (exécution normale contre exécution par étapes)

Même sonde, même état, 1 fil OpenBLAS des deux côtés. Le cache disque de `state/` est
préchauffé avant les deux mesures (lecture des memmaps, aucun tableau gardé en RAM).

| Brique | Sonde | Normal : temps / pic RSS | Par étapes : temps total / pic RSS | Identique au bit près |
|---|---|---:|---:|---|
| Réseau 350 × 4096, 350 couches | langue test, n=64, seed=23 | 1,18 s / 2 824,2 Mo | 5,54 s (8 étapes) / 451,1 Mo | **oui** (diff max 0,0, sha1 = sha2 = `478ef009…d7fc`) |
| Spécialiste `langue` (14 842 neurones) | test, n=1200, seed=23 | 2,19 s / 2 715,4 Mo ; acc 0,1675 | 7,04 s (8 étapes) / 534,6 Mo | **oui** (diff 0,0, acc 0,1675) |
| Spécialiste `compte` (12 003 neurones) | test, n=1200, seed=23 | 2,08 s / 2 651,9 Mo ; acc 0,4850 | 6,48 s (8 étapes) / 525,0 Mo | **oui** (diff 0,0, acc 0,4850) |
| Spécialiste `assoc` (11 775 neurones) | test, n=1200, seed=23 | 1,53 s / 2 727,3 Mo ; acc 0,3392 | 6,07 s (8 étapes) / 518,4 Mo | **oui** (diff 0,0, acc 0,3392) |
| Sélection (1re sélection + 5 critères) | langue train, n=48, seed=0 | 10,15 s / 3 194,2 Mo | 23,72 s (31 étapes) / 278,8 Mo | **oui** : base 5 606 identique, score identique bit à bit (diff 0,0, sha `e1d97a0388b1fd680e4537dae85b9854b8fa093d57ce1af2c7065ba4369369d5`), 1 436 458 clés identiques |

Protocole de temps : les totaux « par étapes » incluent l'étape `prepare` qui produit
`x.npy` et `y.npy` (0,83 s pour le réseau, 1,20 s pour la sélection, 0,64 / 0,53 / 0,55 s
pour les trois groupes), alors que l'exécution normale part de ces fichiers déjà produits.
Hors `prepare` : réseau 4,71 s contre 1,18 s ; groupes 6,40 / 5,95 / 5,51 s contre
2,19 / 2,08 / 1,53 s ; sélection 22,52 s contre 10,15 s. L'écart restant vient du lancement
des processus workers, des écritures/lectures de checkpoints et du préchauffage des
memmaps par chaque worker ; le tableau des paquets inclut aussi `prepare` (0,68 s).

Détail de la sélection : normal = 3,70 s pour la 1re sélection + 6,45 s pour les cinq
critères. Par étapes : préparation 1,20 s (pic 97,4 Mo) ; 15 paquets de 25 couches pour
les voisins 8,42 s (pic 232,9 Mo) ; fusion 0,64 s (56,7 Mo) ; 15 paquets de 25 couches
pour les critères 14,10 s (pic 278,8 Mo) ; score final 1,32 s (132,3 Mo).

### Temps par étape du réseau (paquet de 50 couches, 8 étapes)

| Étape | Pic RSS | Temps total | Dont calcul | Sortie / entrée libérée |
|---|---:|---:|---:|---:|
| prepare (sonde) | 52,4 Mo | 0,831 s | — | 90 112 o |
| net_00_0_49 | 437,6 Mo | 0,610 s | 0,175 s | 11 392 o / 0 o |
| net_01_50_99 | 451,1 Mo | 0,642 s | 0,211 s | 11 392 o / 11 392 o |
| net_02_100_149 | 451,0 Mo | 0,721 s | 0,180 s | 11 392 o / 11 392 o |
| net_03_150_199 | 439,2 Mo | 0,718 s | 0,183 s | 11 392 o / 11 392 o |
| net_04_200_249 | 425,8 Mo | 0,703 s | 0,213 s | 11 392 o / 11 392 o |
| net_05_250_299 | 448,9 Mo | 0,654 s | 0,195 s | 11 392 o / 11 392 o |
| net_06_300_349 | 448,7 Mo | 0,662 s | 0,195 s | 11 392 o / 11 392 o |

Le pic mémoire du processus normal (2,82 Go) vient des pages de memmap lues pendant le
passage complet ; chaque worker par étapes ne touche que son paquet (6,45 Mo de poids par
couche à largeur 4096) et meurt après. Le temps par étapes est plus long (5,54 s contre
1,18 s) à cause du lancement de 8 processus, des écritures de checkpoints et des lectures
mémoire répétées. Les fichiers de sortie sont libérés dès que l'étape suivante les a
consommés (11 392 octets par étape) ; seuls `prepare/x.npy` et `prepare/y.npy` sont gardés
(la sonde et ses étiquettes).

### Choix du paquet (même réseau, même sonde, 350 couches)

| Couches par paquet | Étapes | Pic RSS | Temps total | Dont calcul | Identique |
|---:|---:|---:|---:|---:|---|
| 10 | 36 | 128,3 Mo | 18,07 s | 1,46 s | oui |
| 25 | 15 | 248,9 Mo | 8,45 s | 1,29 s | oui |
| 50 | 8 | 451,0 Mo | 5,22 s | 1,32 s | oui |
| 100 | 5 | 843,0 Mo | 3,72 s | 1,26 s | oui |
| 175 | 3 | 1 446,6 Mo | 2,75 s | 1,15 s | oui |
| 350 | 2 | 2 824,5 Mo | 2,16 s | 1,16 s | oui |

Gros paquets = moins de processus, donc moins de temps, au prix de plus de pages de poids
vivantes par worker. Le paquet 50 est le compromis retenu pour les mesures natives
(451 Mo, environ 6 fois moins que le normal) ; pour les grandes largeurs, le paquet est
calculé pour viser ~440 Mo de poids (34, 17 puis 8 couches).

## 3. Montée en taille (poids réels sur disque, puis supprimés)

Fichiers temporaires créés hors dépôt, écriture réelle sur disque (pas de fichier creux),
supprimés après chaque largeur (`weights_deleted: true`). Le mode « par étapes » fait
350 couches ; le mode « tout d'un coup » copie chaque couche en RAM et garde les copies.

| Largeur | Neurones | Poids sur disque | Paquet | Par étapes : pic RSS / temps | Tout d'un coup : pic RSS / statut |
|---:|---:|---:|---:|---:|---|
| 4 096 (natif) | 1 433 600 | 2,26 Go de poids actifs | 50 | 451,1 Mo / 5,54 s | 2 824,2 Mo / ok (normal) |
| 8 192 (×2) | 2 867 200 | 4,52 Go | 34 | 489,5 Mo / 28,5 s | 5,780 Go / ok, sous la garde |
| 16 384 (×4) | 5 734 400 | 9,04 Go | 17 | 495,8 Mo / 26,2 s | **arrêté par la garde** à 5,804 Go |
| 32 768 (×8) | 11 468 800 | 18,07 Go | 8 | 481,2 Mo / 79,7 s | **arrêté par la garde** à 5,801 Go |
| 65 536 (×16) | 22 937 600 | 36,15 Go demandés | — | refusé par la garde disque | — |

- La garde mémoire reste à **5,80 Go** (plafond 6,21 Go, OOM noyau observé à 6,04 Go par
  l'équipe `etapes`) : marge de 0,41 Go. Les arrivées à 5,801–5,804 Go sont des arrêts
  propres de la garde, pas des OOM. ×2 termine à 5,780 Go, seulement 20 Mo sous le seuil :
  la marge est mince pour ce cas.
- Pic par étapes presque constant (481–496 Mo) alors que les poids passent de 4,5 à 18,1 Go.
- Limite atteinte : ×16 demande 36,15 Go, il ne reste que 26,35 Go libres sur `/workspace` ;
  la garde disque refuse la création (`scaling.json` → `widths["65536"].status = disk_guard`).
- Les poids de test sont deux matrices aléatoires réutilisées pour remplir toutes les
  couches (aucune valeur scientifique ; seul le coût mémoire/temps est mesuré).

## 4. Garde-fou disque et reprise après arrêt brutal

- Garde-fou disque par défaut : **2,0 Go libres minimum** vérifiés avant chaque étape par
  le parent et dans le worker. Test de refus : seuil fixé à `libre + 1` octet ; résultat
  `status = disk_guard`, 0 étape lancée, `failed_stage = prepare`
  (`disk_guard.json`). Le même contrôle a refusé ×16 sans écrire de fichier.
- Reprise réelle : plan réseau en 14 paquets de 25 couches (15 étapes avec la sonde).
  Le groupe de processus du runner est tué par `SIGKILL` après 2 étapes réussies
  (`prepare`, `net_00_0_24`). Relance avec `--resume` : ces 2 étapes sont sautées
  (`resumed: true`), les 13 restantes sont exécutées, 0 échec, et le résultat final est
  identique au bit près à l'exécution normale (sha `478ef009…d7fc`, diff 0,0).

## 5. Corrections connues appliquées

1. **Ordre exact des additions** : le réseau accumule `logits += a @ outw[l] + outb[l]`
   en float32, couches croissantes, dans l'ordre exact de l'exécution normale ; un paquet
   reprend l'accumulateur du paquet précédent au lieu de refaire une somme séparée. Les
   spécialistes accumulent en float64 `total += lgt.sum(1)` avec les mêmes blocs de 256
   neurones et l'ordre de `group[l]`. La sélection trie les candidats par couche puis
   refait le tri global exact `(d, -compat, couche, slot)` ; la standardisation finale
   utilise la même fonction `_standardize` et le même ordre des critères.
2. **Gros paquets** : tableau ci-dessus ; ~440 Mo de poids par paquet pour les grandes
   largeurs.
3. **Garde-fou disque** : seuil 2,0 Go, vérifié avant lancement et dans le worker ; sortie
   `disk_guard` sans lancement ; fichiers temporaires supprimés après chaque essai.
4. **Marge avant l'OOM** : garde à 5,80 Go (marge 0,41 Go sous 6,21 Go) ; arrêt propre
   mesuré à 5,801–5,804 Go en mode naïf, aucun OOM. `vmhwm` (lu dans le worker) est utilisé
   comme pic de référence, car `ru_maxrss` de `wait4` peut hériter du pic du parent avant
   le fork quand celui-ci vient d'écrire un gros fichier.
5. Mesures à **1 fil** OpenBLAS : sur cette VM partagée, 4 fils donnent des temps
   instables (0,6 à 12 s pour le même passage). Le cache de `state/` est préchauffé
   (2 917 376 640 octets lus ; 25,2 s la première fois) pour comparer normal et étapes à
   cache égal.

## 6. Limites et ce qui n'a pas été fait

- `freebuff/paquets-calcul` n'était pas disponible : moteur seul copié de
  `freebuff/etapes`, paquets codés localement.
- Aucun entraînement, aucune modification d'identités, de groupes ou de `state/` : seules
  des passes avant, la sélection et des mesures ont été faites, en lecture seule.
- Les temps dépendent du cache disque et de la charge de la VM partagée (un passage à
  froid donnait 21,9 s au lieu de 5,5 s pour le réseau) ; les JSON gardent les mesures
  avec cache préchauffé.
- La sélection est mesurée sur une seule tâche (`langue`, sonde 48) ; les spécialistes
  sur les trois groupes stockés (`langue`, `compte`, `assoc`). Les tâches 4 et 5 n'ont pas
  été rejouées ici.
- Pas de poids de modèle, pas de corpus brut, pas de `__pycache__` dans le dossier publié ;
  les poids de test d'échelle (jusqu'à 18 Go) ont été supprimés et ne sont pas commités.

## 7. Rejouer

```bash
python3 -m venv .venv && .venv/bin/pip install numpy==2.5.5
cd agents/reseau-350-couches/etapes
export PY=/chemin/vers/.venv/bin/python STATE=/chemin/vers/state
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY run_etapes.py network   --state-dir "$STATE" --packet 50
$PY run_etapes.py packets   --state-dir "$STATE" --sizes 10 25 50 100 175 350 --rows-for 50
$PY run_etapes.py group     --state-dir "$STATE" --packet 50
$PY run_etapes.py selection --state-dir "$STATE" --packet 25
$PY run_etapes.py scale     --state-dir "$STATE" --widths 8192 --naive
$PY run_etapes.py scale     --state-dir "$STATE" --widths 16384 --naive
$PY run_etapes.py scale     --state-dir "$STATE" --widths 32768 --naive
$PY run_etapes.py diskguard --state-dir "$STATE"
$PY run_etapes.py resume    --state-dir "$STATE"
$PY run_etapes.py summary
```
