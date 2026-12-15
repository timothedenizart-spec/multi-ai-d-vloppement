# Paquets de calcul Pulse-Essaim — rapport

## 1. Périmètre et origine

- Référence **autonome** de Pulse-Essaim, construite depuis le cahier des charges : le workspace était vide au départ, ce n'est **pas** le dépôt Pulse-Essaim d'origine. Le verdict de l'audit précédent reste donc « partiel » sur ce point.
- 9 briques métier : `bpe`, `normalisation`, `layers`, `proximite`, `voisins50`, `cle`, `specialistes`, `generation`, `maj_poids`.
- Machine de mesure : Linux x86_64, 4 CPU, 8,322 Go de RAM, swap 0. Plafond mesuré 6,21 Go, marge 80 % = **4,968 Go**.
- Aucun poids de modèle, aucun corpus brut, aucun `__pycache__`, aucun binaire compilé (`libkernels.so`) n'est versionné. Le modèle BPE et le corpus sont générés en mémoire par le code ; les sorties de calcul restent dans `results/` (non versionnées).

## 2. Fichiers livrés

| Fichier | Rôle |
|---|---|
| `engine.py` | Moteur de paquets : file SQLite sur disque, gouverneur RAM/CPU, parties regroupées, validation par lots, réduction ordonnée, garde-fou disque. |
| `resources.py` | Mesures `/proc` (RSS, VmHWM, mémoire disponible, CPU), échantillonneur réutilisable. |
| `kernels.c` / `kernels.py` | Noyaux C OpenMP (BPE, normalisation, couches, proximité, voisins, clé, génération, SGD), compilés à la demande avec `gcc -O3 -march=native -fopenmp -shared -fPIC`. |
| `bricks.py` | Les 9 briques, leurs unités, leur coût mémoire et leur coût disque par unité, et la référence directe. |
| `experiments.py` | Workers `direct`/`packet`, suite 9 briques × 4 échelles, stress file d'attente, 5 tests de résilience, export JSON/CSV/Markdown. |
| `results/metrics.csv` | Mesures détaillées des 36 runs d'échelle (CSV). |
| `results/mesures.json` | Mesures essentielles sans événements par paquet : checks, invariance, direct 1x, échelles, file d'attente, résilience, gouverneur. |
| `results/synthese.md` | Synthèse lisible générée par la suite (tableaux complets, checks). |

Reproduction depuis `agents/paquets-calcul/` :

```bash
python3 experiments.py suite --threads 4
```

La compilation C, l'artefact BPE et les fichiers de travail sont créés à la demande. Durée variable selon la charge de la machine partagée ; les valeurs ci-dessous sont celles du dernier run complet (2026-12-15T20:33:55Z).

## 3. Ce qui marche

- **Tous les contrôles de la suite sont à `true`**, `Échecs: []`, code de sortie 0 :
  - invariance exacte 9/9 entre le direct et les paquets (découpage forcé à 2 paquets pour le test), `max_abs_diff = 0.0` pour chaque brique ;
  - le SHA de la production 1x par paquets est identique au SHA direct pour les 9 briques ;
  - clé `A7§1§12§` : 1 seul match (indice 933 900), mauvaise clé : 0 match ;
  - pic paquets maximal **4,769 Go** < plafond 4,968 Go ; pic direct maximal 2,974 Go ; aucun OOM sur les 36 runs (0 réessai OOM) ;
  - 24 ralentissements CPU au total sur les runs d'échelle.
- **Gros paquets** : le gouverneur choisit le plus grand paquet qui tient sous le plafond. Exemples : `layers` 2,31 M d'unités par paquet (≈ 4,801 Go estimés, pic 4,769 Go), `specialistes` 2,09 M (≈ 4,801 Go), petites briques en 1 paquet.
- **File d'attente générique** (120 000 unités, plafond de test 96 Mo, marge 80 % = 76,8 Mo) : 4 paquets, résultat identique au direct (SHA égal, diff 0.0), 85 128 unités en attente après le 1er paquet, file vidée sur disque (`pending_final = 0`), pic RSS 52,4 Mo < 76,8 Mo, 1 seule partie disque, 0 OOM.
- **Résilience** (5 tests) : reprise après arrêt brutal (`pending=2` après crash, parties conservées, fusion `00010203`), `MemoryError` injectée (1 réessai, 2 paquets, fusion `00010203`), réduction ordonnée exacte, 2 000 petits paquets regroupés, garde-fou disque 272 o/ligne.

### Table des échelles (dernier run)

| Brique | Échelle | Unités | Paquets | Paquet max (Go) | Pic RSS (Go) | Temps (s) | Sortie (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|
| bpe | 1x | 4459 | 1 | 0.002 | 0.033 | 0.01 | 0.01 |
| bpe | 2x | 8918 | 1 | 0.005 | 0.033 | 0.01 | 0.02 |
| bpe | 4x | 17836 | 1 | 0.009 | 0.033 | 0.02 | 0.04 |
| bpe | 8x | 35672 | 1 | 0.018 | 0.033 | 0.04 | 0.07 |
| normalisation | 1x | 4096 | 1 | 0.017 | 0.050 | 0.22 | 8.39 |
| normalisation | 2x | 8192 | 1 | 0.034 | 0.066 | 0.05 | 16.78 |
| normalisation | 4x | 16384 | 1 | 0.069 | 0.100 | 0.29 | 33.55 |
| normalisation | 8x | 32768 | 1 | 0.138 | 0.167 | 0.23 | 67.11 |
| layers | 1x | 1433600 | 1 | 2.982 | 2.974 | 2.60 | 5.73 |
| layers | 2x | 2867200 | 2 | 4.801 | 4.769 | 4.34 | 11.47 |
| layers | 4x | 5734400 | 3 | 4.801 | 4.769 | 9.11 | 22.94 |
| layers | 8x | 11468800 | 5 | 4.801 | 4.769 | 20.12 | 45.88 |
| proximite | 1x | 350 | 1 | 2.985 | 2.970 | 2.28 | 1.43 |
| proximite | 2x | 700 | 2 | 4.801 | 4.757 | 3.46 | 2.87 |
| proximite | 4x | 1400 | 3 | 4.801 | 4.758 | 6.22 | 5.73 |
| proximite | 8x | 2800 | 5 | 4.801 | 4.757 | 14.23 | 11.47 |
| voisins50 | 1x | 350 | 1 | 2.985 | 2.968 | 1.62 | 0.07 |
| voisins50 | 2x | 700 | 2 | 4.793 | 4.747 | 5.60 | 0.14 |
| voisins50 | 4x | 1400 | 3 | 4.793 | 4.747 | 6.75 | 0.28 |
| voisins50 | 8x | 2800 | 5 | 4.801 | 4.755 | 16.28 | 0.56 |
| cle | 1x | 1000000 | 1 | 0.016 | 0.037 | 0.01 | 1.00 |
| cle | 2x | 2000000 | 1 | 0.032 | 0.041 | 0.15 | 2.00 |
| cle | 4x | 4000000 | 1 | 0.064 | 0.045 | 0.13 | 4.00 |
| cle | 8x | 8000000 | 1 | 0.128 | 0.053 | 0.10 | 8.00 |
| specialistes | 1x | 1000000 | 1 | 2.300 | 2.180 | 1.43 | 99.00 |
| specialistes | 2x | 2000000 | 1 | 4.600 | 4.327 | 2.94 | 198.00 |
| specialistes | 4x | 4000000 | 2 | 4.801 | 4.514 | 4.57 | 396.00 |
| specialistes | 8x | 8000000 | 4 | 4.801 | 4.514 | 14.23 | 792.00 |
| generation | 1x | 32 | 1 | 0.000 | 0.033 | 0.02 | 0.00 |
| generation | 2x | 64 | 1 | 0.000 | 0.033 | 0.00 | 0.00 |
| generation | 4x | 128 | 1 | 0.001 | 0.033 | 0.04 | 0.00 |
| generation | 8x | 256 | 1 | 0.001 | 0.033 | 0.01 | 0.01 |
| maj_poids | 1x | 605538 | 1 | 0.005 | 0.037 | 0.01 | 2.42 |
| maj_poids | 2x | 1211076 | 1 | 0.010 | 0.042 | 0.23 | 4.84 |
| maj_poids | 4x | 2422152 | 1 | 0.019 | 0.052 | 0.11 | 9.69 |
| maj_poids | 8x | 4844304 | 1 | 0.039 | 0.071 | 0.18 | 19.38 |

Les débits, pics et sorties exacts sont dans `results/metrics.csv` et `results/synthese.md`. Les temps varient fortement avec la charge de la machine partagée (le même code a été mesuré jusqu'à 5–10× plus lent par moments) ; c'est pourquoi les débits ont été calculés sur le temps de calcul.

## 4. Correction (a) — ordre exact des réductions flottantes

- Les résultats de paquets sont ajoutés séquentiellement dans une partie ; la table `parts(path, offset, nbytes)` mémorise leur position dans l'ordre d'écriture.
- `iter_parts()` relit les parties `ORDER BY id` avec `seek(offset)` ; `ordered_reduce(initial, step)` applique `step` sur **chaque partie dans l'ordre exact** : `acc = step(acc, part)`. Aucun découpage en groupes, aucune fusion en arbre, aucune somme parallèle de résultats flottants.
- Test dédié : 1 025 termes `[1.0] + [1e-16] × 1024`, paquets de 4 (257 paquets) :
  - direct : `000000000000f03f` (1.0) ;
  - ordonné : `000000000000f03f` (identique) ;
  - naïf groupé (sommer chaque paquet puis sommer les paquets) : `fe0100000000f03f` (différent).
- Le test est exécuté dans la suite (`resilience_reduction_ordonnee_exacte: true`).

## 5. Correction (b) — gros paquets et écritures regroupées

- **Gros paquets** : le gouverneur dimensionne chaque paquet au maximum de la mémoire disponible sous le plafond ; les paquets pathologiques d'une unité ne sont plus le régime normal (les 2 000 lignes du test garde-fou tiennent en **1 paquet**).
- **Écritures regroupées** : les résultats ne créent plus un fichier par paquet. Ils sont ajoutés à la partie courante (`part-00001-<uuid>.bin`) et un nouveau fichier n'est ouvert qu'à la rotation de **64 Mio**. Les positions sont stockées dans `parts` ; les écritures sont vidées (`flush`) au commit du lot.
- **Validations SQLite groupées** : commit toutes les **256 paquets** ou **8 Mio** de résultats (ou à la fin). En cas d'échec pendant l'écriture d'un paquet, le lot non validé est annulé (`rollback`) et la file est reconstruite ; en cas d'échec pendant le calcul d'un paquet suivant, les paquets déjà prêts sont validés et le paquet en échec reste dans la file. Les tests de crash et d'OOM couvrent ces cas.
- **Moins de surcoût par paquet** : compteur d'unités en attente incrémental (`_pending_cache`), plus de `SELECT SUM` ni de parcours du dossier de travail à chaque paquet.
- **Pause CPU proportionnelle** : la pause est proportionnelle au temps du dernier paquet (bornée à 50 ms, minimum 0,5 ms) et au plus une fois toutes les **0,1 s**, au lieu de 50 ms fixes par micro-paquet (qui donnaient 85–96 s pour 2 000 paquets). Total du run : 24 ralentissements CPU.
- **Résultats test 2 000 micro-paquets** (lignes de 272 octets, `max_packet_units=1` forcé pour reproduire le pire cas) :
  - 2 000 paquets → **1 seul fichier de partie** (au lieu de 2 000 fichiers) ;
  - moteur : **1,32 s** contre les 46 s relevés par le vérificateur indépendant (≈ 35× plus rapide), 0,0012 s pour le direct sur ce test jouet ;
  - le surcoût par rapport au direct reste important sur ce cas artificiel (≈ 1 100×, SQLite paie encore une transaction/commit par paquet forcé), mais le chemin normal regroupe les unités en gros paquets : les 2 000 lignes du test garde-fou s'exécutent en **1 paquet, 1 fichier, 0,004 s**.
- **Stress file d'attente** : 120 000 unités → 4 paquets, **1 partie**, SHA identique au direct, 43,5 Mo de pic disque.

## 6. Garde-fou disque — 272 octets par ligne

- Chaque brique déclare un coût de sortie par unité (`result_bytes_per_unit` dans `bricks.py`), transmis au moteur (`disk_bytes_per_unit`) : 2 o (BPE), 2 048 o (normalisation, couches), 4 096 o (proximité), 200 o (voisins), 1 o (clé), 99 o (spécialistes), 250 o (génération), 4 o (maj_poids). Pour les charges de lignes, le test impose **272 octets par ligne**.
- **Préflight** avant tout calcul : si `unités × octets_par_unité` dépasse l'espace disponible (`quota - résultats déjà écrits - réserve`, ou espace libre réel − réserve de 512 Mio), le moteur lève `DiskLimitExceeded` **avant d'écrire** ; la file d'attente est créée avant le préflight et reste intacte pour reprise.
- **Contrôle par paquet** : le coût du paquet choisi est revérifié juste avant calcul ; `DiskLimitExceeded` contient `required_bytes`, `available_bytes`, `max_units`, `units_requested`, `pending_units`.
- **Test** : quota 544 000 octets = 2 000 lignes × 272 o, réserve 0 :
  - 2 000 lignes acceptées : 1 paquet, 1 fichier, 544 000 octets, 0,004 s ;
  - 2 001 lignes refusées avant calcul : requis 544 272 o, disponible 544 000 o, max 2 000 unités, 2 001 unités conservées dans la file, 0 partie écrite ;
  - message : `Garde-fou disque: 544272 octets de résultats requis, 544000 disponibles (272 octets/unité, max 2000 unités).`
- **Limite** : le quota est un budget estimé à partir du coût déclaré par unité ; il faut que `result_bytes_per_unit` soit une borne haute du format de sortie réel. Pour les 9 briques actuelles, il correspond au format produit. En mode quota de test, le quota ne compte que les octets de résultats ; en mode disque réel, l'espace libre lu inclut déjà la file SQLite et la réserve de 512 Mio sert de marge de sécurité.

## 7. Ce qui reste / limites connues

1. **Référence autonome** : le code n'est pas branché sur le dépôt Pulse-Essaim d'origine ni sur ses vrais modèles/données ; les 9 briques sont des réimplémentations représentatives.
2. **Plafond RAM empirique** : 6,21 Go mesuré sur cette machine (4 CPU, 8,322 Go, sans swap). Le pic paquets maximal (4,769 Go) passe sous 4,968 Go avec ~4 % de marge seulement ; une dérive mémoire ou une machine plus chargée peut déclencher les réessais OOM. Le plafond doit être recalibré sur chaque cible.
3. **Micro-paquets forcés** : le test à 1 unité/paquet reste ~1 100× plus lent que le direct (1,32 s contre 0,0012 s) à cause du coût SQLite par paquet ; le remède est de ne pas forcer de tels paquets (les gros paquets sont le régime par défaut). Un mode de regroupement de micro-paquets forcés n'est pas implémenté.
4. **Tests de file d'attente** : le plafond du test de stress a été porté de 64 Mo à 96 Mo : avec 64 Mo, la marge de 80 % (51,2 Mo) était dépassée par le VmHWM de base du processus (52,4 Mo). À 96 Mo, le pic reste 52,4 Mo < 76,8 Mo. C'est un changement du test, pas du moteur ; les runs réels utilisent le plafond global.
5. **Reprise** : seules les parties validées (lignes `parts`) sont relues ; un reliquat non validé en fin de fichier de partie après crash n'est pas lu mais n'est pas nettoyé automatiquement. Une reprise après crash ne rejoue pas plus d'un lot non validé ; les tests couvrent un crash simple et une OOM, pas une panne disque ou multi-machine.
6. **Performance** : les temps du run final sont donnés pour mémoire ; la machine partagée fait varier les durées de plusieurs facteurs. Aucun gain de vitesse global n'est revendiqué au-delà du test micro-paquets (1 fichier, 1,32 s contre 46 s / 2 000 fichiers) et de la suppression du coût par fichier.
7. **Non testé** : GPU, réseau, multi-nœuds, intégration au dépôt commun d'origine, autres OS que Linux.
8. **Publication** : la clé SSH fournie dans le chat n'a été ni copiée ni utilisée (règle de sécurité) ; les fichiers ont été publiés sur la branche `freebuff/paquets-calcul` avec la clé de déploiement fournie comme secret de projet (`MULTI_AI_DEPLOY_KEY`), jamais affichée ni copiée dans le dépôt. Les mesures complètes avec événements par paquet (`results/summary.json`, `results/raw/`) restent reproductibles localement par la commande ci-dessus.
