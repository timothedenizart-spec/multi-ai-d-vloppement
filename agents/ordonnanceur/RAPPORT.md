# Ordonnanceur adaptatif pulse-essaim — rapport

## 1. Objet et principes

Système **purement additif** : il découpe un calcul en tâches, mesure les ressources en continu,
adapte la vitesse d'exécution (concurrence, taille des lots, pauses, throttle) pour rester sous le
plafond mémoire, et écrit sur disque ce qui ne peut pas encore s'exécuter. Il ne modifie aucun
calcul, aucun poids, aucune formule. Seule la vitesse change.

Contraintes respectées dans la conception :
- calcul isolé dans `ordo/reseau.py`, appelé à l'identique par la référence et par les workers ;
- résultat reconstruit dans l'ordre fixe des neurones (réduction indépendante du découpage) ;
- aucune simulation : toutes les mesures viennent de commandes réellement exécutées.

**Limite importante** : le dépôt pulse-essaim n'était pas présent dans l'espace de travail.
Le processus testé est un **processus étalon** de même forme et même profil mémoire que celui décrit :
350 couches × 4096 neurones = 1 433 600 neurones, 512 poids `float32` + 1 biais `float32` par
neurone (2,94 Go décimaux ≈ 2,74 Gio), clé `A7§1§12§`, sélection des 25 % de neurones par
proximité (produit scalaire déterministe), 50 plus proches voisins par signature compacte 24 bits
(3 octets/neurone ≈ 4,3 Mo pour 1,43 M de neurones). Ce n'est pas le vrai modèle pulse-essaim ;
l'ordonnanceur est générique et peut recevoir le vrai noyau de calcul par blocs.

## 2. Architecture

- `ordo/scheduler.py` : moteur principal (producteur, répartiteur, workers, journalisation, finalisation).
- `ordo/queue.py` : file de tâches sur disque (SQLite WAL), états `ready → waiting → running → done`.
  `ready` = planifiée ; `waiting` = payload de poids écrit sur disque, en attente ; `running` =
  relue et en calcul ; `done` = résultat écrit sur disque.
- `ordo/monitor.py` : lecture `/proc` (RSS et pic HWM du parent et des workers, `MemAvailable`,
  CPU, disque).
- `ordo/regulator.py` : boucle de régulation (concurrence 1–4, lot 1–16 tâches, pause, throttle)
  à partir du RSS agrégé, de `MemAvailable`, du CPU et de l'espace disque. Plafond retenu :
  **6,21 Gio = 6 667 936 727 octets** (lu depuis « 6,21 Go », cohérent avec 80 % de 7,75 Gio) ;
  marge cible 80 % = **4,967 GiB** (5 334 349 381 octets).
- `ordo/reseau.py` : processus étalon, génération déterministe des blocs, noyau de calcul, sélection,
  réduction finale et empreintes SHA-256.
- `ordo/worker.py` : worker multiprocessus (spawn) qui relit le payload sur disque, calcule,
  écrit le résultat.
- `experiments/naive.py` : exécution sans ordonnanceur (tout le réseau en RAM), avec garde
  optionnelle d'espace d'adressage.
- `experiments/stress_mem.py` : processus concurrent de pression mémoire réelle.
- `experiments/exp.py` : orchestration (vérification, échelles, pression, arrêt/reprise, rapport).
- `experiments/analyze.py` : analyse des journaux.
- `mesures/` : journaux et synthèses JSON issus des exécutions réelles (sans les résultats par
  tâche ni les payloads, trop volumineux).

Prérequis d'exécution : Python 3.12 et NumPy (installé ici dans `.deps/`, non versionné).
Commandes :
```
PYTHONPATH=. python3 -m ordo.scheduler --layers 350 --workdir runs/scale_1x --fresh
python3 experiments/exp.py refcheck | stress | resume | report
python3 experiments/exp.py scale   # relance 1x, 2x, 4x
```
(avec `pip install numpy` dans un environnement standard, ou `.deps` local).

## 3. Résultat identique — preuves exécutées

Empreintes comparées : `scores_digest` = SHA-256 de tous les scores `float64` (octets, ordre
neurone) + signatures 24 bits ; `summary_digest` = borne fixe des sommes sélectionnées
(`float64` bit à bit), meilleur neurone, 50 voisins, total ; `total_sel_sum` comparé à l'égalité
exacte des flottants.

- Noyau bit-exact : couche entière (4096 neurones) vs découpage 256 / 128 / 77 → identique.
- Échantillon 8 couches (32 768 neurones) : référence naïve (pic 0,1388 GiB, 0,794 s) vs
  ordonnancé config A (3 workers, lot 8, 0,1603 GiB) vs config B (1 worker, lot 1, 0,0802 GiB)
  → **3 exécutions identiques au bit près**.
- 1x complet : référence naïve (pic **2,816 GiB**, 34,5 s) vs ordonnancé 1x → **identique au bit près**
  (`scores_digest 031cb6b8…fe771`, `summary_digest ef4376d5…29916`).
- 2x complet : référence naïve (pic **5,557 GiB**, 66,3 s) vs ordonnancé 2x → **identique au bit près**
  (`scores_digest f5e12348…88e79`).
- 4x : sans ordonnanceur, échec réel `MemoryError` : allocation demandée 10,9 GiB
  (11 744 051 200 octets de poids) pour 7,75 Gio de RAM sans swap (essai contenu sous une limite
  d'adressage de 6,21 GiB). Le 4x ordonnancé est vérifié par identité des 700 premières couches
  avec le 2x (lui-même identique au naïf 2x) + même noyau. Pas de référence naïve complète en 4x,
  impossible sur cette machine.
- Pression mémoire et arrêt/reprise : résultats identiques au 1x de référence.

## 4. Échelles ordonnancées (plafond 6,21 Gio, marge cible 4,967 GiB)

| Taille | Neurones | Poids | Durée active | Pic RSS arbre | Majorant HWM | Débit | Attente disque max | Disque écrit/relu cumulé | Pause / throttle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x (350 couches) | 1 433 600 | 2,74 Gio | 13,76 s | **0,2045 Gio** | 0,2068 Gio | 104 184 n/s ; 407 tâches/s | 252 tâches ; 126,25 MiB | 2,74 Gio ; 213,8 Mo/s | 0 s / 0 s |
| 2x (700 couches) | 2 867 200 | 5,48 Gio | 25,64 s | **0,2052 Gio** | 0,2484 Gio | 111 816 n/s ; 436,8 tâches/s | 252 tâches ; 126,25 MiB | 5,48 Gio ; 229,4 Mo/s | 0 s / 0,11 s |
| 4x (1400 couches) | 5 734 400 | 10,96 Gio | 46,52 s | **0,2076 Gio** | 0,2509 Gio | 123 277 n/s ; 481,6 tâches/s | 252 tâches ; 126,25 MiB | 10,96 Gio ; 253,0 Mo/s | 0 s / 0,088 s |

- Pic RSS agrégé = **3,3 % du plafond**, **4,1 % de la marge cible**. Pic par couche max 0,2059 Gio ;
  médian 0,1997–0,2025 Gio.
- Journalisation par étape : 355 lots / 350 couches en 1x, 709 / 700 en 2x, 1 408 / 1 400 en 4x
  (`batches.jsonl`, `layers.jsonl`), courbe ressources toutes les 0,2 s (`metrics.jsonl`).
- Concurrence moyenne 3,85 / 3,91 / 3,95 (max 4) ; lot moyen 14,3 / 15,0 / 15,5 (max 16) ;
  7 / 10 / 10 adaptations (lot 1→16, concurrence 1→4).
- Temps d'attente sur disque par tâche (préparée → démarrée) : moyenne 0,538 / 0,441 / 0,410 s ;
  max 2,36 / 2,09 / 2,15 s.
- Débit de calcul des workers : ~142 000–151 000 neurones/s cumulés ; le producteur (génération
  + écriture des poids, mono-tâche dans le processus principal) est le facteur limitant.
- Sur disque en fin de course : résultats 15,8 Mo (1x), 31,5 Mo (2x), 63,1 Mo (4x) ; base de file
  1,6 Mo (1x), 6,5 Mo (4x). En cours de course : ≤ 126 MiB de payloads en attente (plafond
  256 tâches / 256 MiB), supprimés après lecture.
- Aucun OOM, aucun message dans `errors.log`.

## 5. Pression mémoire réelle (run 1x + processus concurrent 4,8 GiB)

Processus stress : RSS 4,879 GiB, 30,7 s pour toucher les pages (page faults lents sur cette VM),
puis tenue 7 s. L'ordonnanceur tient : pic propre **0,2049 GiB** (majorant cumulé 0,4543 GiB),
`MemAvailable` minimal 2,285 GiB, **15,232 s en pause** (1 événement), 19,359 s de throttle,
31 adaptations (concurrence 4→1, lot 16→1, 3 réductions pour pression CPU, retour à 4/16 après
libération), 256 tâches / 128,25 MiB en attente sur disque, attente max d'une tâche 19,54 s.
Durée active 45,55 s au lieu de 13,76 s. Résultat identique au bit près au 1x normal.

## 6. Arrêt brutal et reprise (run 1x)

`SIGKILL` sur le groupe de processus à 5,41 s : sur disque `done=1548`, `waiting=176`,
`running=64`, `ready=3812` ; 260 fichiers payload présents. Reprise (`--resume`) : 64 tâches
`running` remises en `waiting` (payloads intacts), 0 perdue, 64 tâches rejouées (`attempts=2`),
5 600 tâches finies. Reprise en 10,39 s (9,76 s actives) ; total actif cumulé 14,63 s contre
13,76 s sans arrêt (+0,87 s). Résultat identique au bit près.

## 7. Verdict honnête

**Réussi** pour l'ordonnanceur additif sur le processus étalon : aucune modification du calcul,
pic RSS 0,20–0,21 Gio contre 6,21 Gio de plafond, zéro OOM, zéro erreur, débordement disque réel
(jusqu'à 128 MiB en attente, 10,96 GiB écrits/relus en 4x), régulation visible sous pression réelle,
reprise après `SIGKILL` sans perte, résultats identiques au bit près partout où la comparaison
est possible.

Points fragiles ou lents :
- **Pas testé sur le vrai pulse-essaim** (code absent) ; le processus étalon est une reconstruction.
- **4x sans référence naïve complète** (10,9 GiB impossibles sur 7,75 Gio) ; validation par préfixe
  de couches et noyau.
- **Producteur goulot** (~214–253 Mo/s d'écriture) : les workers calculent plus vite qu'ils ne sont
  alimentés.
- **Écritures de payload non `fsync`ées** et SQLite en `synchronous=NORMAL` : survit à `kill -9`
  (testé), pas garanti après coupure de courant ; compteurs sauvegardés tous les 0,25 s.
- **Budget mémoire jamais approché** (0,2 Gio contre 4,97 Gio) : la régulation par RSS propre est
  peu sollicitée ; c'est la pression mémoire externe qui a déclenché les pauses. Estimations
  fixes par worker (90 MiB) et par tâche (5 MiB) à calibrer sur la charge réelle.
- **Disque non rempli** pour tester le seuil `disk_reserve` (512 MiB).

## 8. Ce dont j'ai besoin

1. Le vrai code de calcul pulse-essaim (fonction par bloc, format des poids, graine de la clé).
2. Confirmation de l'unité du plafond (6,21 Gio retenu ; si 6,21 Go décimaux, conclusion inchangée).
3. Les vraies étapes à découper si le processus dépasse le réseau de neurones (spécialistes 99 octets,
   génération de texte).
4. La politique de durabilité attendue : cache page accepté (comme ici) ou `fsync` des payloads.
