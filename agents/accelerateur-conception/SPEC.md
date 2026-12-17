# SPEC — Accélérateur de gestion des paquets de calcul (pulse-essaim)

Statut : implémenté et testé dans `agents/accelerateur-conception/accel/`.
Règle absolue respectée : **aucun compromis sauf la vitesse**. L'accélérateur
est une couche ajoutée autour des mêmes fonctions de calcul. Il ne modifie ni le
modèle, ni les formules, ni l'ordre des unités, ni l'ordre des réductions
flottantes. Le moteur de référence `agents/paquets-calcul/engine.py` est laissé
intact dans la branche (copie inchangée) et sert de témoin de comparaison.

---

## 1. Problème mesuré

Dans le moteur de référence (`PacketEngine`), la gestion coûte cher sur les
petites unités et les petits paquets :

1. **SQLite par paquet** : chaque paquet fait `SELECT` de la file, `DELETE`/`UPDATE`
   des lignes consommées, `INSERT` dans `parts`, et un `commit` par lots.
2. **Re-picklage du reste de lot** : quand un paquet ne consomme qu'une partie
   d'un BLOB picklé, le reste est re-picklé et réécrit à chaque paquet (coût
   quadratique). Le moteur plafonne aussi la taille des lots à
   `max_packet_units`, ce qui fragmente les micro-paquets en milliers de lignes.
3. **Écriture synchrone** : `write` + `sha256` sur le thread de calcul, ordre
   strict, un appel système par paquet.
4. **Gouverneur** : `stat` sur les fichiers SQLite à chaque paquet
   (`_current_disk_bytes` → 3 `os.path.getsize`), mesures CPU/RAM système et
   compteur CPU à chaque paquet, thread d'échantillonnage à 5 ms.
5. **Windows** : `resources.py` lit `/proc`, donc le moteur de référence ne
   mesure rien sous Windows sans adaptateur. L'accélérateur fournit un backend
   Win32 natif.

---

## 2. Interface d'appel (identique au moteur existant)

L'accélérateur expose `AcceleratedPacketEngine` avec la même surface publique
que `PacketEngine` :

```python
from accel import AcceleratedPacketEngine, AccelConfig

eng = AcceleratedPacketEngine(workdir, AccelConfig(...))
total, spool_s = eng.enqueue(units, bytes_per_unit)
result = eng.run(
    name, units, compute, bytes_per_unit,
    destination=None, keep_parts=True, log_events=True,
    disk_bytes_per_unit=None,
)
# result : RunResult (mêmes champs que le moteur de référence)
sha = eng.merge_parts(destination)            # ordre exact des parties
for chunk in eng.iter_parts(chunk_size=...):  # chunks identiques au moteur
    ...
acc = eng.ordered_reduce(initial, step)       # même ordre d'appel de step
eng.part_count(); eng.part_file_count(); eng.pending_units()
eng.close()
```

- `compute(units)` reçoit **les mêmes unités dans le même ordre** : un objet
  `range(start, stop, step)` pour les intervalles contigus, une `list` pour les
  unités génériques. Il retourne `bytes`, `bytearray` ou `memoryview`.
- `AccelConfig` reprend tous les champs de `EngineConfig` (mêmes noms, mêmes
  défauts : plafond 6,21 Go, marge 0,80, surcoût 64 Mo, marge 64 Mo, rotation
  64 Mo, lots de validation 256 paquets / 8 Mo, garde disque 512 Mo, etc.) et
  ajoute uniquement des options internes à la couche (voir § 4).
- `AccelConfig.from_base(engine_config)` convertit une configuration existante.
- Les erreurs publiques gardent le même contrat : `DiskLimitExceeded`,
  `MemoryError` après `max_oom_retries` (paquet réduit de moitié et réessayé),
  mêmes messages et champs utiles.
- Aucun changement d'import du côté de l'appelant : seule la classe instanciée
  change. Le modèle et les briques (`bricks.py`, `kernels.c`, palier 10.1,
  palier 2) ne sont pas modifiés.

---

## 3. Ce qui est déplacé (gestion uniquement)

| Aspect | Moteur de référence | Accélérateur |
|---|---|---|
| File d'attente | table SQLite `queue`, lignes `range`/`payload`, `SELECT/UPDATE/DELETE` par paquet | journal binaire en ajout seul `queue.journal` (en-tête magique + type + longueur + CRC32), enregistrements `ENQ_RANGE`, `ENQ_PAYLOAD`, `PACKET` ; validations groupées en **un seul `write`** |
| Unités génériques | BLOB picklés dans SQLite, reste re-picklé dans la ligne | `payload.bin` en ajout seul, découpage en tranches lues via offset ; le lot de tête est décodé **une fois** puis tranché, sans jamais re-pickler |
| Index des parties | table SQLite `parts` | enregistrements `PACKET` du journal, ordre de validation conservé |
| Écriture des parties | synchrone sur le thread de calcul, non tamponnée par paquet | `AsyncPartWriter` : thread d'E/S, file bornée à 2 paquets en vol (double tampon), SHA-256 calculé par le thread d'E/S, fichier tamponné 1 Mo, `flush` avant validation du journal ; rotation de fichiers identique (`part_rotate_bytes`) |
| Petites sorties | un `write` + hash par paquet | coalescence en blocs contigus ≤ 1 Mo écrits en un seul ticket (`coalesce_small`, seuil 64 Ko) ; hash par paquet côté thread principal (petit coût) |
| Gouverneur | `stat` disque + CPU système + RAM + compteur CPU à chaque paquet | tailles disque suivies en mémoire (zéro `stat`), mesures CPU/RAM système mutualisées sur 20 ms (`governor_refresh_s`), RSS lu à chaque paquet, pic RSS échantillonné (5 ms) et pic exact `PeakWorkingSetSize` en fin de paquet |
| Échantillonneur | thread 5 ms, `mem_available` à chaque reset | reset léger (pic RSS seulement), RAM système mutualisée |
| Reprise | relire SQLite, transaction non validée annulée | relecture séquentielle du journal avec CRC32 ; une queue tronquée/corrompue est ignorée et tronquée au dernier enregistrement valide ; les parties déjà validées restent indexées |
| Fusion | lecture fichier 1 Mo | idem, option `use_mmap_read` désactivée par défaut (mesurée sans gain) ; écriture `.tmp` + `os.replace` |
| Checkpoint (hors moteur, pour l'entraînement) | `torch.save` tmp + `os.replace` sur le thread de calcul | `AsyncCheckpointWriter` : sérialisation sur le thread principal, écriture + remplacement atomique sur un thread borné à 2 checkpoints en vol |
| Mesures Windows | `/proc` Linux uniquement | `resources_nt` : `GetProcessMemoryInfo`, `GlobalMemoryStatusEx`, `GetSystemTimes` par ctypes, repli `psutil` ; priorité abaissée optionnelle |

Fichiers ajoutés (couche `accel/`) :

- `accel/resources_nt.py` — mesures réelles Windows, même API que `resources.py`.
- `accel/journal.py` — journal binaire, file + index des parties, reprise.
- `accel/io_async.py` — écriture asynchrone double tampon, coalescence, prélecture des lots.
- `accel/fast_engine.py` — `AcceleratedPacketEngine`, `AccelConfig`, résultat/événements.
- `accel/ckpt_async.py` — écriture de checkpoints asynchrone bornée.
- `accel/baseline_loader.py` — chargement du moteur de référence inchangé avec shim Windows pour la comparaison.
- `accel/socle_common.py`, `accel/measure_socle.py` — accès lecture seule aux poids/corpus du socle et mesure des pas réels.
- `run_tests.py`, `bench_packets.py`, `bench_options.py`, `profile_packets.py`, `run_measure_socle.py` — tests et bancs.

---

## 4. Options propres à la couche (défauts)

| Option | Défaut | Rôle |
|---|---:|---|
| `use_async_writer` | `True` | thread d'écriture des parties (sinon écriture synchrone tamponnée) |
| `max_inflight_parts` | `2` | borne RAM des sorties en vol (double tampon) |
| `use_prefetch` | `True` | prélecture/décodage du lot picklé suivant pendant le calcul |
| `hash_in_writer` | `True` | SHA-256 des parties calculé dans le thread d'E/S |
| `fsync_journal` | `False` | `fsync` du journal à chaque validation groupée (même durabilité que `synchronous=NORMAL` par défaut) |
| `use_sampler` | `True` | échantillonneur RSS 5 ms pour le pic par paquet |
| `use_mmap_read` | `False` | lecture mmap des parties lors de la fusion (option ; mesurée sans gain sur Windows) |
| `governor_refresh_s` | `0.02` | période de mutualisation des mesures CPU/RAM système (RSS lu à chaque paquet) |
| `coalesce_small` | `True` | regrouper les sorties ≤ `coalesce_max_bytes` |
| `coalesce_max_bytes` | `65 536` | seuil de « petite sortie » |
| `coalesce_chunk_bytes` | `1 048 576` | taille maximale d'un bloc écrit groupé |

Toutes les other garanties du moteur de référence restent actives : marge 80 %
du plafond mesuré, surcoût fixe + marge de sécurité, garde-fou disque préflight
et par paquet, réduction de paquet sur `MemoryError`, rotation des parties,
nettoyage `keep_parts=False`.

---

## 5. Garanties d'invariance bit à bit

1. **Aucune opération flottante** n'est ajoutée ni réordonnée par
   l'accélérateur. Il ne fait que transporter, hacher (SHA-256 pour les
   métadonnées) et écrire des octets déjà produits par `compute`.
2. **Même entrée, même ordre** : pour une file donnée, `compute` reçoit les
   unités dans l'ordre exact de la file ; une découpe en paquets différente
   (gouverneur, `max_packet_units`) ne change pas la concaténation des sorties
   par unité, comme le moteur de référence.
3. **Même flux d'octets** : `iter_parts` rend les parties dans l'ordre de
   validation et avec les mêmes frontières de morceaux (`min(chunk_size,
   restant)` par partie). `ordered_reduce` applique donc `step` sur exactement
   la même séquence d'octets ; une somme flottante élément par élément garde le
   même ordre d'addition, au bit près.
4. **Validation avant journal** : une partie est écrite et `flush`ée vers l'OS
   avant d'être enregistrée dans le journal ; un crash laisse une queue non
   validée qui est ignorée/tronquée à la reprise (même sémantique que le
   rollback SQLite d'un lot non validé).
5. **Ordre des écritures** : tous les tickets passent par le thread d'écriture
   dans l'ordre de réservation des offsets ; les blocs coalescés sont soumis
   avant tout gros paquet suivant.
6. **Preuve exécutée** (`run_tests.py`, `mesures/invariance.json`) :
   - 4 cas synthétiques (range/payload, 2 tailles de paquet) : SHA égaux
     témoin / accélérateur / référence directe ;
   - réduction flottante `<d` sur 6 000 valeurs, paquets 37 et 501 : bits
     identiques à la somme séquentielle, y compris après reprise ;
   - reprise après panne simulée au 4e paquet, rotation à 2 Ko, queue tronquée :
     sortie finale identique ;
   - **pas réels du socle** (base `base_s0.pt`, corpus `e10_tok.pt`, pas
     2801–2804) : moteur de référence (paquet 1) et accélérateur (paquets 1 et 2)
     donnent les **mêmes empreintes SHA-256 des poids finaux, des instantanés de
     poids et les mêmes pertes (hexadécimal flottant)** que la boucle directe.
7. **Limite de validité** : comme pour le moteur de référence, l'invariance
   repose sur des unités indépendantes ou traitées dans l'ordre (une unité ne
   dépend pas d'un état aléatoire non déterministe extérieur). L'accélérateur
   ne change pas cette hypothèse.

---

## 6. Garanties de RAM et de disque

- **File sur disque** : les unités génériques sont picklées par lots bornés
  (`payload_chunk_bytes` = 8 Mo, max 5 000 unités, minimum 32) et écrites dans
  `payload.bin` ; seul le lot de tête est décodé en RAM (un lot à la fois).
  Les intervalles sont des descripteurs de quelques dizaines d'octets.
- **Sorties en vol** : file d'écriture bornée à `max_inflight_parts` = 2
  paquets ; les petites sorties sont regroupées en blocs ≤ 1 Mo avant envoi ;
  les octets repris par le thread d'écriture sont libérés dès l'écriture.
- **Journal** : buffer d'enregistrements borné par `commit_every_bytes` (8 Mo)
  / `commit_every_packets` (256), vidé en un `write`.
- **Gouverneur** : même formule de sécurité que le moteur de référence
  (`safety_fraction` × plafond mesuré, `safety_fraction` × RAM disponible,
  surcoût fixe et marge de sécurité), avec en plus le pic réel
  `PeakWorkingSetSize` et un throttling mémoire système. En cas de pic non
  prévu, `est_bpu` augmente (retour d'expérience) et un `MemoryError` réduit le
  paquet de moitié et réessaie sans perdre la file.
- **Garde-fou disque** : préflight et contrôle par paquet identiques (réserve
  512 Mo par défaut, quota possible pour les tests).
- **Métadonnées disque** : le journal ne contient que de petits
  enregistrements (une dizaine d'octets par unité pour un intervalle, ~80
  octets par paquet) ; pas de réécriture du reste de lot.

---

## 7. Spécificités Windows

- `resources_nt.py` remplace `/proc` par les API Win32 natives via `ctypes` :
  `GetProcessMemoryInfo` (RSS courant + pic `PeakWorkingSetSize`),
  `GlobalMemoryStatusEx` (RAM totale/disponible), `GetSystemTimes` (CPU
  système), avec repli `psutil`. Coût mesuré : 3–8 µs par appel Win32 contre
  17–81 µs pour `psutil` (voir `mesures/invariance.json`).
- `SetPriorityClass(BELOW_NORMAL_PRIORITY_CLASS)` disponible pour rester
  modéré sur un PC partagé (1 thread, processus lourd unique).
- Fichiers : ouverture tamponnée 1 Mo, `flush` avant validation, fermeture des
  descripteurs avant `mmap`/suppression (Windows interdit de renommer/supprimer
  un fichier ouvert), remplacement atomique par `os.replace`.
- L'écriture asynchrone et la coalescence évitent des milliers d'appels
  système `write` sur Windows, où chaque appel est coûteux.
- En cas de crash (processus tué, coupure), le journal est relu avec CRC32 ;
  la queue tronquée est ignorée et tronquée, sans perte des paquets validés.

---

## 8. Reprise et exploitation

- Reprise : rouvrir `AcceleratedPacketEngine(workdir)` puis appeler `run(name,
  [], compute, bpu)` (comme le moteur de référence) ; la file restante et les
  parties validées sont reconstruites depuis `queue.journal`.
- Les fichiers de travail de l'accélérateur (`queue.journal`, `payload.bin`,
  `parts/`) sont propres à son dossier de travail ; le format SQLite du moteur
  de référence n'est pas migré (aucune modification du moteur existant).
- Retour arrière immédiat : réinstancier `PacketEngine` sur un dossier neuf ou
  existant au format SQLite ; aucune dépendance du modèle n'est touchée.
- Les runs longs sont détachés et reprenables par le journal ; les bancs sont
  des sous-processus séquentiels à 1 thread.
