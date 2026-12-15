# R1 — tokenisation BPE et données : exécution par étapes et par paquets

Date : 15 décembre 2026. Machine : 2 cœurs, 8 321 654 784 octets de RAM (7,75 Gio),
~30 Go libres sur `/workspace`, Python 3.12, `tokenizers` 0.23.3, numpy 2.5.5,
torch 2.15.0+cpu.

Sources :
- moteur `pulse_essaim` (`engine.py`, `ckpt.py`, `measure.py`, `__init__.py`) repris
  tel quel de la branche `freebuff/etapes`, commit
  `349932b4e9af4d0b4b66a18dfce8cf7533bdeef5` (fichiers inchangés dans
  `code/pulse_essaim/`).
- branche `freebuff/paquets-calcul` : **absente du dépôt distant** au moment de la
  récupération. `git ls-remote --heads` (15/12/2026) liste 15 branches, aucune
  `freebuff/paquets-calcul` ; aucun fichier `paquet` dans l'arbre d'aucune branche.
  Les quatre corrections connues de la consigne (ordre exact des additions, gros
  paquets, garde-fou disque, marge avant l'OOM) sont appliquées directement dans
  `code/pulse_essaim/r1_stages.py` et `code/run_r1.py`.

## 1. Ce que j'ai branché sur le moteur

Chaque étape est un processus séparé ; le parent ne garde aucun tableau. Les
entrées/sorties sont des fichiers dans `<run_dir>/ckpt/<étape>/`. Le plan est
construit par `code/run_r1.py` :

| étape | rôle | entrées → sorties |
|---|---|---|
| `prep_train` | livres `TRAIN_IDS` dans l'ordre, joints par `\n`, tronqués à `chars` ; `toktext` = préfixe `tokchars` (écriture en flux, livre par livre) | corpus → `train.txt`, `toktext.txt` |
| `prep_valid` | livre 17489, 100 000 caractères | corpus → `valid.txt` |
| `train_bpe` | `ByteLevelBPETokenizer`, `vocab_size=V`, `min_frequency=2`, sur `toktext` | `toktext.txt` → `bpe.json`, `bpe_meta.json` |
| `encode_00` … `encode_NN` | un paquet = **2 000 000 de caractères** (même tranche que `tokexp.enc`), ids int64 | `bpe.json` + `train.txt` → `ids.npy` |
| `concat_train` | concaténation stricte des paquets 0..N-1 en **memmap** disque ; les paquets sont libérés après succès | paquets → `train_ids.npy` |
| `encode_valid` | encodage validation par tranches de 2 M, dans l'ordre | `bpe.json` + `valid.txt` → `valid_ids.npy` |
| `manifest` | SHA-256 et tailles de tous les fichiers R1 | fichiers → `manifest.json` |

Les données préparées restent sur disque (`ckpt/prep_train/`, `ckpt/prep_valid/`,
`ckpt/train_bpe/bpe.json`, `ckpt/concat_train/train_ids.npy`,
`ckpt/encode_valid/valid_ids.npy`, `ckpt/manifest/manifest.json`). Seuls les
paquets d'encodage sont supprimés après `concat_train` (32,5 Mo libérés à 10 M,
52,6 Mo à 15,57 M ; chiffres dans `mesures/synthese.md`).

Commande type (exécutée depuis `code/`) :

```bash
python3 run_r1.py --tok bpe1024 --chars 10000000 --tokchars 10000000 --seed 0 \
    --corpus-dir ../../corpus --run-dir ../../etapes_runs/run_10M_t10
```

## 2. Invariance au bit près : OUI

`code/ref_normal.py` exécute le chemin normal de `tokexp.py` dans un seul processus
(fonctions `raw_train_text`, `get_tokenizer`, `enc`, `valid_text` appelées telles
quelles). `code/compare.py` compare les fichiers octet par octet (SHA-256) et les
tableaux avec `np.array_equal` après relecture.

| cas | configuration | jetons train | jetons valid | `bpe.json` (SHA-256, 16 car.) | `train_ids.npy` (SHA-256, 16 car.) | `valid_ids.npy` (SHA-256, 16 car.) | identique au bit |
|---|---|---:|---:|---|---|---|---|
| `1M_bpe512` | bpe512, 1 000 000 car., tokchars 1 000 000, 1 paquet | 489 037 | 50 746 | `e23727fb93b68bc5` | `21c1f8c9d2f55216` | `010e764153fda5d3` | **oui** |
| `10M_bpe1024_tok3M` | bpe1024, 10 000 000 car., tokchars 3 000 000, 5 paquets | 4 143 061 | 42 393 | `04307387e14c9b8f` | `504c0712327c408f` | `26eb85b0cf104a53` | **oui** |
| `10M_bpe1024` | bpe1024, 10 000 000 car., tokchars 10 000 000, 5 paquets | 4 065 979 | 41 638 | `afaba37bea919100` | `fe28876f94c6d405` | `bbc09b8851db71df` | **oui** |
| `15M_bpe1024` | bpe1024, 15 572 068 car., tokchars 3 000 000, 8 paquets | 6 575 076 | 42 393 | `04307387e14c9b8f` | `8ed78b384359fb85` | `26eb85b0cf104a53` | **oui** |

Pour chaque cas, les 6 fichiers comparés sont identiques : `bpe.json`, `train.txt`,
`toktext.txt`, `valid.txt`, `train_ids.npy`, `valid_ids.npy` (dtype int64, mêmes
formes, mêmes valeurs). Sortie de `compare.py` :

```text
bpe.json         identique=True sha_ref=afaba37bea91 sha_run=afaba37bea91
train.txt        identique=True sha_ref=0dd6412ce760 sha_run=0dd6412ce760
toktext.txt      identique=True sha_ref=0dd6412ce760 sha_run=0dd6412ce760
valid.txt        identique=True sha_ref=ba50fae9718c sha_run=ba50fae9718c
train_ids.npy    identique=True sha_ref=fe28876f94c6 sha_run=fe28876f94c6 tokens=[4065979]
valid_ids.npy    identique=True sha_ref=bbc09b8851db sha_run=bbc09b8851db tokens=[41638]
TOUT IDENTIQUE AU BIT PRES: True
```

Les preuves complètes (SHA-256 entiers, premiers/derniers jetons) sont dans
`mesures/<cas>/invariance.json`.

**Bonus : tokenizers historiques identiques.** Les fichiers frais retrouvent
exactement les tokenizers de la campagne (`mesures/tokenizers_historiques.json`) :

| historique | frais | SHA-256 égal |
|---|---|---|
| `tok/bpe512_1000000_0` | `1M_bpe512/bpe.json` | oui, `e23727fb93b68bc5e78806b99ddbd8583266f0895ead0a8d73a5f3bb7baf3173` |
| `tok/bpe1024_3000000_0` | `10M_bpe1024_tok3M/bpe.json` | oui, `04307387e14c9b8f8a795bf1a771e9dda5383653c43f305dafed7e1493cfa7e2` |
| `tok/bpe1024_10000000_0` | `10M_bpe1024/bpe.json` | oui, `afaba37bea9191003e4a9d2cc777ae4005f120fa9834c9d6f19af534f5211b9a` |

Remarque constatée : avec `tokenizers` 0.23.3, `tk.save(path)` écrit **un seul
fichier JSON** à `path` (pas `path-vocab.json` / `path-merges.txt`). Or
`tokexp.get_tokenizer` teste l'existence de `path-vocab.json` pour réutiliser le
cache : ce test est donc toujours faux et `tokexp` réapprend le BPE à chaque run.
Les étapes font de même (`train_bpe` toujours exécutée) et produisent le même
fichier. Les étapes chargent le tokenizer avec `Tokenizer.from_file`, ce qui donne
les mêmes jetons que le tokenizer entraîné en mémoire.

## 3. Mémoire et temps, avant / après

« Avant » = `ref_normal.py`, un seul processus, import de `tokexp` compris (donc
torch : environ 2 s et ~0,5 Go de RSS, comme dans un run normal). « Après » = pic
RSS maximal d'une étape worker (le parent ne grossit pas) ; mur = somme des temps
muraux des étapes ; calcul = somme des temps `compute_s` des workers.

| cas | avant pic RSS (Mo) | après pic RSS (Mo) | pic à l'étape | avant mur (s) | après mur (s) | après calcul (s) |
|---|---:|---:|---|---:|---:|---:|
| `1M_bpe512` | 531,2 | 252,3 | `encode_00` | 3,89 | 4,84 | 1,98 |
| `10M_bpe1024` | 1 403,8 | 1 031,3 | `train_bpe` | 19,12 | 22,36 | 17,96 |
| `10M_bpe1024_tok3M` | 944,7 | 481,4 | `encode_03` | 13,47 | 15,39 | 11,36 |
| `15M_bpe1024` | 936,5 | 497,3 | `encode_05` | 19,36 | 23,64 | 18,17 |

- **Pic mémoire** : −26,5 % (10 M, BPE appris sur 10 M), −49,0 % (10 M, BPE appris
  sur 3 M), −46,9 % (15,57 M) et −52,5 % (1 M). Le pic de `encode_*` est borné par
  le paquet de 2 M de caractères (469 à 497 Mo selon le cas), indépendamment de la
  taille totale du corpus. À 10 M avec BPE appris sur 10 M, le pic est `train_bpe`
  (1 031 Mo) ; apprendre le BPE sur 3 M le ramène à 339 Mo et le pic global à 481 Mo.
- **Temps** : le temps mural augmente de +14,2 % à +24,4 % à cause du démarrage des
  7 à 14 processus workers (~0,43 à 0,67 s par étape). Le calcul utile est du même
  ordre (10 M : 17,96 s de workers contre 20,04 s CPU côté normal, import torch
  compris ; 15,57 M : 18,17 s contre 20,06 s). Les étapes ne rendent pas le calcul
  plus rapide ; elles plafonnent la RAM.

Détail par étape pour les deux points principaux (tous les cas sont dans
`mesures/synthese.md`, données brutes dans `mesures/<cas>/trace.jsonl`) :

### `10M_bpe1024` (bpe1024, 10 000 000 car., tokchars 10 000 000)

| étape | statut | mur (s) | calcul (s) | pic RSS (Mo) | RSS fin (Mo) | alloué (Mo) | sorties (Mo) | libéré (Mo) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| prep_train | ok | 0,629 | 0,181 | 44,2 | 39,8 | 20,0 | 20,6 | 0,0 |
| prep_valid | ok | 0,436 | 0,037 | 39,1 | 38,1 | 0,1 | 0,1 | 0,0 |
| train_bpe | ok | 8,149 | 7,742 | **1 031,3** | 730,3 | 20,0 | 0,1 | 0,0 |
| encode_00 | ok | 2,456 | 1,988 | 473,0 | 229,0 | 13,0 | 6,5 | 0,0 |
| encode_01 | ok | 2,342 | 1,941 | 469,5 | 227,5 | 12,8 | 6,4 | 0,0 |
| encode_02 | ok | 2,274 | 1,891 | 474,2 | 230,6 | 12,7 | 6,3 | 0,0 |
| encode_03 | ok | 2,239 | 1,869 | 477,4 | 232,4 | 13,2 | 6,6 | 0,0 |
| encode_04 | ok | 2,259 | 1,892 | 469,7 | 232,3 | 13,4 | 6,7 | 0,0 |
| concat_train | ok | 0,628 | 0,218 | 90,0 | 44,2 | 4,0 | 32,5 | 32,5 |
| encode_valid | ok | 0,517 | 0,117 | 61,0 | 53,5 | 0,7 | 0,3 | 0,0 |
| manifest | ok | 0,429 | 0,083 | 39,6 | 38,1 | 0,0 | 0,0 | 0,0 |

### `15M_bpe1024` (bpe1024, 15 572 068 car., tokchars 3 000 000, 8 paquets)

| étape | statut | mur (s) | calcul (s) | pic RSS (Mo) | RSS fin (Mo) | alloué (Mo) | sorties (Mo) | libéré (Mo) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| prep_train | ok | 0,669 | 0,189 | 44,5 | 39,8 | 31,1 | 19,1 | 0,0 |
| prep_valid | ok | 0,423 | 0,038 | 39,1 | 38,1 | 0,1 | 0,1 | 0,0 |
| train_bpe | ok | 2,669 | 2,235 | 338,7 | 261,1 | 6,0 | 0,1 | 0,0 |
| encode_00 | ok | 2,358 | 1,944 | 483,3 | 229,3 | 12,8 | 6,4 | 0,0 |
| encode_01 | ok | 2,254 | 1,820 | 480,0 | 226,8 | 12,7 | 6,4 | 0,0 |
| encode_02 | ok | 2,226 | 1,871 | 491,2 | 234,0 | 13,4 | 6,7 | 0,0 |
| encode_03 | ok | 2,337 | 1,974 | 492,3 | 234,3 | 13,6 | 6,8 | 0,0 |
| encode_04 | ok | 2,469 | 2,034 | 483,7 | 234,1 | 13,8 | 6,9 | 0,0 |
| encode_05 | ok | 2,675 | 2,251 | **497,3** | 239,2 | 14,0 | 7,0 | 0,0 |
| encode_06 | ok | 2,291 | 1,974 | 495,4 | 240,6 | 14,4 | 7,2 | 0,0 |
| encode_07 | ok | 1,731 | 1,351 | 386,9 | 193,1 | 10,5 | 5,3 | 0,0 |
| concat_train | ok | 0,633 | 0,289 | 106,7 | 44,2 | 4,0 | 52,6 | 52,6 |
| encode_valid | ok | 0,426 | 0,101 | 61,1 | 53,7 | 0,7 | 0,3 | 0,0 |
| manifest | ok | 0,483 | 0,097 | 39,3 | 37,7 | 0,0 | 0,0 | 0,0 |

Note : pour `concat_train`, le moteur amont (`freebuff/etapes`) calcule
`input_bytes` après avoir libéré les paquets ; lire la colonne `libéré`. Les
traces gardent la valeur exacte dans `freed_bytes`.

## 4. Les quatre corrections connues

### 4.1 Ordre exact des additions
- Corpus : les livres sont écrits dans l'ordre strict de `TRAIN_IDS`, séparés par
  `\n`, et tronqués au caractère près (`prep_train`) ; les SHA-256 des textes
  coincident avec `raw_train_text` de `tokexp`.
- Encodage : les paquets sont numérotés de 0 à N-1 ; `concat_train` trie les clés
  `packet_000…`, **vérifie** `indices == [0..N-1]` (sinon exception), additionne
  les longueurs en entier dans cet ordre, puis copie les paquets dans cet ordre
  dans un memmap et calcule le SHA-256 dans le même ordre. Aucun `set` ni
  parcours de dictionnaire non ordonné n'intervient dans les sorties.
- Preuve : `train_ids.npy` et `valid_ids.npy` ont exactement le même SHA-256 que
  l'exécution normale dans les 4 cas (`invariance.json`).

### 4.2 Gros paquets
- Un paquet d'encodage vaut **exactement 2 000 000 de caractères**, la tranche de
  `tokexp.enc`. `run_r1.py` refuse toute autre valeur : une tranche plus petite
  déplacerait les coupures de mots et casserait l'invariance ; une plus grande
  n'est pas la référence.
- Le corpus est écrit en flux, livre par livre (jamais la chaîne jointe de 30 M en
  RAM). La concaténation finale se fait par `open_memmap` : pic mesuré 50 à 107 Mo
  même pour 6 575 076 jetons (52,6 Mo de données), et les paquets sont libérés
  ensuite.
- Le pic d'un worker `encode_*` reste borné par le paquet (~470–500 Mo), que le
  corpus fasse 1 M, 10 M ou 15,57 M de caractères.

### 4.3 Garde-fou disque
- `r1_stages.disk_check` est appelé avant chaque écriture : refus si
  `libre − besoin < 2 000 000 000` octets (marge 2 Go) ou si
  `run + besoin > 4 000 000 000` (plafond du run). Les valeurs
  (`free_bytes_before`, `need_bytes`, `min_free_bytes`, `max_run_bytes`,
  `free_bytes_after`) sont dans la trace ; préflight avant tout worker dans
  `run_r1.py` (`preflight.json`).
- Test par étape (`guard_test.py`, marge impossible 10^15 o) :
  `RuntimeError: garde disque: libre=30433345536 octets, besoin=1000000,
  marge=1000000000000000 -> refus (reste 30432345536)` ; statut `error`, aucune
  sortie écrite (`mesures/guard_tests.json`).
- Test du préflight :
  `python3 run_r1.py ... --min-free-bytes 1000000000000000` → code retour 1,
  message `RuntimeError: garde disque: libre=30433329152 octets, besoin=50400000,
  marge=1000000000000000 -> refus`, répertoire de run non créé
  (`mesures/preflight_refus.txt`).

### 4.4 Marge avant l'OOM
- Seuil conservé du moteur : **5,80 Go** (`GUARD_BYTES`), soit 0,41 Go sous le
  plafond 6,21 Go et 0,24 Go sous l'OOM noyau observé à 6,04 Go. Le worker a son
  thread de garde (5 ms, `os._exit(42)`) et le parent surveille le RSS toutes les
  ~4 ms puis envoie `SIGKILL`.
- Test de la garde (`guard_test.py`, seuil de test 80 Mo, allocation progressive
  200 Mo) : statut `guard_killed`, tué par la garde = vrai, pic 82,6 Mo, 0,75 s
  (`mesures/guard_tests.json`). Le mécanisme coupe avant le seuil.
- En production, le pic maximal observé est 1 031,3 Mo (10 M avec BPE appris sur
  10 M), soit 18 % du seuil 5,80 Go (marge 4,77 Go) ; pour la recette 15,57 M +
  BPE appris sur 3 M, le pic est 497,3 Mo (marge 5,30 Go).

## 5. Limites et écarts

1. `freebuff/paquets-calcul` n'était pas poussée ; si son code arrive ensuite,
   comparer ses corrections avec celles ci-dessus (`disk_check`, paquet 2 M,
   concaténation ordonnée, seuil 5,80 Go).
2. Seuls les tokenizers `bpeN` sont portés (c'est la brique). Les variantes
   `bytes` et `word` de `tokexp.py` ne passent pas par les étapes.
3. Les variantes de nettoyage (`dedup_exact`, `dedup_near`, `ppl_filter`,
   `sent_short`, `mix`), abandonnées aux tours 1–2 (nulles ou nuisibles), ne sont
   pas portées ; la recette retenue est le corpus brut + BPE.
4. Le temps mural augmente de 14 à 24 % (démarrages de processus). Le calcul total
   est du même ordre ; le gain est la RAM, pas la vitesse.
5. Les fichiers bruts du corpus ne sont pas dans le dépôt (règle « pas de corpus
   brut ») ; pour rejouer, lancer `python3 ../../code/fetch_corpus.py` (écrit
   `code/corpus`, à ne pas committer) et passer `--corpus-dir ../../code/corpus`.
   Les fichiers `bpe.json` produits sont conservés dans `mesures/<cas>/`.

## 6. Rejouer

Depuis `agents/r1-tokenisation/etapes/code/` (corpus dans `../../code/corpus`) :

```bash
python3 ref_normal.py --tok bpe1024 --chars 10000000 --tokchars 10000000 --seed 0 \
    --corpus-dir ../../code/corpus --out-dir /tmp/r1_ref_10M
python3 run_r1.py --tok bpe1024 --chars 10000000 --tokchars 10000000 --seed 0 \
    --corpus-dir ../../code/corpus --run-dir /tmp/r1_run_10M
python3 compare.py --ref /tmp/r1_ref_10M --run /tmp/r1_run_10M \
    --out /tmp/r1_run_10M/invariance.json
python3 guard_test.py /tmp/r1_guard /tmp/r1_guard/guard_tests.json
python3 report_r1.py --mesures-dir ../mesures
```

## 7. Contenu du dossier `etapes/`

- `code/` : `run_r1.py` (plan + préflight), `ref_normal.py` (témoin), `compare.py`
  (invariance), `guard_test.py` (garde mémoire + garde disque), `report_r1.py`
  (synthèse), `pulse_essaim/` (moteur `freebuff/etapes` inchangé + `r1_stages.py`).
- `mesures/` : `synthese.md` et `synthese.json` (tableaux avant/après et par
  étape), `guard_tests.json`, `preflight_refus.txt`, `tokenizers_historiques.json`,
  et un dossier par cas (`trace.jsonl`, `summary.json`, `plan.json`,
  `preflight.json`, `ref.json`, `invariance.json`, `bpe.json`).
- Pas de corpus brut, pas de tableaux `.npy`, pas de `__pycache__`, pas de poids.
