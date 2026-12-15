# Synthese R1 par etapes (genere par report_r1.py)

## Avant (execution normale, un processus) / apres (moteur par etapes)

| cas | config | jetons train | avant pic RSS (Mo) | apres pic RSS (Mo) | pic a l'etape | avant mur (s) | apres mur (s) | apres calcul (s) | identique au bit |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| 10M_bpe1024 | bpe1024, 10000000 car., tokchars 10000000, 5 paquet(s) | 4065979 | 1403,8 | 1031,3 | train_bpe | 19,12 | 22,36 | 17,96 | oui |
| 10M_bpe1024_tok3M | bpe1024, 10000000 car., tokchars 3000000, 5 paquet(s) | 4143061 | 944,7 | 481,4 | encode_03 | 13,47 | 15,39 | 11,36 | oui |
| 15M_bpe1024 | bpe1024, 15572068 car., tokchars 3000000, 8 paquet(s) | 6575076 | 936,5 | 497,3 | encode_05 | 19,36 | 23,64 | 18,17 | oui |
| 1M_bpe512 | bpe512, 1000000 car., tokchars 1000000, 1 paquet(s) | 489037 | 531,2 | 252,3 | encode_00 | 3,89 | 4,84 | 1,98 | oui |

Note : pour `concat_train`, le moteur amont calcule `input_bytes` apres avoir libere les paquets ; lire la colonne `libere (Mo)`.

## Detail par etape

### 10M_bpe1024 (bpe1024, 10000000 car.)

| etape | statut | mur (s) | calcul (s) | pic RSS (Mo) | RSS fin (Mo) | alloue (Mo) | entrees (Mo) | sorties (Mo) | libere (Mo) | disque libre avant (Go) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prep_train | ok | 0,629 | 0,181 | 44,2 | 39,8 | 20,0 | 0,0 | 20,6 | 0,0 | 30,63 |
| prep_valid | ok | 0,436 | 0,037 | 39,1 | 38,1 | 0,1 | 0,0 | 0,1 | 0,0 | 30,61 |
| train_bpe | ok | 8,149 | 7,742 | 1031,3 | 730,3 | 20,0 | 10,3 | 0,1 | 0,0 | 30,61 |
| encode_00 | ok | 2,456 | 1,988 | 473,0 | 229,0 | 13,0 | 10,3 | 6,5 | 0,0 | 30,61 |
| encode_01 | ok | 2,342 | 1,941 | 469,5 | 227,5 | 12,8 | 10,3 | 6,4 | 0,0 | 30,60 |
| encode_02 | ok | 2,274 | 1,891 | 474,2 | 230,6 | 12,7 | 10,3 | 6,3 | 0,0 | 30,60 |
| encode_03 | ok | 2,239 | 1,869 | 477,4 | 232,4 | 13,2 | 10,3 | 6,6 | 0,0 | 30,59 |
| encode_04 | ok | 2,259 | 1,892 | 469,7 | 232,3 | 13,4 | 10,3 | 6,7 | 0,0 | 30,59 |
| concat_train | ok | 0,628 | 0,218 | 90,0 | 44,2 | 4,0 | 0,0 | 32,5 | 32,5 | 30,58 |
| encode_valid | ok | 0,517 | 0,117 | 61,0 | 53,5 | 0,7 | 0,2 | 0,3 | 0,0 | 30,58 |
| manifest | ok | 0,429 | 0,083 | 39,6 | 38,1 | 0,0 | 53,6 | 0,0 | 0,0 | — |

Temoin normal : mur 19,12 s (import compris), CPU 20,04 s, pic RSS 1403,8 Mo ; segments : import 1,78 s, preparation 0,04 s, BPE 6,38 s, encodage 10,56 s ; 4065979 jetons train, 41638 validation, 2,4594 car./jeton.

### 10M_bpe1024_tok3M (bpe1024, 10000000 car.)

| etape | statut | mur (s) | calcul (s) | pic RSS (Mo) | RSS fin (Mo) | alloue (Mo) | entrees (Mo) | sorties (Mo) | libere (Mo) | disque libre avant (Go) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prep_train | ok | 0,560 | 0,204 | 43,9 | 39,8 | 20,0 | 0,0 | 13,4 | 0,0 | 30,78 |
| prep_valid | ok | 0,397 | 0,041 | 39,0 | 38,0 | 0,1 | 0,0 | 0,1 | 0,0 | 30,77 |
| train_bpe | ok | 2,000 | 1,633 | 338,8 | 260,6 | 6,0 | 3,1 | 0,1 | 0,0 | 30,77 |
| encode_00 | ok | 2,300 | 1,863 | 471,9 | 229,1 | 12,8 | 10,3 | 6,4 | 0,0 | 30,77 |
| encode_01 | ok | 2,083 | 1,742 | 468,7 | 226,6 | 12,7 | 10,3 | 6,4 | 0,0 | 30,76 |
| encode_02 | ok | 2,182 | 1,789 | 480,1 | 234,0 | 13,4 | 10,3 | 6,7 | 0,0 | 30,75 |
| encode_03 | ok | 2,178 | 1,823 | 481,4 | 234,5 | 13,6 | 10,3 | 6,8 | 0,0 | 30,75 |
| encode_04 | ok | 2,290 | 1,911 | 472,7 | 234,0 | 13,8 | 10,3 | 6,9 | 0,0 | 30,74 |
| concat_train | ok | 0,528 | 0,164 | 90,8 | 44,0 | 4,0 | 0,0 | 33,1 | 33,1 | 30,73 |
| encode_valid | ok | 0,443 | 0,105 | 60,9 | 53,5 | 0,7 | 0,2 | 0,3 | 0,0 | 30,73 |
| manifest | ok | 0,432 | 0,082 | 39,6 | 38,0 | 0,0 | 47,0 | 0,0 | 0,0 | — |

Temoin normal : mur 13,47 s (import compris), CPU 14,09 s, pic RSS 944,7 Mo ; segments : import 1,97 s, preparation 0,05 s, BPE 1,42 s, encodage 9,53 s ; 4143061 jetons train, 42393 validation, 2,4137 car./jeton.

### 15M_bpe1024 (bpe1024, 15572068 car.)

| etape | statut | mur (s) | calcul (s) | pic RSS (Mo) | RSS fin (Mo) | alloue (Mo) | entrees (Mo) | sorties (Mo) | libere (Mo) | disque libre avant (Go) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prep_train | ok | 0,669 | 0,189 | 44,5 | 39,8 | 31,1 | 0,0 | 19,1 | 0,0 | 30,51 |
| prep_valid | ok | 0,423 | 0,038 | 39,1 | 38,1 | 0,1 | 0,0 | 0,1 | 0,0 | 30,49 |
| train_bpe | ok | 2,669 | 2,235 | 338,7 | 261,1 | 6,0 | 3,1 | 0,1 | 0,0 | 30,49 |
| encode_00 | ok | 2,358 | 1,944 | 483,3 | 229,3 | 12,8 | 16,1 | 6,4 | 0,0 | 30,49 |
| encode_01 | ok | 2,254 | 1,820 | 480,0 | 226,8 | 12,7 | 16,1 | 6,4 | 0,0 | 30,48 |
| encode_02 | ok | 2,226 | 1,871 | 491,2 | 234,0 | 13,4 | 16,1 | 6,7 | 0,0 | 30,47 |
| encode_03 | ok | 2,337 | 1,974 | 492,3 | 234,3 | 13,6 | 16,1 | 6,8 | 0,0 | 30,47 |
| encode_04 | ok | 2,469 | 2,034 | 483,7 | 234,1 | 13,8 | 16,1 | 6,9 | 0,0 | 30,46 |
| encode_05 | ok | 2,675 | 2,251 | 497,3 | 239,2 | 14,0 | 16,1 | 7,0 | 0,0 | 30,45 |
| encode_06 | ok | 2,291 | 1,974 | 495,4 | 240,6 | 14,4 | 16,1 | 7,2 | 0,0 | 30,45 |
| encode_07 | ok | 1,731 | 1,351 | 386,9 | 193,1 | 10,5 | 16,1 | 5,3 | 0,0 | 30,44 |
| concat_train | ok | 0,633 | 0,289 | 106,7 | 44,2 | 4,0 | 0,0 | 52,6 | 52,6 | 30,43 |
| encode_valid | ok | 0,426 | 0,101 | 61,1 | 53,7 | 0,7 | 0,2 | 0,3 | 0,0 | 30,43 |
| manifest | ok | 0,483 | 0,097 | 39,3 | 37,7 | 0,0 | 72,2 | 0,0 | 0,0 | — |

Temoin normal : mur 19,36 s (import compris), CPU 20,06 s, pic RSS 936,5 Mo ; segments : import 1,77 s, preparation 0,09 s, BPE 1,58 s, encodage 15,37 s ; 6575076 jetons train, 42393 validation, 2,3683 car./jeton.

### 1M_bpe512 (bpe512, 1000000 car.)

| etape | statut | mur (s) | calcul (s) | pic RSS (Mo) | RSS fin (Mo) | alloue (Mo) | entrees (Mo) | sorties (Mo) | libere (Mo) | disque libre avant (Go) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prep_train | ok | 0,495 | 0,091 | 40,3 | 37,8 | 2,0 | 0,0 | 2,1 | 0,0 | 30,79 |
| prep_valid | ok | 0,472 | 0,070 | 39,2 | 37,9 | 0,1 | 0,0 | 0,1 | 0,0 | 30,78 |
| train_bpe | ok | 0,958 | 0,579 | 147,6 | 118,6 | 2,0 | 1,0 | 0,0 | 0,0 | 30,78 |
| encode_00 | ok | 1,438 | 0,984 | 252,3 | 144,2 | 7,8 | 1,0 | 3,9 | 0,0 | 30,78 |
| concat_train | ok | 0,488 | 0,084 | 49,8 | 39,9 | 4,0 | 0,0 | 3,9 | 3,9 | 30,78 |
| encode_valid | ok | 0,537 | 0,115 | 62,0 | 54,5 | 0,8 | 0,1 | 0,4 | 0,0 | 30,78 |
| manifest | ok | 0,455 | 0,053 | 39,3 | 37,8 | 0,0 | 6,5 | 0,0 | 0,0 | — |

Temoin normal : mur 3,89 s (import compris), CPU 4,21 s, pic RSS 531,2 Mo ; segments : import 2,03 s, preparation 0,00 s, BPE 0,57 s, encodage 1,24 s ; 489037 jetons train, 50746 validation, 2,0448 car./jeton.

## Gardes

- Memoire (seuil de test 80,0 Mo) : statut `guard_killed`, pic 82,6 Mo, tue par la garde = True ; seuil de production 5,80 Go (marge 0,41 Go sous 6,21 Go, 0,24 Go sous l'OOM observe a 6,04 Go).
- Disque (marge impossible 10^15 o) : statut `error`, sorties ecrites = False ; message : `RuntimeError: garde disque: libre=30433345536 octets, besoin=1000000, marge=1000000000000000 -> refus (reste 30432345536)`.
