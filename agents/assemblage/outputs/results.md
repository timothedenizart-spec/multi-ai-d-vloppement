## Résultats mesurés (3 graines)

| Graine | Variante | Paramètres | val bpc | test bpc | top-1 test | exactitude sélection test | pic RSS (Go) | temps/passage test (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | base | 605538 | 2.1409 | 2.4501 | 0.2570 | — | 0.53 | 0.2955 |
| 0 | pulse | 614758 | 2.1345 | 2.4465 | 0.2594 | 0.1672 | 3.94 | 0.4720 |
| 1 | base | 605538 | 2.1531 | 2.4535 | 0.2547 | — | 0.53 | 0.3034 |
| 1 | pulse | 614758 | 2.1474 | 2.4504 | 0.2555 | 0.1645 | 3.92 | 0.4092 |
| 2 | base | 605538 | 2.1507 | 2.4481 | 0.2559 | — | 0.53 | 0.3284 |
| 2 | pulse | 614758 | 2.1437 | 2.4444 | 0.2568 | 0.1764 | 3.95 | 0.3431 |
| moy±std | base | — | 2.1482 ± 0.0065 | 2.4506 ± 0.0027 | 0.2559 ± 0.0012 | — | 0.5341 ± 0.0002 | 0.3091 ± 0.0171 |
| moy±std | pulse | — | 2.1419 ± 0.0067 | 2.4471 ± 0.0030 | 0.2572 ± 0.0020 | 0.1694 ± 0.0062 | 3.9379 ± 0.0138 | 0.4081 ± 0.0644 |

### Écart pulse − base (bpc test)

- test bpc: -0.0035 ± 0.0003 (valeurs par graine: [-0.0036, -0.0031, -0.0037])
- val bpc: -0.0063 ± 0.0007 (valeurs par graine: [-0.0064, -0.0056, -0.0069])

### Routeur : compteurs (n, s) vs proximité 25 %

| Split | Compteurs | Proximité 25 % | Oracle 50 | Temps routeur |
|---|---:|---:|---:|---:|
| val | 0.1684 ± 0.0074 | 0.0998 ± 0.0021 | — | — |
| test | 0.1694 ± 0.0062 | 0.1003 ± 0.0024 | 0.9943 ± 0.0016 | 1.9984 ± 0.4109 µs/signal |

### Mémoire et clés

- Banque dense : 2.9360 ± 0.0000 Go (déclarée 2,936 Go)
- Enregistrements compacts : 375.5583 ± 0.0000 Mio (3 977 792 × 99 octets)
- Routeur (compteurs + buffers) : 9.3594 ± 0.0000 Mio
- Pic RSS pulse : 3.9379 ± 0.0138 Go (3.6674 ± 0.0129 GiB)
- Pic RSS base : 0.5341 ± 0.0002 Go
- Clés (key_check_active) : 1433600 neurones, 0 collision(s), 1433600 clés uniques
- Clés (key_check_capacity) : 3977792 neurones, 0 collision(s), 3977792 clés uniques
