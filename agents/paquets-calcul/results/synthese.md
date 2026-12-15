# Synthèse pulse-essaim — paquets de calcul

- Date UTC: 2026-12-15T20:33:55.484613+00:00
- Machine: 4 CPU, 8.322 Go RAM, swap=0
- Plafond mesuré: 6.21 Go; marge 80% = 4.968 Go
- Note: Workspace vide au départ: référence autonome construite depuis le cahier des charges; pas le dépôt d'origine.

## Invariance (direct 1x vs paquets, découpage forcé à 2 paquets pour le test)

| Brique | Égal | Diff max abs | Paquets | Tailles paquets (unités) | Pic direct (Mo) | Pic paquets (Mo) |
|---|---|---:|---:|---|---:|---:|
| bpe | True | 0.0 | 3 | 2229, 2229, 1 | 32.113 | 33.247 |
| normalisation | True | 0.0 | 2 | 2048, 2048 | 48.927 | 45.044 |
| layers | True | 0.0 | 2 | 716800, 716800 | 2973.966 | 1503.396 |
| proximite | True | 0.0 | 2 | 175, 175 | 2969.883 | 1501.057 |
| voisins50 | True | 0.0 | 2 | 175, 175 | 2968.441 | 1500.508 |
| cle | True | 0.0 | 2 | 500000, 500000 | 33.702 | 35.226 |
| specialistes | True | 0.0 | 2 | 500000, 500000 | 2179.162 | 1105.789 |
| generation | True | 0.0 | 2 | 16, 16 | 32.498 | 33.087 |
| maj_poids | True | 0.0 | 2 | 302769, 302769 | 36.794 | 35.213 |

## Montée à l'échelle (paquets, plafond global 6,21 Go / marge 80 %)

### bpe

| Échelle | Unités | Paquets | Paquet max (unités) | Paquet max (Mo) | Pic RSS (Mo) | Temps (s) | Débit (u/s) | Sortie (Mo) | Disque pic (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 4459 | 1 | 4459 | 2.283 | 32.87 | 0.013 | 533494.33 | 0.009 | 0.137 |
| 2x | 8918 | 1 | 8918 | 4.566 | 33.083 | 0.013 | 2102208.14 | 0.018 | 0.195 |
| 4x | 17836 | 1 | 17836 | 9.132 | 33.141 | 0.024 | 1588493.59 | 0.037 | 0.313 |
| 8x | 35672 | 1 | 35672 | 18.264 | 33.079 | 0.041 | 1509661.95 | 0.074 | 0.523 |

Note: BPE 1024: 256 octets + 768 fusions; unité = pièce de texte; sortie = identifiants uint16.

### normalisation

| Échelle | Unités | Paquets | Paquet max (unités) | Paquet max (Mo) | Pic RSS (Mo) | Temps (s) | Débit (u/s) | Sortie (Mo) | Disque pic (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 4096 | 1 | 4096 | 17.203 | 49.717 | 0.219 | 23677.20 | 8.389 | 8.467 |
| 2x | 8192 | 1 | 8192 | 34.406 | 66.441 | 0.051 | 326514.53 | 16.777 | 16.855 |
| 4x | 16384 | 1 | 16384 | 68.813 | 100.119 | 0.287 | 104978.05 | 33.554 | 33.633 |
| 8x | 32768 | 1 | 32768 | 137.626 | 167.027 | 0.227 | 265643.74 | 67.109 | 67.187 |

Note: Normalisation par vecteur 512-d avec gamma/beta (1024 paramètres).

### layers

| Échelle | Unités | Paquets | Paquet max (unités) | Paquet max (Mo) | Pic RSS (Mo) | Temps (s) | Débit (u/s) | Sortie (Mo) | Disque pic (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 1433600 | 1 | 1433600 | 2981.888 | 2974.269 | 2.603 | 552786.48 | 5.734 | 5.812 |
| 2x | 2867200 | 2 | 2308329 | 4801.324 | 4768.829 | 4.336 | 666597.73 | 11.469 | 11.559 |
| 4x | 5734400 | 3 | 2308256 | 4801.172 | 4768.862 | 9.106 | 631538.30 | 22.938 | 23.04 |
| 8x | 11468800 | 5 | 2308311 | 4801.287 | 4768.874 | 20.125 | 572280.38 | 45.875 | 46.003 |

Note: 1 433 600 neurones = 350 × 4096; descripteur 512 float32 = 2048 o/neurone.

### proximite

| Échelle | Unités | Paquets | Paquet max (unités) | Paquet max (Mo) | Pic RSS (Mo) | Temps (s) | Débit (u/s) | Sortie (Mo) | Disque pic (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 350 | 1 | 350 | 2984.755 | 2970.194 | 2.282 | 153.66 | 1.434 | 1.512 |
| 2x | 700 | 2 | 563 | 4801.192 | 4757.455 | 3.461 | 203.12 | 2.867 | 2.945 |
| 4x | 1400 | 3 | 563 | 4801.192 | 4757.557 | 6.219 | 225.48 | 5.734 | 5.812 |
| 8x | 2800 | 5 | 563 | 4801.192 | 4757.447 | 14.233 | 197.20 | 11.469 | 11.559 |

Note: Top 1024 sur 4096 candidats par requête (25 %), score produit scalaire.

### voisins50

| Échelle | Unités | Paquets | Paquet max (unités) | Paquet max (Mo) | Pic RSS (Mo) | Temps (s) | Débit (u/s) | Sortie (Mo) | Disque pic (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 350 | 1 | 350 | 2984.755 | 2968.228 | 1.617 | 216.93 | 0.07 | 0.148 |
| 2x | 700 | 2 | 562 | 4792.664 | 4746.834 | 5.603 | 125.16 | 0.14 | 0.218 |
| 4x | 1400 | 3 | 562 | 4792.664 | 4747.28 | 6.752 | 207.50 | 0.28 | 0.358 |
| 8x | 2800 | 5 | 563 | 4801.192 | 4755.112 | 16.282 | 172.04 | 0.56 | 0.638 |

Note: 50 plus proches voisins sur 4096 candidats, distance L2 au carré.

### cle

| Échelle | Unités | Paquets | Paquet max (unités) | Paquet max (Mo) | Pic RSS (Mo) | Temps (s) | Débit (u/s) | Sortie (Mo) | Disque pic (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 1000000 | 1 | 1000000 | 16.0 | 36.671 | 0.011 | 450889356.72 | 1.0 | 1.078 |
| 2x | 2000000 | 1 | 2000000 | 32.0 | 40.505 | 0.153 | 23341906.78 | 2.0 | 2.078 |
| 4x | 4000000 | 1 | 4000000 | 64.0 | 44.585 | 0.126 | 40344517.57 | 4.0 | 4.078 |
| 8x | 8000000 | 1 | 8000000 | 128.0 | 52.67 | 0.103 | 174678518.92 | 8.0 | 8.078 |

Note: Clé A7§1§12§: un seul enregistrement reconnu (indice 933 900); clé fausse = 0.

### specialistes

| Échelle | Unités | Paquets | Paquet max (unités) | Paquet max (Mo) | Pic RSS (Mo) | Temps (s) | Débit (u/s) | Sortie (Mo) | Disque pic (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 1000000 | 1 | 1000000 | 2300.0 | 2179.674 | 1.430 | 769174.92 | 99.0 | 99.078 |
| 2x | 2000000 | 1 | 2000000 | 4600.0 | 4326.552 | 2.939 | 722694.46 | 198.0 | 198.078 |
| 4x | 4000000 | 2 | 2087246 | 4800.666 | 4514.042 | 4.573 | 947125.05 | 396.0 | 396.09 |
| 8x | 8000000 | 4 | 2087351 | 4800.907 | 4514.161 | 14.227 | 609050.06 | 792.0 | 792.115 |

Note: 1 000 000 × 99 octets = 99 Mo à 1x; 8x = 792 Mo.

### generation

| Échelle | Unités | Paquets | Paquet max (unités) | Paquet max (Mo) | Pic RSS (Mo) | Temps (s) | Débit (u/s) | Sortie (Mo) | Disque pic (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 32 | 1 | 32 | 0.131 | 33.223 | 0.016 | 2712.31 | 0.001 | 0.079 |
| 2x | 64 | 1 | 64 | 0.262 | 33.034 | 0.004 | 52445.90 | 0.002 | 0.08 |
| 4x | 128 | 1 | 128 | 0.524 | 33.038 | 0.040 | 6591.73 | 0.004 | 0.083 |
| 8x | 256 | 1 | 256 | 1.049 | 32.94 | 0.010 | 36294.00 | 0.009 | 0.087 |

Note: 32 prompts × 24 jetons à 1x; bigrammes appris sur le corpus.

### maj_poids

| Échelle | Unités | Paquets | Paquet max (unités) | Paquet max (Mo) | Pic RSS (Mo) | Temps (s) | Débit (u/s) | Sortie (Mo) | Disque pic (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 605538 | 1 | 605538 | 4.844 | 37.204 | 0.013 | 95066671.22 | 2.422 | 2.5 |
| 2x | 1211076 | 1 | 1211076 | 9.689 | 41.73 | 0.235 | 52018683.63 | 4.844 | 4.922 |
| 4x | 2422152 | 1 | 2422152 | 19.377 | 51.581 | 0.109 | 39394485.87 | 9.689 | 9.767 |
| 8x | 4844304 | 1 | 4844304 | 38.754 | 71.385 | 0.183 | 39407809.06 | 19.377 | 19.455 |

Note: 605 538 paramètres à 1x; SGD régularisée par paramètre.

## Stress file d'attente générique

- Unités: 120000
- Paquets: 4
- Égal au direct: True
- Fini sur disque: True
- Unités en attente après 1er paquet: 85128
- Pic d'unités en attente: 85128
- Pic RSS paquets: 52.396 Mo
- Pic disque (file d'attente + parties): 43.49 Mo
- File finale en attente: 0 unité(s)
- Temps paquets: 0.602 s

## Résilience, ordre flottant, petits paquets et garde-fou disque

- Reprise après arrêt brutal: ok=True, en attente après arrêt=2, parties finales=2, octets fusionnés=00010203
- MemoryError injectée: ok=True, réessais=1, paquets=2
- Réduction ordonnée: ok=True, direct=000000000000f03f, ordonné=000000000000f03f, naïf groupé=fe0100000000f03f, paquets=257
- Petits paquets regroupés: ok=True, paquets=2000, fichiers=1, moteur=1.320379 s, direct=0.001196 s
- Garde-fou disque 272 o/ligne: ok=True, 2000 lignes acceptées, 2001 refusée (max 2000), file en attente au refus=2001

## Vérifications

```json
{
  "workers_all_exit_zero": true,
  "invariance_all_bricks_exact": true,
  "invariance_all_multi_packet": true,
  "packet_peak_below_safety_ceiling": true,
  "direct_peak_below_safety_ceiling": true,
  "direct_peak_below_measured_cap": true,
  "queue_all_finished_on_disk": true,
  "queue_peak_below_safety_ceiling": true,
  "queue_pending_units_after_first_packet": 85128,
  "resilience_crash_resume": true,
  "resilience_oom_injection_retry": true,
  "resilience_reduction_ordonnee_exacte": true,
  "resilience_2000_paquets_un_fichier": true,
  "resilience_garde_fou_disque_272_octets": true,
  "oom_retries": 0,
  "no_oom_observed": true,
  "key_true_matches": 1,
  "key_wrong_matches": 0
}
```

Échecs: []
