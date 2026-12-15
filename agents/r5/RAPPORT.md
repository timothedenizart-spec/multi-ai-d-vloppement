# R5 — apprendre vite avec beaucoup moins (mémoire sans gradient, 2 tours)

## Fait

- Tour 1 : cache de n-grammes (+0,24 bpc à 1 min), seuil 2,30 bpc atteint ×34 plus vite,
  mémoire delta plafonnée à 0,66, transfert en un exemple seulement avec la clé choisie à la main.
- Tour 2 : capacité et étages de la mémoire delta, clés automatiques sur 3 cadres,
  combinaison cache + mémoire delta (bpc 1/3/10 min, 3 graines), échantillonnage T = 0,7.
- Protocole inchangé : corpus et empreintes SHA-256 identiques, GRU octet de contrôle
  (103 424 params, 2,1623 bpc), 3 graines, runs ≤ 10 min CPU.

## Chiffres clés (tous tirés des CSV/JSON de `mesures/`)

| Piste | Résultat |
|---|---|
| Clé automatique | `content` 1,00/1,00/1,00 et `bag` 1,00/1,00/1,00 sur A/B/C ; `learned` 1,00/0,99/0,99 ; `last1` 0,09 et `lastslot` 0,01 en C. Critère > 0,80 : **réussi**. |
| Capacité | sature à 512 dim (0,659) ; 2 048 dim (×4 mémoire, ×4,7 CPU) → 0,667. Le plafond de 0,66 n'est pas la capacité. |
| Étages | 0,564 à 2 étages contre 0,659 à 1 étage large. Inutiles. |
| Coût de croisement | mémoire ≥ gradient seulement sous ~1,2 s CPU (1 s : 0,472 vs 0,423 ; 2 s : 0,551 vs 0,793). |
| Changement de domaine | exemples égaux : 0,410 vs 0,120 ; coût égal : 0,410 vs **0,913** pour le GRU. |
| Contexte très long | 0,597 en 2,2 s contre 0,238 en 5,6 s pour le GRU. |
| Cache seul | +0,2274 / +0,1281 / +0,1003 bpc à 1 / 3 / 10 min (moyenne ± écart-type sur 3 graines : 2,1386±0,0083 / 2,0939±0,0035 / 2,0556±0,0083 pour 2,3660 / 2,2220 / 2,1559 du modèle). |
| Cache + mémoire | **+0,0000 bpc** : les gains se recouvrent. À t = 0 la mémoire apporte +0,28 bpc sur le cache, puis λ = 0 dès 1 min. |
| Échantillonnage T = 0,7 | mots attestés : 90,8 % (modèle) contre 87,0 % (modèle + cache), alors que le bpc baisse de 2,156 à 2,056. |

## Verdict

1 réussite nette (la clé), 1 partiel (capacité/régimes), 1 échec net (la combinaison),
1 contrôle négatif (l'échantillonnage). Détail : `notes/sans-gradient-tour2.md`, §5 et §8.

## Reste à faire

- Tester une mémoire delta à clé de contenu au niveau octet (seules la clé ±1 et la clé one-hot ont été mesurées).
- Plus de 3 cadres de surface pour la clé ; mesurer la clé apprise sur d'autres corpus.
- Combiner mémoire et cache sur des tâches où la clé est de contenu long (phrases, pas 4 octets).
- Vérifier la chute de mots attestés à T = 0,7 sur un vrai dictionnaire (absent de la machine ; ici « attesté » = forme vue dans TRAIN).

## Organisation

- `notes/` : `sans-gradient.md` (tour 1), `sans-gradient-tour2.md` (tour 2).
- `code/` : scripts des tours 1 et 2 (`r2_*.py`, `common.py`, `corpus_manifest.json`).
- `mesures/` : CSV, JSON, journaux et échantillons. Exclus : poids `.pt`, matrices `.npy/.npz`, corpus brut, `splits/`, `__pycache__`.
- `etapes/` : exécution par étapes et par paquets (moteurs copiés de `freebuff/etapes` et `freebuff/paquets-calcul`), voir `etapes/RAPPORT.md`.
