# P.U.L.S.E. v3 — routeur sur tâches proches : résultats et verdict

Chiffres produits par `run_router3.py` (3 graines, 73 s) puis `analysis_router3.py`.
Tables : `docs/TABLES_V3.md`. CSV : `results_v3/route3.csv`.
Protocole et critère écrits avant les runs : `docs/PROTOCOL_V3.md`.
Les 17 tests des passages 1-2 passent, plus 3 tests du routeur : **20 tests passent**.

## 1. Exactitude par bras et par nombre d'exemples (moyenne de 3 graines)

| bras | exemples | global | T11/T12 | T3/T11 | écart graines |
|---|---|---|---|---|---|
| R0 référence (52 valeurs) | 64 | 0,903 | 0,486 | 0,653 | 0,076 |
| R0 | 256 | 0,979 | 0,903 | 0,917 | 0,014 |
| R0 | 512 | 0,986 | 0,917 | 0,972 | 0,014 |
| R0 | 1024 | 1,000 | 1,000 | 1,000 | 0,000 |
| R1 riche (97 valeurs) | 64 | 0,921 | 0,611 | 0,639 | 0,028 |
| R1 | 128 | 0,956 | 0,736 | 0,833 | 0,014 |
| R1 | 256 | 0,984 | 0,903 | 0,944 | 0,021 |
| R1 | 512 | 0,986 | 0,917 | 0,972 | 0,014 |
| R1 | 1024 | 0,998 | 0,986 | 0,986 | 0,007 |
| R1 | 2048 | 1,000 | 1,000 | 1,000 | 0,000 |
| R2 K étiquetés | 1 | 0,488 | 0,208 | 0,361 | 0,083 |
| R2 | 5 | 0,706 | 0,292 | 0,431 | 0,042 |
| R2 | 10 | 0,785 | 0,347 | 0,444 | 0,042 |
| R2 | 50 | 0,893 | 0,472 | 0,667 | 0,035 |
| R2 | 200 | 0,947 | 0,694 | 0,861 | 0,035 |
| R2 | 500 | 0,956 | 0,736 | 0,875 | 0,021 |
| R3 contrastif | 128 | 0,958 | 0,750 | 0,819 | 0,062 |
| R3 | 512 | 0,977 | 0,861 | 0,875 | 0,028 |

Le routeur de la v2, mesuré ici sur des lots indépendants de 64 exemples, donne 0,486 sur
T11/T12 (la v2 avait 0,542 avec un autre tirage). Le point dur est reproduit.

## 2. Verdict par bras selon le critère

| bras | meilleur réglage | global | T11/T12 | ≥ 0,90 paire | ≥ 0,90 global | écart < gain | verdict |
|---|---|---|---|---|---|---|---|
| R1 riche | 2048 exemples | 1,000 | 1,000 | oui | oui | oui | **RETENU** |
| R2 K étiquetés | K = 500 | 0,956 | 0,736 | **non** | oui | oui | REJETÉ |
| R3 contrastif | 512 exemples | 0,977 | 0,861 | **non** | oui | oui | REJETÉ |

**R1 est retenu au sens du critère**, mais avec une réserve mesurée qui change la conclusion :
la référence R0, sans aucune des 97 valeurs, atteint **le même score au même nombre
d'exemples** (0,903 à 256, 0,917 à 512, 1,000 à 1024). Le gain ne vient donc pas de la
richesse du descripteur, il vient du **nombre d'exemples par décision**.

- À 64 exemples, aucun bras n'atteint 0,90 : riche 0,611, simple 0,486, contrastif 0,750.
- À 256 exemples, les deux descripteurs passent 0,90 (0,903).
- À 1024 exemples, les deux sont à 1,000.

C'est le résultat utile : le 0,542 de la v2 venait d'un lot de 64 exemples, pas d'un
descripteur pauvre. Un routeur a besoin de **256 à 1024 exemples non étiquetés** de la
nouvelle tâche pour séparer deux tâches qui diffèrent d'une translation de 10 %.

- **R2 (quelques exemples étiquetés) est rejeté** : 0,347 à K = 10, 0,736 à K = 500.
  La moyenne de classe estimée sur ~170 exemples par classe est plus bruitée que la moyenne
  globale estimée sur 512 exemples non étiquetés. Peu d'exemples étiquetés valent moins que
  beaucoup d'exemples non étiquetés.
- **R3 (contrastif) est rejeté** : 0,861 à 512 exemples, sous la barre, et pas mieux qu'un
  MLP sur le même descripteur.

## 3. Coût mesuré

| bras | paramètres | ms par décision | exemples nécessaires pour 0,90 sur T11/T12 | étiquettes |
|---|---|---|---|---|
| R0 (52 valeurs) | 3 132 | 0,08–0,22 | 256 non étiquetés | non |
| R1 (97 valeurs) | 7 052 | 0,11–1,45 | 256 non étiquetés | non |
| R2 (prototype) | 192 | 0,05 | > 500 étiquetés (0,736) | oui |
| R3 (InfoNCE) | 7 312 | 0,16–0,32 | jamais atteint à 512 | non |

Le descripteur riche coûte 2,3× plus de paramètres et jusqu'à 6× plus de temps par décision
(1,45 ms à 2048 exemples) pour le même résultat que le descripteur simple.

## 4. Ce que je n'ai pas mesuré

- Le vrai P.U.L.S.E. : aucun chiffre du projet n'est utilisé.
- Une translation plus petite que 10 % ou un bruit plus fort : le seuil de séparation
  dépend de l'amplitude ; je n'ai balayé que deux translations (0,1 et 0,2).
- D'autres classifieurs few-shot (régression logistique, prototypical networks) : seul le
  prototype par moyenne de classe a été testé.
- L'effet d'une erreur de routage sur la rétention en phase 2 : déjà mesuré en v2, non refait.
- Plus de 3 graines ; granularité de 1/24 sur la paire (12 lots × 2 tâches).
- Le coût d'acquisition des 512-1024 exemples (collecte réelle).

## 5. Fiche finale consolidée — ce qu'on intègre dans P.U.L.S.E.

| brique | réglage retenu | effet mesuré | prix mesuré | source |
|---|---|---|---|---|
| Croissance par blocs | +8 neurones, seuil 0,90, plafond 224 | sans elle, T5-T8 tombent à 0,64 / 0,34 / 0,30 / 0,56 | +37 neurones en phase 2 (A), 1,06 ms/pas | v1, v2 |
| Étiquettes dures | `T3-014`, tous les neurones servis, cœur K = 8 | rétention 0,958 (v1), 0,964 (v2) | 1 entier par neurone | v1, v2 |
| Halo | 0 % | 25 % : perte 0,021 et T4 à 0,55 ; 50 % : 0,051 | 0 (écarté) | v1 |
| Communication latérale | désactivée | aucun effet mesurable | +0,14 ms/pas si activée | v1 |
| Phase 2 par défaut | neurones neufs seuls | rétention 0,964 contre 0,866 pour « tout entraîner » | 0,54 ms/pas, +101 neurones, convergence 1,7× plus lente | v2 |
| Sélection par score | D (25 %) si compromis | rétention 0,940, exactitude inchangée | 0,63 ms/pas, 35 % des paramètres | v2 |
| Sélection par proximité | écartée | rétention 0,838, la pire | — | v2 |
| Routeur | 52 valeurs + 256 à 1024 exemples non étiquetés | 0,903 à 256, 0,917 à 512, 1,000 à 1024 sur T11/T12 ; global 0,979-1,000 | 3 132 paramètres, 0,08-0,22 ms/décision | v3 |
| Routeur riche | 97 valeurs, même nombre d'exemples | identique au routeur simple, +12,5 points à 64 exemples seulement | 7 052 paramètres, 0,11-1,45 ms | v3 |
| Routeur few-shot | K ≤ 10 étiquetés | 0,29-0,35 sur la paire → inutilisable | 192 paramètres, 0,05 ms | v3 |
| Routeur contrastif | InfoNCE + 1-PPV | 0,861 sur la paire → rejeté | 7 312 paramètres, 0,16-0,32 ms | v3 |

Prix total des trois campagnes : 54 s (v1) + 62 s (v2) + 73 s (v3) = **189 s de CPU**,
20 tests, 324 Mo de pointe.
