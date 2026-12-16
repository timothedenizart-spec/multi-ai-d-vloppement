# Étape 10 — conception de l'entraînement progressif par groupes

Plan rédigé le 16/12/2026 à partir des mesures poussées dans ce dépôt (socle-e1, r1-r5, essaim-s1, memoire-titans-ttt, neurones-routeur, liquid-lnn, module-jepa, fusion-f1, etapes, paquets-calcul, assemblage-v2 à v6). Aucun chiffre non sourcé.

## 0. Principe imposé
- L'entraînement normal NE découpe PAS en paquets de calcul.
- Seule exception : une partie qui dépasse la puissance de calcul disponible ; elle seule utilise le moteur de paquets.
- Paliers de groupe : 1 par 1, puis 2 par 2, puis 4 par 4, puis 8, 16, 32... jusqu'au système entier.
- Chaque partie et chaque groupe a sa recette personnalisée.

## 1. Parties retenues, recettes personnalisées, mémoire mesurée

| Partie | Rôle | Recette | Mémoire mesurée | Source |
|---|---|---|---:|---|
| socle | BPE 1024, dim 48, seq 128, 12 couches, 605 538 p | 2 800 pas, lot 64, lr 2e-3, 3 graines | 1 051 Mo direct, 622 Mo par étapes | socle-e1 |
| tokenisation (r1) | BPE + encodage | BPE sur 3 M de caractères, paquets 2 M | 1 404 → 1 031 Mo (+14-22 % temps) | r1-tokenisation |
| cœur (r2) | noyau 5, EMA, optimiseur | lot effectif 1 024 par accumulation | lot 1 024 : 487 Mo (direct 3 580 Mo pour 512, mort à 1 024) | r2-architecture |
| réseau 350 | 350x4096 = 1 433 600 neurones, 512-D | spécialistes 99 o / 8 liens | 2,82 Go → 451 Mo ; sélection 3,19 Go → 279 Mo ; x8 ~490 Mo | reseau-350-couches |
| règles (r5) | 5 267 règles n-grammes, sans gradient | aucun gradient | 292 Mo (pic = imports) | r5 |
| mémoire (Titans+TTT) | mémoire longue par paquets | rejeu A→B→C, titans_rejeu10 | 341-405 Mo ; ~38 000 contextes/paquet | memoire-titans-ttt |
| séquences longues (s1) | contexte long | 14 blocs x 200 pas | 955 → 722 Mo ; max 3 712 jetons | essaim-s1 |
| JEPA | cible latente aux_sh | 14 étapes | 650 → 486 Mo | module-jepa |
| pont (v6 retenu) | pont MLP dense 384 dans l'état caché, sans clé ni mémoire | conjoint 600 pas puis ponts seuls 800 à 2 000 pas | ~1,24 Gio pic | assemblage-v6 |
| distillation (r4) | professeur → élève | T ≤ 1 | 696-713 Mo (pas de gain) | r4-distillation |
| liquid (LNN) | module liquide | read4, 120 pas | 524 → 495 Mo (x3,55 temps) | liquid-lnn |

Note assemblage : le spécialiste est supprimé (contribution ON−OFF ≈ 0, porte forcée dégrade). La clé de reconnaissance coûte du bpc (la retirer gagne −0,002241 vs d, 3/3, p = 0,037) et la mémoire est neutre (+0,000144, 1/3, p = 0,47) : le pont retenu est le MLP dense 384 seul (d_mlp), meilleur bras de la v6 (−0,002219 vs d, 3/3, p = 0,0086).

## 2. Dimensionnement : qui tient en direct, qui découpe
- Direct, sans paquets : socle, r1, r2 (lot ≤ 1 024), r4, r5, liquid, JEPA, pont MLP, mémoire jusqu'à 4 096 contextes (731 Mo mesurés).
- Dépasse seul et utilise le moteur de paquets : le réseau 350 en taille 8x (18,07 Go de poids) et le routeur au-delà de ~2,45 M neurones (direct plafonné à 2 097 152 à 4 999 Mo).
- Calcul du seuil : garde 5,80 Go (OOM noyau observé à 6,04 Go, plafond réel 6,21 Go) − pic système ~0,30 Go = 5,50 Go. Réseau 1x = 2,82 Go tient. Réseau 2x = 5,64 Go ne tient plus (référence : 4,52 Go par étapes mesurés à 481 Mo). Donc réseau en paquets à partir de 2x.
- Disque : 26,35 Go libres, 272 o/ligne → borne le 16x (36,15 Go refusé proprement).

## 3. Ce que « entraîner ensemble » veut dire
- Palier 1 par 1 : chaque partie seule, sa recette, en direct, aucune liaison. On conserve les poids et le banc de référence de chaque partie.
- Palier 2 par 2 : liaison apprise entre deux parties (matrice dans l'état caché, portes à 0 au départ, jamais dans les logits). Parties gelées, liaison 400 pas, puis tout dégelé 600 pas. Anti-oubli : rejeu de 20 % des données du palier précédent + distillation du 1-par-1 (T ≤ 1) + lr différentielle (liaison 10x la partie).
- Palier 4 par 4 : une liaison par paire interne + une liaison de groupe, même schéma.
- Paliers 8, 16, 32 : on double, même règle.
- Conjoint final : toutes les couches dégelées, supervisé par le palier précédent.
- Chaque palier repart des poids du palier précédent, jamais de zéro.

## 4. Métriques et seuils par palier
- bpc val_full, test40, test élargi 24 827 tokens (critère principal), test externe 462 phrases / 40 620 tokens, sélection (hasard = 10 %), pic RSS, temps.
- Références : base socle 1,970424 val / 2,185345 test / 11,27 % sélection ; v5 contrôle socle seul 1,941773 ± 0,006928, (b) 1,935609, (d) 1,934606 (test élargi) ; v6 : d bat b de −0,001254 (9/10, p = 0,0005), test externe −0,001291 (10/10, p = 0,0002), d_mlp meilleur.
- Seuil de réussite d'un palier : delta au moins 2 erreurs-types appariées sur le test élargi (σ apparié 0,26 pt ; σ entre graines ~0,0069 bpc), sur 3 graines minimum, 5 à 10 si le palier est décisif. Sinon : bruit.
- Sélection : +5 points minimum sur un palier qui ajoute routage ou sélection.

## 5. Ordre exact des paliers et coût temps (4 cœurs)
1. 1 par 1 : socle 2 800 pas x 3 graines (~35 min), r2, r4, mémoire, règles, réseau 1x en direct (~5 s par passe).
2. 2 par 2 : socle+r1, socle+r2, socle+réseau, socle+mémoire, socle+règles. Chaque paire = 400 pas gelés + 600 conjoints, 3 graines → ~10-15 min par paire.
3. 4 par 4, puis 8, 16 : coût qui double à chaque palier, plafond de temps par palier, 3 graines.
4. Conjoint final : 1 000 pas, 5 graines.
- Point de borne disque : le réseau 16x (~36 Go de poids) ne passe pas ; le 8x passe par paquets (18,07 Go de poids → ~490 Mo en résidence).

## 6. Risques connus et parade
- Ordre des additions : réduire dans l'ordre exact, jamais de somme groupée (1025 termes donnent un résultat différent en naïf).
- Petits paquets 237x plus lents : toujours de gros paquets, 1 fichier par partie.
- Le noyau tue avant la garde (OOM à 6,04 Go) : garde à 5,80 Go, marge disque 2 Go.
- Gradients inégaux (socle 0,498 contre neuron_gain 0,000118 en v2) : liaison supervisée directement, poids de l'auxiliaire ≥ 1, top-8 différentiable.
- Initialisation : portes à 0 vérifiées (delta logits 0,0), sinon le gain ne prouve rien.
- Briques mortes : spécialistes supprimés (v4/v5), clé de reconnaissance écartée du pont (v6, elle coûte).
- Test trop petit : test élargi 24 827 tokens + test externe 40 620 tokens, jamais évalués à l'entraînement.

## 7. Première action concrète à lancer
10.1 : socle + r1 en direct, banc de référence (val_full, test élargi, test externe) sur 3 graines, comparer au 1-par-1 avant tout palier 2 par 2.
