# Reseau dynamique a 350 couches — rapport mesure

Tous les chiffres de ce rapport sont produits par une commande executee dans ce depot. Les fichiers sources sont dans `reports/*.json`.

## 1. Memoire mesuree et echelle

| mesure | valeur |
|---|---|
| MemTotal (/proc/meminfo) | 8126616 kB |
| MemAvailable (/proc/meminfo) | 7682716 kB |
| SwapTotal | 0 kB |
| CPU | 4 |
| Couches | 350 |
| Dimension interne | 350 |
| Echelle demandee par le proprietaire | 350000000 neurones, 490.0 Go pour les seules representations |

Balayage reel des tailles (allocation et RSS mesures, reserve de croissance de 25 % incluse) :

| N par couche | capacite | empreinte calculee (Go) | RSS mesure (Go) | sous 3 Go |
|---|---|---|---|---|
| 6144 | 7680 | 4.451 | 4.338 | non |
| 5120 | 6400 | 3.709 | 3.623 | non |
| 4608 | 5760 | 3.338 | 3.26 | non |
| 4096 | 5120 | 2.968 | 2.898 | oui |
| 3584 | 4480 | 2.597 | 2.511 | oui |
| 3072 | 3840 | 2.226 | 2.153 | oui |
| 2560 | 3200 | 1.855 | 1.794 | oui |
| 2048 | 2560 | 1.484 | 1.421 | oui |

**N retenu = 4096 neurones par couche**, capacite 5120 (croissance possible), total initial 1433600 neurones, empreinte mesuree 2.968 Go, RSS mesure 2.898 Go.

Un cycle de couche mesure : 0.00321 s ; 350 x 30 = 10500 cycles de couche.

## 2. Corpus

| Gutenberg | auteur | titre | genre | split |
|---|---|---|---|---|
| 17489 | Victor Hugo | Les miserables, Tome I: Fantine | roman | train |
| 5711 | Emile Zola | Germinal | roman | train |
| 4650 | Voltaire | Candide, ou l'optimisme | conte | train |
| 6099 | Charles Baudelaire | Les Fleurs du mal | poesie | train |
| 5097 | Jules Verne | Vingt mille lieues sous les mers | aventure | train |
| 2413 | Gustave Flaubert | Madame Bovary | roman | val |
| 14287 | Jules Verne | L'ile mysterieuse | aventure | val |
| 13951 | Alexandre Dumas | Les trois mousquetaires | roman | test |
| 800 | Jules Verne | Le tour du monde en quatre-vingts jours | aventure | test |
| 18537 | Jules Sandeau | Scenes de la vie de jeunesse | conte | test |

Decoupage par livre : {"train": [17489, 5711, 4650, 6099, 5097], "val": [2413, 14287], "test": [13951, 800, 18537]}

Exemples encodes : {"langue_train_y": 40000, "langue_val_y": 8000, "langue_test_y": 7998, "compte_train_y": 40000, "compte_val_y": 8000, "compte_test_y": 7998, "assoc_train_y": 40000, "assoc_val_y": 8000, "assoc_test_y": 7998}

## 3. Phase 1 — 350 environnements independants

| mesure | valeur |
|---|---|
| couches entrainees | 350 |
| cycles par couche | 30 |
| taille de lot | 64 |
| cycles de couche executes | 10500 |
| exactitude moyenne, 1er cycle | 0.0253 |
| exactitude moyenne, 10 derniers cycles | 0.2885 |
| transmissions par cycle de couche | 3072.0 |
| transmissions totales | 32256000 |
| secondes par cycle de couche | 0.0493 |
| duree totale (s) | 517.7 |
| neurones crees | 8400 |
| neurones vivants | 1442000 |
| couches ayant grandi | 350 |
| pic memoire VmHWM (kB) | 1500552 |

Echantillon de couches (mesures individuelles) :

| couche | acc cycle 1 | acc cycle 30 | acc moyenne 10 derniers | transmissions | crees | neurones actifs | secondes |
|---|---|---|---|---|---|---|---|
| 0 | 0.0469 | 0.3594 | 0.2844 | 92160 | 24 | 4120 | 1.922 |
| 29 | 0.0156 | 0.375 | 0.2516 | 92160 | 24 | 4120 | 1.57 |
| 58 | 0.0 | 0.25 | 0.275 | 92160 | 24 | 4120 | 1.607 |
| 87 | 0.0312 | 0.4375 | 0.3156 | 92160 | 24 | 4120 | 1.597 |
| 116 | 0.0312 | 0.2969 | 0.2828 | 92160 | 24 | 4120 | 1.697 |
| 145 | 0.0 | 0.3438 | 0.25 | 92160 | 24 | 4120 | 1.419 |
| 174 | 0.0 | 0.3281 | 0.2562 | 92160 | 24 | 4120 | 1.188 |
| 203 | 0.0156 | 0.2656 | 0.2625 | 92160 | 24 | 4120 | 1.112 |
| 232 | 0.0 | 0.1719 | 0.2844 | 92160 | 24 | 4120 | 1.347 |
| 261 | 0.0156 | 0.1875 | 0.275 | 92160 | 24 | 4120 | 1.496 |
| 290 | 0.0 | 0.3594 | 0.3125 | 92160 | 24 | 4120 | 1.295 |
| 319 | 0.0781 | 0.2969 | 0.3094 | 92160 | 24 | 4120 | 1.606 |
| 348 | 0.0 | 0.4062 | 0.3016 | 92160 | 24 | 4120 | 1.386 |

## 4. Assemblage et harmonisation

| mesure | avant | apres |
|---|---|---|
| activation moyenne | 1.071696480682918 | 1.1007326005186353 |
| CV de l'ecart-type entre couches | 0.01984793643052596 | 0.0044940949564094635 |
| fraction de neurones morts | 0.5148212118585299 | 0.5142501372515026 |

Couches renormalisees : 334 ; alignement inter-couches des classes : 0.09928271044855533 ; duree 41.4 s.

## 5. Identites symboliques

| mesure | valeur |
|---|---|
| identites creees | 7025 |
| neurones portant une identite | 8032 |
| identites par tache | {"langue": 2259, "compte": 2406, "assoc": 2360} |
| exactitude par couche et par tache | {"langue": {"mean": 0.0742, "max": 0.2188, "min": 0.0}, "compte": {"mean": 0.375, "max": 0.6719, "min": 0.0}, "assoc": {"mean": 0.2657, "max": 0.4375, "min": 0.0}} |

## 6. Routeur independant

| split | exactitude | langue | compte | assoc | n |
|---|---|---|---|---|---|
| train | 1.0 | 1.0 | 1.0 | 1.0 | 360 |
| val | 1.0 | 1.0 | 1.0 | 1.0 | 360 |
| test | 1.0 | 1.0 | 1.0 | 1.0 | 360 |

Signal « aucune identite ne correspond » : sur une entree inconnue, la confiance softmax reste a 1.0 (fraction sous le seuil de probabilite : 0.0), mais la regle de distance rejette 1.0 des entrees inconnues (distance moyenne 17.7516 contre seuil 0.9079).


Apres la deuxieme phase, le routeur est reentraine sur les identites mises a jour et le seuil de rejet est lu sur la validation (jamais sur le test) :

| split | exactitude | faux rejets | confiance minimale | n |
|---|---|---|---|---|
| train | 1.0 | 0.0014 | 0.9991 | 720 |
| val | 1.0 | 0.0056 | 0.9982 | 360 |
| test | 1.0 | 0.0056 | 0.9955 | 360 |

Seuil de distance 1.1458 (percentile 99.5 de la validation) ; sur le bruit, detection 1.0.

## 7. Deuxieme phase selective

| tache | acc val (selection seule) | budget | identite | identite+25% | groupe final | exploration | val avant | val apres | test apres | ajoutes | retires |
|---|---|---|---|---|---|---|---|---|---|---|---|
| langue | 0.145 | 11130 | 3361 | 4201 | 15331 | 1670 | 0.1525 | 0.1483 | 0.17 | 6132 | 6132 |
| compte | 0.725 | 7649 | 2744 | 3430 | 11079 | 1147 | 0.3933 | 0.395 | 0.5092 | 4432 | 4432 |
| assoc | 0.485 | 9090 | 2696 | 3370 | 12460 | 1364 | 0.5308 | 0.5325 | 0.32 | 4984 | 4984 |

Criteres du score (moyennes mesurees sur le pool) :

| tache | criteres |
|---|---|
| langue | {"relevant": 0.6198566555976868, "history": -0.7520241141319275, "proximity": -1.8957977294921875, "potential": 0.0007135331979952753, "uncertainty": 0.9960782914957536} |
| compte | {"relevant": 1.0639290809631348, "history": -0.7367528080940247, "proximity": -1.7223846912384033, "potential": 0.003685905132442713, "uncertainty": 0.9961037972658113} |
| assoc | {"relevant": 1.3987107276916504, "history": -0.7304548621177673, "proximity": -1.8559998273849487, "potential": 0.005647867918014526, "uncertainty": 0.9960887710692174} |

Retention apres la phase 2 :

| tache | apres phase 1 (selection) | apres phase 2 | delta |
|---|---|---|---|
| langue | 0.1417 | 0.17 | 0.0283 |
| compte | 0.7158 | 0.5092 | -0.2066 |
| assoc | 0.3358 | 0.32 | -0.0158 |

## 8. Correcteur LSTM independant

Protocole de la 1re passe (96 sequences de 12, 60 pas, 1 200 exemples de test) contre le protocole corrige (couverture complete du train, garde-fou, tout le test) :

| tache | 1re passe : acc avant | 1re passe : acc apres | 1re passe : delta | n test complet | corrige : acc avant | corrige : acc apres | corrige : delta | erreurs corrigees | correct casse | alpha retenu |
|---|---|---|---|---|---|---|---|---|---|---|
| langue | 0.16 | 0.15 | -0.01 | 7992 | 0.174 | 0.1846 | 0.0105 | 415 | 331 | 1.5 |
| compte | 0.57 | 0.64 | 0.07 | 7992 | 0.5006 | 0.918 | 0.4174 | 3612 | 276 | 1.5 |
| assoc | 0.34 | 0.32 | -0.02 | 7992 | 0.3466 | 0.3466 | 0.0 | 0 | 0 | 0.0 |

Garde-fou mesure sur la validation (livres absents du train), pas sur le test :

| tache | val avant | val apres | alpha | applique | sequences d'entrainement | pas de temps |
|---|---|---|---|---|---|---|
| langue | 0.1486 | 0.1862 | 1.5 | True | 3333 | 8340 |
| compte | 0.3363 | 0.8829 | 1.5 | True | 3333 | 8340 |
| assoc | 0.5526 | 0.5526 | 0.0 | False | 3333 | 8340 |

## 9. Evaluation finale sur les 3 taches

References mesurees :

| reference | langue | compte | assoc |
|---|---|---|---|
| regression softmax sur le meme encodage 350 | 0.1462 | 0.4152 | 0.3331 |
| reseau complet apres phase 1 (350 couches, tous les neurones) | 0.13 | 0.46 | 0.355 |

Cycle complet, par tache :

| tache | tache reconnue | routeur juste | confiance | groupe | couches | acc central | acc + LSTM | transmissions/cycle |
|---|---|---|---|---|---|---|---|---|
| langue | langue | True | 1.0 | 14842 | 350 | 0.1675 | 0.1908 | 44526 |
| compte | compte | True | 1.0 | 12003 | 350 | 0.4858 | 0.8167 | 36009 |
| assoc | assoc | True | 1.0 | 11775 | 350 | 0.3392 | 0.3392 | 35325 |

## 10. Deuxieme passe : dilution, routeur, LSTM (avant / apres par tache)

Les trois regles votent sur **les memes neurones, le meme budget et les memes poids d'entrainement** ; seule l'agregation change. Le test est le meme echantillon de 1200 exemples par tache (graine 23) pour toutes les colonnes. Le choix se fait sur la validation.

| tache | neurones identite | neurones groupe | identite seule (test) | large, regle 1re passe | large, 1 neurone 1 vote | a. vote pondere | b. seuil d'entree | c. sous-groupes | meilleure a la validation |
|---|---|---|---|---|---|---|---|---|---|
| langue | 5392 | 14842 | 0.1508 | 0.1625 | 0.1675 | 0.1667 | 0.17 | 0.165 | wide_layer_mean |
| compte | 5131 | 12003 | 0.5858 | 0.3358 | 0.485 | 0.4875 | 0.7108 | 0.3142 | gate |
| assoc | 4049 | 11775 | 0.3175 | 0.3275 | 0.3392 | 0.3183 | 0.345 | 0.2658 | gate |

Detail du seuil d'entree et du vote pondere :

| tache | ajoutes | votants (seuil) | fraction | poids moyen | accord negatifs | val au seuil |
|---|---|---|---|---|---|---|
| langue | 10286 | 9250 | 0.8993 | 0.4168 | 0.05 | 0.1663 |
| compte | 8391 | 7500 | 0.8938 | 0.2583 | 0.3267 | 0.6462 |
| assoc | 8146 | 8000 | 0.9821 | 0.3785 | 0.1465 | 0.5375 |

Retention apres les trois phases selectives :

| tache | identite seule | regle 1re passe | meilleure regle | test | delta / identite | delta / regle 1re passe |
|---|---|---|---|---|---|---|
| langue | 0.1508 | 0.1625 | wide_layer_mean | 0.1625 | 0.0117 | 0.0 |
| compte | 0.5858 | 0.3358 | gate | 0.7108 | 0.125 | 0.375 |
| assoc | 0.3175 | 0.3275 | gate | 0.345 | 0.0275 | 0.0175 |

## 11. Troisieme passe : quatrieme tache et croissance

Decision du routeur sur une tache qu'il n'a jamais vue (12000 exemples d'entrainement, 120 empreintes) :

| mesure | valeur |
|---|---|
| decision majoritaire | compte |
| fraction rejetee par distance | 0.0583 |
| confiance moyenne | 0.9998 |
| distance mediatrice | 0.9339 |
| seuil calibre sur validation | 1.1458 |
| verdict | identite proposee |

Ce que le seuil achete (percentiles de la distance de validation) :

| percentile | seuil | faux rejets sur vrai test | detection de la 4e tache |
|---|---|---|---|
| 99.5 | 1.1453 | 0.0056 | 0.0583 |
| 99.0 | 1.0659 | 0.0111 | 0.1083 |
| 95.0 | 0.8254 | 0.0417 | 0.9083 |
| 90.0 | 0.7244 | 0.0778 | 1.0 |
| 80.0 | 0.6564 | 0.1278 | 1.0 |
| 50.0 | 0.541 | 0.3722 | 1.0 |

Cycle complet pour la nouvelle tache :

| mesure | valeur |
|---|---|
| budget de neurones | 12000 |
| identites au depart | 0 |
| taille du groupe | 10200 |
| couches impliquees | 349 |
| cycles | 60 |
| exactitude validation | 0.0 |
| exactitude test | 0.0 |
| exactitude test apres croissance | 0.0 |
| identites creees | 176 |
| neurones portant l'identite | 177 |
| retention langue / compte / assoc (delta) | {"langue": 0.0, "compte": 0.0, "assoc": 0.0} |

Conditions de croissance mesurees pendant l'entrainement du groupe (et scan du seuil) :

| condition | valeur mesuree | cycles declenches / 60 |
|---|---|---|
| stagnation (ecart sur 10 cycles) | {"min": 0.0, "mean": 0.0, "max": 0.0} | 51 |
| surcharge (fraction active) | {"min": 0.9838, "mean": 0.9919, "max": 0.9969} | 60 |
| classes non representees | {"min": 2.0, "mean": 2.0, "max": 2.0} | 60 |
| ressources libres (slots) | {"min": 1000.0, "mean": 1000.0, "max": 1000.0} | 0 |

Croissance declenchee : True, seuil utilise 0.005, couches 8, neurones crees 64, effet sur le test 0.0.


Conditions de croissance mesurees pendant la phase 2 des trois taches connues (poids restaures apres la mesure) :

| tache | stagnation (min/moy/max) | cycles stagnation | surcharge max | cycles surcharge | cycles classes absentes | slots libres min | seuil stagnation qui declenche |
|---|---|---|---|---|---|---|---|
| langue | {"min": 0.1094, "mean": 0.1489, "max": 0.1718} | 0 | 0.864 | 9 | 24 | 992.0 | 0.12 |
| compte | {"min": 0.1093, "mean": 0.1792, "max": 0.2188} | 0 | 0.851 | 2 | 24 | 992.0 | 0.12 |
| assoc | {"min": 0.1562, "mean": 0.1624, "max": 0.1718} | 0 | 0.9428 | 24 | 24 | 992.0 | 0.2 |

## 12. Quatrieme passe : croissance cablee, viabilite, plancher d'identite

Croissance branchee dans `train_group`, mesuree sur le groupe de « compte » qui apprend vraiment (poids restaures apres la mesure) :

| mesure | valeur |
|---|---|
| exactitude validation avant | 0.3392 |
| exactitude validation apres | 0.2967 |
| delta | -0.0425 |
| neurones crees | 128 |
| evenements de croissance | 4 |
| taille du groupe | 12131 |
| secondes | 2.9 |

Detail des declenchements :

| cycle | crees | couches | raisons | stagnation | surcharge | groupe |
|---|---|---|---|---|---|---|
| 6 | 32 | 4 | classe_non_representee | None | 0.8447 | 12035 |
| 12 | 32 | 4 | classe_non_representee | 0.1563 | 0.8491 | 12067 |
| 18 | 32 | 4 | classe_non_representee | 0.15619999999999995 | 0.8449 | 12099 |
| 24 | 32 | 4 | surcharge, classe_non_representee | 0.15619999999999995 | 0.8512 | 12131 |

Viabilite d'un groupe neuf sur la quatrieme tache (3 bras) :

| bras a : cycles | exactitude validation | exactitude test | exactitude du lot d'entrainement | groupe |
|---|---|---|---|---|
| 60 | 0.0042 | 0.0042 | 0.0 | 5144 |
| 200 | 0.005 | 0.0042 | 0.0 | 5144 |
| 400 | 0.005 | 0.0042 | 0.0 | 5144 |


| bras b : lr | lr effectif (x couches) | validation | test | lot d'entrainement |
|---|---|---|---|---|
| 0.1 | 34.6 | 0.005 | 0.0042 | 0.0 |
| 0.03 | 10.38 | 0.005 | 0.0042 | 0.0 |
| 0.001 | 0.35 | 0.005 | 0.0042 | 0.0 |


| bras c : amorcage par voisinage | validation | test | groupe | couches |
|---|---|---|---|---|
| avant entrainement | 0.5175 | 0.4958 | 288 | 32 |
| apres 200 cycles | 0.5175 | 0.4958 | 288 | 32 |

Neurones crees pour l'amorcage : 256 (donneurs 32, couches 32).


Plancher d'identite : une identite n'est creee que si le groupe atteint 0.1 d'exactitude sur la sonde.

| mesure | valeur |
|---|---|
| pourquoi ce plancher | chance on the 44-class joint output is 0.023 ; the weakest real task measured is 0.17 (langue), so 0.10 keeps every working task and blocks a dead one |
| identites supprimees (4e tache) | 176 |
| identites avant | {"langue": 3545, "compte": 3462, "assoc": 2810} |
| identites apres | {"langue": 3545, "compte": 3462, "assoc": 2810} |

## 13. Cinquieme passe : trois corrections de l'agregation

Tache 4, groupe neuf de 5 144 neurones, 150 cycles. Classe majoritaire mesuree : 0.5042.

| bras | cycles | val avant | val apres | test | constante | lot d'entrainement | parametres | secondes | croissance |
|---|---|---|---|---|---|---|---|---|---|
| unit | 150 | 0.0142 | 0.0142 | 0.0125 | 0.5042 | 0.0 | 0 | 16.5 | non |
| gate | 150 | 0.3167 | 0.3808 | 0.4117 | 0.5042 | 0.4688 | 346 | 19.6 | non |
| bias | 150 | 0.0133 | 0.0133 | 0.0083 | 0.5042 | 0.3438 | 44 | 17.9 | non |
| gate_c400 | 400 | 0.3167 | 0.3833 | 0.4167 | 0.5042 | 0.5469 | 346 | 32.4 | non |
| gate_neuron_c400 | 400 | 0.3167 | 0.3267 | 0.3533 | 0.5042 | 0.5156 | 5144 | 39.7 | non |

Effet sur les trois taches existantes (8 cycles sous la meme agregation, poids restaures) :

| bras | langue (test) | compte (test) | assoc (test) | plus forte baisse |
|---|---|---|---|---|
| unit | 0.1762 -> 0.1762 | 0.4925 -> 0.4925 | 0.3287 -> 0.3287 | 0.0 |
| gate | 0.18 -> 0.1787 | 0.515 -> 0.5162 | 0.3113 -> 0.3088 | -0.0025 |
| bias | 0.1775 -> 0.1775 | 0.4788 -> 0.4788 | 0.3287 -> 0.3287 | 0.0 |
| gate_c400 | 0.18 -> 0.1787 | 0.515 -> 0.5162 | 0.3088 -> 0.3088 | -0.0013 |
| gate_neuron_c400 | 0.1787 -> 0.1812 | 0.515 -> 0.5138 | 0.3113 -> 0.3113 | -0.0012 |

### Tache 5 : longueur d'un mot en trois classes (information dans les caracteres)

Bornes : court <= 4, moyen jusqu'a 7, long au-dela. Hasard a trois classes : 0.3333, classe majoritaire : 0.5475.

| mesure | valeur |
|---|---|
| taille du groupe | 5159 |
| couches | 350 |
| cycles | 400 |
| exactitude du lot d'entrainement | 0.6562 |
| validation | 0.095 |
| test | 0.12 |
| parametres ajoutes (porte) | 350 |
| croissance | non declenchee |
| secondes | 21.7 |

Repartition des predictions sur le test : {"35": 794, "36": 74, "38": 1, "41": 331}.


### Regularisation et zone concentree (tache 5, 400 cycles)

| bras | neurones | couches | lot d'entrainement | validation | test | ecart entrainement-test | predictions (test) |
|---|---|---|---|---|---|---|---|
| dropout02 | 5159 | 350 | 0.5583 | 0.5908 | 0.55 | 0.0083 | {"40": 1056, "41": 144} |
| dropout05 | 5159 | 350 | 0.5525 | 0.5892 | 0.5475 | 0.005 | {} |
| gate_l2 | 5159 | 350 | 0.5508 | 0.5892 | 0.5492 | 0.0017 | {} |
| zone | 6000 | 40 | 0.0733 | 0.0992 | 0.0667 | 0.0067 | {} |

### Tache 5 equilibree : un tiers par classe dans chaque split

Comptes exacts (classes 40/41/42) : `{"train": [4000, 4000, 4000], "val": [400, 400, 400], "test": [400, 400, 400]}`. Classe majoritaire du test : 0.3333. Groupe neuf de 5157 neurones, 350 couches, 400 cycles, porte par couche.

| taux d'apprentissage | lot d'entrainement | validation | test | ecart entrainement-test | part des trois classes predites |
|---|---|---|---|---|---|
| 0.03 | 0.8167 | 0.785 | 0.8008 | 0.0158 | {"40": 0.3033, "41": 0.4325, "42": 0.2642} |
| 0.005 | 0.5292 | 0.5125 | 0.5242 | 0.005 | {"40": 0.545, "41": 0.365, "42": 0.09} |

### Croissance branchee sur le groupe equilibre (test 0,8008 sans croissance)

| configuration | neurones crees | declenchements | validation | test | ecart entrainement-test | part des trois classes predites |
|---|---|---|---|---|---|---|
| sans croissance | - | - | 0.785 | 0.8008 | 0.0158 | {"40": 0.3033, "41": 0.4325, "42": 0.2642} |
| book | 2112 | 66 | 0.6967 | 0.7008 | 0.0258 | {"40": 0.5067, "41": 0.1792, "42": 0.3142} |
| raised | 352 | 11 | 0.775 | 0.7483 | 0.0258 | {"40": 0.3783, "41": 0.3333, "42": 0.2883} |

Seuil de surcharge utilise : 0,85 (cahier des charges) puis 1.03 ; surcharge maximale mesuree 0.9769.


## 14. Verdict mecanisme par mecanisme

| mecanisme | verdict | preuve |
|---|---|---|
| encodage caractere -> id, mot -> suite, dimension 350 | reussi | 350 dimensions verifiees par test, identifiants uniques, mots en suites ordonnees |
| 350 couches, 30 cycles, environnement propre | reussi | 350 couches x 30 cycles = 10500 cycles de couche |
| recompense R = (2 globale + individuelle)/3 | reussi | appliquee a chaque cycle, valeurs dans [0,1], testee |
| 3 sorties par neurone actif, proximite, anti-concentration | reussi | 3072.0 transmissions par cycle de couche = 1024 sources x 3 |
| croissance adaptative | reussi | 8400 neurones crees, 350/350 couches |
| identites symboliques et memoire de specialisation | reussi | 7025 identites, 8032 neurones |
| routeur independant | partiel | identification 1.0 sur test, rejet par distance 1.0 sur entree inconnue mais 0.0333 de vrais tests rejetes |
| premiere selection : identite + 25 % de proches | reussi | groupes de base {"langue": 4201, "compte": 3430, "assoc": 3370} |
| deuxieme phase selective | partiel | entrainement neutre sur validation, mais le groupe elargi dilue la prediction (compte : 0.7158 -> 0.5092) |
| correcteur LSTM independant | partiel | couverture complete + garde-fou sur validation : compte 0.5006 -> 0.918 sur tout le test, langue 0.0105, assoc 0.0 (correction rejetee par le garde-fou) |
| pouvoir de vote en deuxieme phase (2e passe) | reussi | trois regles testees a neurones et budget identiques ; la meilleure a la validation est gardee par tache ({"langue": "wide_layer_mean", "compte": "gate", "assoc": "gate"}) |
| routeur reentraine apres la phase 2 (2e passe) | reussi | exactitude test 1.0, faux rejets 0.0056, detection du bruit 1.0 |
| routeur face a une 4e tache reelle | echoue | rejette 0.0583 seulement et propose « compte » avec une confiance de 0.9998 ; le seuil calibre a 0,56 % de faux rejets ne separe pas une tache de meme format |
| cycle complet sur une 4e tache | echoue | groupe de 10200 neurones, exactitude test 0.0 ; 176 identites creees sans validation d'exactitude ; retention des 3 anciennes taches inchangee ({"langue": 0.0, "compte": 0.0, "assoc": 0.0}) |
| croissance en phase 2 | partiel | conditions mesurees : surcharge et classes non representees declenchent au seuil du cahier des charges, stagnation seulement a 0,12 (langue, compte) et 0,2 (assoc) ; la croissance cree bien des neurones mais la phase 2 ne l'appelait jamais, et sur un groupe mort elle ne change rien |
| normalisation de l'agregation (bras 1) | echoue | moyenne par neurone, gain non compense : exactitude du lot d'entrainement 0,0, test 0,0125 ; les trois taches existantes inchangees |
| porte apprise par couche (bras 2) | echoue | le seul bras qui apprend : lot d'entrainement 0,0 -> 0.5469, test 0.4167 apres 400 cycles, sous la reponse constante 0.5042 ; les trois taches perdent au plus 0,13 point |
| porte par neurone (granularite plus fine) | echoue | test 0.3533 pour 5144 parametres : plus fine n'est pas mieux, la porte par couche reste la meilleure |
| tache 5 : longueur en 3 classes, information dans l'encodage | echoue | lot d'entrainement 0.6562 mais test 0.12 contre 0.3333 de hasard et 0.5475 pour la classe majoritaire ; la croissance n'est pas declenchee |
| croissance sur le groupe equilibre | nuit | test 0,8008 sans croissance -> 0.7008 aux seuils du cahier des charges (2112 neurones crees, repartition 50,7 % / 17,9 % / 31,4 %) et 0.7483 avec la surcharge desactivee (seuil 1.03) |
| croissance sur la porte | non declenchee | la condition posee n'est pas remplie : 0,4167 en test contre 0,5042 pour une reponse constante, donc la croissance n'a pas ete relancee |
| biais dedie au groupe (bras 3) | echoue | biais a zero separe du biais global : lot d'entrainement 0,3438 mais test 0,0083 ; les trois taches existantes inchangees |
| cycle complet sur 3 taches | reussi | routeur juste 3/3, groupe propage, correction appliquee, chiffres par tache ci-dessus |

## 15. Ce qui n'a pas ete mesure

- Le nombre d'attractions de positions par cycle n'a pas ete persiste (seules les transmissions le sont).
- La configuration 350 x 1 000 000 de neurones (490 Go) n'a pas ete executee : elle ne tient pas sur la machine.
- Le rejet d'une quatrieme tache reelle n'a pas ete teste ; le rejet est mesure sur une entree de bruit.
- La croissance pendant la phase 2 n'a pas ete declenchee (0 neurone cree a ce stade).
- L'effet de chaque critere du score de selection n'a pas ete isole par ablation.
- Aucune mesure de debit multi-processus : un seul run lourd a la fois, comme demande.
- Les variantes de vote sont evaluees a poids d'entrainement identiques : seule l'agregation change, pas la regle d'apprentissage du groupe.
- Le seuil d'entree (variante b) est applique par blocs de 250 neurones tries par exactitude de validation, pas neurone par neurone.
- Le garde-fou du LSTM choisit un alpha global par tache ; aucune correction par exemple n'est mesuree.
- La quatrieme tache n'est pas apprise par le groupe construit : 0 exactitude sur 1200 exemples de test, malgre 60 cycles et 10 200 neurones. Le mecanisme de selection, concu pour elargir un groupe existant, ne cree pas un groupe viable a partir de rien.
- Les identites de la quatrieme tache (176) sont creees sans validation d'exactitude : assign_identities ne verifie pas que le groupe sait faire la tache.
- L'ordre de grandeur du seuil de rejet est mesure sur une seule quatrieme tache ; d'autres taches donneraient d'autres distances.
