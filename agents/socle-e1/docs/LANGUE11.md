# Pièce 11 — objectif segment court

Question : remplacer le jeton suivant par **quatre jetons futurs** aide-t-il, à budget et à données égales, sur le d48 ? Réponse : **non. L’objectif segment est rejeté : -1,36 point de top-1.**

## 1. Ce qui a été entraîné

Le tronc est le d48 de la pièce 10, avec BPE 1024 et l’adaptateur 4 842 pour retrouver exactement **605 538 paramètres**. La tête segment est la **même tête de sortie** avec quatre codes d’offset appris, ajoutés à l’état caché. Une seule passe avant produit donc quatre distributions : t+1, t+2, t+3, t+4. La perte est la **somme des quatre entropies croisées**. Le segment a **605 730 paramètres**, soit **+192** seulement.

Ce choix évite quatre têtes séparées et garde le même tronc. Il teste l’objectif, pas un ajout massif de capacité.

## 2. Protocole et écart assumé

- AdamW, lr 3e-3, weight decay 0,01, batch 8, seq_len 128, BPE 1024.
- **2 800 pas** pour chaque run, plafond mural 900 s.
- Deux graines par objectif, quatre runs séparés, un seul run lourd à la fois.
- Baseline : une entropie croisée sur t+1, clip 1,0.
- Segment : somme de quatre entropies croisées, clip 4,0 pour garder l’échelle par horizon.
- Le premier budget était 5 500 pas. Le run de mesure a montré 0,304 s/pas pour le segment : 5 500 pas dépassaient 900 s. Le budget a donc été ramené à 2 800 pas **avant les runs de comparaison**, sans changer le critère. Les deux runs baseline à 5 500 pas sont conservés comme mesure de budget, pas comme baseline de comparaison.

**Limite de budget :** à 2 800 pas, la baseline finit en 431–497 s et le segment en 568–624 s. Le nombre de pas et les positions lues sont égaux ; le temps mural ne l’est pas, parce qu’un pas segment coûte plus cher. Les fenêtres aléatoires ne sont pas les mêmes d’un run à l’autre, mais elles viennent du même corpus et du même split ; les caractères vus diffèrent de moins de 0,03 %.

## 3. Résultats

| run | pas | caractères primaires | paramètres | temps | bpc validation | top-1 | top-5 | 4 jetons exacts | 4-grammes de mots | B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline s0 | 2 800 | 8 252 209 | 605 538 | 497,5 s | 1,972247 | 24,97 % | 46,64 % | 0/30 | 0/30 | 1/30 |
| baseline s1 | 2 800 | 8 254 453 | 605 538 | 431,5 s | 1,973550 | 24,97 % | 46,48 % | 0/30 | 0/30 | 0/30 |
| **baseline moyenne** | 2 800 | 8,25M | 605 538 | 464,5 s | **1,972899** | **24,97 %** | **46,56 %** | **0/30** | **0/30** | **0,5/30** |
| segment s0 | 2 800 | 8 251 003 | 605 730 | 568,4 s | 2,059703 | 23,39 % | 43,55 % | 0/30 | 0/30 | 0/30 |
| segment s1 | 2 800 | 8 254 645 | 605 730 | 624,2 s | 2,035326 | 23,83 % | 44,41 % | 0/30 | 0/30 | 1/30 |
| **segment moyenne** | 2 800 | 8,25M | 605 730 | 596,3 s | **2,047515** | **23,61 %** | **43,98 %** | **0/30** | **0/30** | **0,5/30** |

Le segment perd **1,36 point de top-1**, **2,58 points de top-5** et **0,0746 bit** de bpc. Les deux graines sont cohérentes : la baseline est à 24,97 % dans les deux cas ; le segment à 23,39 % et 23,83 %. L’étendue du segment est 0,44 point ; celle de la baseline est 0,006 point.

**Les 4 jetons exacts restent 0/30 partout.** Les 4-grammes de mots exacts aussi. Le segment entraîne directement quatre positions futures, mais il ne produit pas une seule suite de quatre jetons exacte sur les 30 préfixes.

## 4. Critère écrit et décision

Critère, dans `results/e17_protocol.txt`, avant les runs :

- gain moyen de top-1 **≥ +3,0 points** : objectif retenu ;
- gain **< +1,0 point** : objectif rejeté ;
- entre les deux : incertain.

Gain mesuré : **24,968 % - 23,609 % = -1,359 point**. C’est sous +1,0.

**Décision : objectif segment rejeté.** Le bpc est aussi moins bon, et B ne bouge pas (0,5/30 dans les deux cas).

## 5. Le segment paie-t-il le budget ?

À pas égal, non. Il est plus lent par pas (0,203–0,223 s contre 0,154–0,178 s) et fait moins bien. La tête à quatre sorties ajoute 192 paramètres seulement, donc le problème n’est pas la taille : c’est l’objectif.

La baseline à 5 500 pas, déjà entraînée, donne une courbe de budget :

| baseline | pas | caractères | temps | bpc | top-1 | top-5 | 4 exacts |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 800 | 2 800 | 8,25M | 464,5 s | 1,972899 | 24,97 % | 46,56 % | 0/30 |
| 5 500 | 5 500 | 16,21M | 732,3 s | 1,905231 | **26,86 %** | **48,72 %** | 0/30 |

De 2 800 à 5 500 pas, **+1,89 point de top-1** pour **+7,96M caractères** et **+268 s**. Les 4 jetons exacts restent à zéro. Le budget est un levier lent, mais il est plus sûr que l’objectif segment.

## 6. Pourquoi le top-1 de la baseline n’est pas 21,60 %

La pièce 10 mesurait le d48 avec **BPE 4 000** : 21,60 %. Ici, le protocole impose **BPE 1 024** : la baseline neuve est à **24,97 %**, avec 605 538 paramètres. Ce n’est pas le même découpage, donc 24,97 % n’est pas directement comparable à 21,60 %. La comparaison segment/baseline, elle, est stricte : même tokeniseur, même corpus, mêmes pas, même taille.

## 7. Verdict

**Réussi pour l’expérience, négatif pour l’objectif.**

Le test est complet : deux graines par objectif, même nombre de pas, mesures continues, B manuel, critère écrit. L’hypothèse segment est rejetée avec un chiffre clair.

**Non mesuré :** le run optionnel d24 n’a pas été lancé après le rejet ; aucun run de 60 minutes n’a été fait ; B n’a pas été recompté sur les deux runs de budget à 5 500 pas ; les fenêtres d’entraînement ne sont pas identiques run par run, seulement le corpus et le budget.

## 8. Prochaine pièce proposée

**Tester le budget seul** : baseline d48, même tokeniseur, 60 minutes (environ 20 000–24 000 pas), deux graines, top-1 et 4 jetons exacts. Le prix est de 4× le temps de la pièce 11 ; le gain attendu n’est pas promis, mais la courbe 2 800 → 5 500 donne déjà +1,89 point.

## 9. Fichiers

- `pulse/segment.py` : tête partagée et quatre offsets.
- `experiments/e17_train.py` : baseline et segment, même boucle.
- `experiments/e17_measure.py` : top-1/top-5, 4 jetons exacts, 4-grammes de mots.
- `results/e17_protocol.txt` : protocole et critère, avec l’écart 5 500 → 2 800.
- `results/e17_continuous.csv` : six checkpoints mesurés.
- `results/e17_b_scores.csv` : comptes B.
- `results/e17_samples/` : 30 échantillons par checkpoint.
- `results/e17_runs/` : quatre runs de comparaison et deux runs de budget.
