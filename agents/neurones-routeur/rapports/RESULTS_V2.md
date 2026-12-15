# P.U.L.S.E. v2 — sélection en 2e phase : résultats et verdict

Tous les chiffres viennent de commandes exécutées sur cette machine :
`run_phase2.py --seeds 0 1 2` (18 runs, **62 s** au total, run le plus long 3,7 s),
puis `analysis_phase2.py`. Tables détaillées : `docs/TABLES_V2.md`.
CSV : `results_v2/summary_v2.csv`, `phase2_tasks.csv`, `retention_v2.csv`, `router_v2.csv`,
`curves_v2.csv`, `costs_v2.csv`.
Les 11 tests de la v1 passent, plus 6 tests de sélection : **17 tests passent**.
Protocole et critère : `docs/PROTOCOL_V2.md`, écrits avant les runs.

## 1. Ce qui a été mesuré

| famille | fichier | résultat en une ligne |
|---|---|---|
| exactitude en phase 2 | `phase2_tasks.csv` | 0,889 à 0,904 selon le bras, écart < 0,02 = bruit |
| rétention phase 1 | `retention_v2.csv` | 0,964 (neufs seuls) à 0,838 (plus proches) ; A = 0,866 |
| temps par pas | `costs_v2.csv` | 1,06 ms (A) contre 0,50-0,70 ms (bras sélectifs) |
| part modifiée | `summary_v2.csv` | 16 % à 35 % des paramètres par pas hors A |
| croissance phase 2 | `phase2_tasks.csv` | +37 (A) à +101 (B) neurones, H final 149 à 213 |
| courbe vitesse | `curves_v2.csv` | A atteint 0,80 en 27 pas, B en 92 pas |
| routeur | `router_v2.csv` | 0,907 global, mais **0,542 sur T11/T12** |

## 2. Résumé par bras (3 graines)

| bras | exactitude P2 | rétention P1 | ms/pas | paramètres mis à jour | neurones entraînés | ajoutés P2 | H | params |
|---|---|---|---|---|---|---|---|---|
| A tous | 0,904 | 0,866 | 1,06 | 100 % | 100 % | 37 | 149 | 7 951 |
| B neufs seuls | 0,892 | **0,964** | **0,54** | 16 % | 15 % | 101 | 213 | 11 343 |
| C neufs + 10 % score | 0,896 | 0,955 | 0,59 | 23 % | 22 % | 83 | 195 | 10 353 |
| D neufs + 25 % score | 0,894 | 0,940 | 0,63 | 35 % | 35 % | 75 | 187 | 9 929 |
| E 25 % au hasard | 0,902 | 0,878 | 0,60 | 34 % | 34 % | 69 | 181 | 9 647 |
| F 25 % les plus proches | 0,889 | 0,838 | 0,70 | 34 % | 34 % | 67 | 179 | 9 505 |

## 3. Exactitude par tâche de phase 2

| bras | T9 count7 | T10 count8 | T11 shapes3n | T12 shapes3nn |
|---|---|---|---|---|
| A | 0,965 | 0,983 | 0,849 | 0,818 |
| B | 0,928 | 0,983 | 0,850 | 0,805 |
| C | 0,967 | 0,973 | 0,846 | 0,799 |
| D | 0,926 | 0,984 | 0,852 | 0,812 |
| E | 0,975 | 0,977 | 0,850 | 0,805 |
| F | 0,983 | 0,948 | 0,833 | 0,792 |

T11 et T12 plafonnent vers 0,80-0,85 pour tous les bras : la tâche elle-même est bruyante
(voir §7). Les écarts entre bras sur T9/T10 sont plus grands que sur T11/T12.

## 4. Rétention des 8 tâches de phase 1

| bras | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | moyenne |
|---|---|---|---|---|---|---|---|---|---|
| A | 0,898 | 0,987 | 0,884 | **0,527** | 0,926 | 1,000 | 0,850 | 0,854 | 0,866 |
| B | 0,915 | 0,997 | 0,893 | **0,980** | 0,940 | 1,000 | 1,000 | 0,984 | 0,964 |
| C | 0,859 | 0,995 | 0,889 | 0,980 | 0,936 | 1,000 | 1,000 | 0,977 | 0,955 |
| D | 0,889 | 0,991 | 0,889 | 0,887 | 0,975 | 1,000 | 0,956 | 0,932 | 0,940 |
| E | 0,887 | 0,993 | 0,885 | **0,609** | 0,895 | 1,000 | 0,823 | 0,928 | 0,878 |
| F | 0,898 | 0,990 | 0,880 | **0,474** | 0,915 | 1,000 | 0,829 | 0,714 | 0,838 |

T4 (parité) est le compteur de dégâts : dès qu'un bras réentraîne des neurones de T4,
elle tombe de 0,98 à 0,47-0,61. F (proximité) fait pire que le hasard parce que les voisins
d'une tâche proche sont justement les neurones de T3/T4, co-adaptés.

## 5. Courbe de convergence (exactitude en phase 2 contre pas)

| bras | 25 pas | 50 | 75 | 100 | 150 | 300 | final |
|---|---|---|---|---|---|---|---|
| A | 0,833 | 0,842 | 0,878 | 0,896 | 0,902 | — | 0,904 |
| B | 0,764 | 0,788 | 0,805 | 0,811 | 0,824 | 0,851 | 0,892 |
| C | 0,790 | 0,810 | 0,822 | 0,826 | 0,829 | 0,898 | 0,896 |
| D | 0,820 | 0,824 | 0,833 | 0,836 | 0,864 | 0,885 | 0,894 |
| E | 0,818 | 0,826 | 0,827 | 0,831 | 0,851 | 0,897 | 0,902 |
| F | 0,823 | 0,824 | 0,829 | 0,830 | 0,855 | 0,885 | 0,889 |

Pas nécessaires pour atteindre 0,80 sur la tâche (moyenne), et temps correspondant
relativement à A :

| bras | pas | temps / temps de A |
|---|---|---|
| A | 27 | 1,00× |
| B | 92 | 1,70× |
| C | 52 | 1,04× |
| D | 33 | 0,72× |
| E | 35 | 0,69× |
| F | 33 | 0,76× |

La sélection ne fait pas converger plus vite : A reste le plus rapide en pas. D, E et F
gagnent un peu en temps réel parce que chaque pas coûte moins cher, pas parce qu'ils
apprennent plus vite. La sélection n'améliore pas non plus l'exactitude finale.

## 6. Verdict par bras selon le critère

Référence A : 1,06 ms/pas, rétention P1 0,866. Hasard E : exactitude P2 0,902.

| bras | 1. ms/pas ≤ 0,70×A | 2. rétention ≥ A − 0,02 | 3. ≥ E + 0,05 | 4. écart graines < gain | verdict |
|---|---|---|---|---|---|
| C | oui (0,59) | oui (0,955) | **non** (0,896) | **non** | **REJETÉ** |
| D | oui (0,63) | oui (0,940) | **non** (0,894) | **non** | **REJETÉ** |
| F | oui (0,70, limite) | **non** (0,838) | **non** (0,889) | **non** | **REJETÉ** |

**Verdict : la sélection par score d'utilité est REJETÉE.** Aucun bras C/D/F ne bat le
hasard E sur l'exactitude : E (0,902) est même le meilleur des bras sélectifs. Le score
d'utilité n'apporte donc rien à l'apprentissage sur ce banc, et le gain par rapport au
hasard est nul ou négatif.

Ce que le critère ne capte pas, et qui est mesuré : C et D **protègent mieux la rétention**
que E (0,955 et 0,940 contre 0,878) et que A (0,866). Le score sert à choisir *quels*
anciens neurones on a le droit de toucher, pas à apprendre plus vite.

Le témoin B (neufs seuls) domine A : rétention 0,964 contre 0,866 (+0,098, stable sur les
3 graines), 0,54 contre 1,06 ms/pas, pour 0,012 d'exactitude en moins (dans l'écart entre
graines). Il converge 1,7× plus lentement en temps et fait exploser le réseau (+101
neurones, H 213). B n'est pas un bras « sélection » au sens du critère, donc il ne peut pas
être RETENU ; il est reporté comme mesure.

## 7. Routeur sur les paires ambiguës — le vrai point dur

| mesure | exactitude | seuil 0,90 |
|---|---|---|
| global 12 tâches | 0,907 | oui |
| paire T9 / T10 (deux comptages voisins) | 1,000 | oui |
| **paire T11 / T12 (deux classifications voisines)** | **0,542** | **NON** |
| **paire T3 / T11** | **0,653** | **NON** |
| T11 seule | 0,500 | NON |
| T12 seule | 0,583 | NON |

Le routeur est à 1,000 sur 10 des 12 tâches, mais à **0,500 sur T11** : il ne distingue pas
deux tâches qui ne diffèrent que par une petite translation de moyenne dans les mêmes
dimensions. Le 0,907 global est trompeur : il cache une paire à pile ou face.
**C'est le point dur du système.** Un descripteur fondé sur moyenne/écart-type ne peut pas
séparer deux tâches qui n'ont presque pas de signature statistique distincte.

## 8. Ce que je n'ai pas mesuré

- Le vrai P.U.L.S.E. : aucun chiffre du projet n'est utilisé ni comparé.
- 4 tâches de phase 2 seulement, un seul ordre (T1→T12), pas de phase 3.
- Pas de balayage de la règle d'utilité (autres scores, autre taille de lot de calibrage,
  autre pourcentage), ni de K, ni de sigma.
- Pas de test du routeur avec quelques exemples étiquetés par tâche ou avec une signature
  imposée : c'est pourtant la piste évidente pour T11/T12.
- 3 graines : les écarts d'exactitude < 0,02 entre bras ne sont pas significatifs.
- Pas de GPU, pas de réseau profond ; temps mesurés sur une VM partagée, 1 thread.
- Le coût mémoire de la croissance (H 213 pour B) n'est pas converti en latence réelle.

## 9. Fiche « ce qu'on intègre dans P.U.L.S.E. »

1. **Garder la config phase 1 de la v1** (croissance, étiquettes dures, halo 0). Non
   re-testée ici, elle sert de base. Prix : ~120 neurones, 1,0 ms/pas.
2. **Phase 2 : entraîner les neurones neufs seulement (B)** si la rétention prime.
   Mesuré : rétention 0,964 contre 0,866 pour A, 0,54 contre 1,06 ms/pas.
   Prix : convergence 1,7× plus lente et +101 neurones (H 213, 11,3 k paramètres).
3. **Si la vitesse d'apprentissage prime, garder A** (27 pas pour 0,80) et accepter
   0,10 de rétention perdue. C'est le choix par défaut du critère, faute de bras retenu.
4. **Compromis mesuré : D** (neufs + 25 % des mieux notés) : 33 pas, 0,63 ms/pas,
   rétention 0,940, soit 1,7× moins cher que A pour 0,074 de rétention gagnée et 0,010
   d'exactitude perdue (bruit). C'est le seul usage défendable du score d'utilité.
5. **Ne pas utiliser la proximité (F)** : rétention 0,838, la pire, et aucune vitesse gagnée.
6. **Ne pas s'appuyer sur le routeur pour des tâches proches** : 0,500 sur T11/T12.
   Ajouter un signal (un exemple étiqueté par tâche, ou un identifiant explicite) avant de
   router en production.

Prix total de la campagne v2 : 18 runs, **62 s de CPU**, 324 Mo de pointe, 17 tests.
