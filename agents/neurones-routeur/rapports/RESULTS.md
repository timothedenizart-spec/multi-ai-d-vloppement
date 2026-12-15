# P.U.L.S.E. — résultats mesurés et verdict

Tous les chiffres viennent de commandes exécutées sur cette machine :
`run_experiments.py --seeds 0 1 2` (18 runs, 54 s), puis `analysis.py` et `dump_tags.py`.
Tables détaillées : `docs/TABLES.md`. CSV : `results/learning.csv`, `retention.csv`,
`routing.csv`, `geometry.csv`, `costs.csv`, `tags_full_s0.csv`, `summary.csv`.

## 1. Ce qui a été mesuré

| famille | fichier | résultat en une ligne |
|---|---|---|
| apprentissage | `learning.csv` | chaque tâche apprend ≥ 0,88 avec croissance ; sans croissance, T5-T8 tombent à 0,30-0,64 |
| rétention | `retention.csv` | 0,958 en moyenne sur 8 tâches sans halo contre 0,898 pour le monolithique |
| routage | `routing.csv` | 100 % de symboles corrects (144/144), routeur séparé, sans étiquettes |
| halo | `retention.csv` + `summary.csv` | 0 % : perte 0,000 ; 25 % : 0,021 (T1-T3) ; 50 % : 0,051 |
| croissance | `learning.csv` | 0 à 24 neurones ajoutés par tâche, 88-96 au total, plafond 160 jamais atteint |
| sparsité | `learning.csv` | 32 % de neurones activés sans halo, 53 % à 25 %, 74 % à 50 % |
| communication | `geometry.csv` | p(d) moyen 0,23-0,38 ; ablation `no_comm` sans gain mesurable |
| coût | `costs.csv` | 3,5-6,3 k paramètres, 0,54-1,43 ms/pas, 321-323 Mo, run ≤ 6,6 s |

## 2. Rétention, tâche par tâche (exactitude finale, moyenne de 3 graines)

| bras | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | moyenne |
|---|---|---|---|---|---|---|---|---|---|
| `full` (25 % halo) | 0,909 | 0,977 | 0,863 | 0,553 | 0,826 | 1,000 | 1,000 | 0,964 | 0,886 |
| `no_halo` (0 %) | 0,917 | 0,993 | 0,892 | 0,962 | 0,987 | 1,000 | 0,975 | 0,941 | **0,958** |
| `halo50` | 0,863 | 0,923 | 0,861 | 0,617 | 0,816 | 1,000 | 1,000 | 1,000 | 0,885 |
| `no_comm` | 0,884 | 0,979 | 0,846 | 0,635 | 0,919 | 1,000 | 0,928 | 1,000 | 0,899 |
| `no_growth` | 0,900 | 0,997 | 0,888 | 0,905 | 0,638 | 0,339 | 0,298 | 0,556 | 0,690 |
| `mono` | 0,892 | 0,977 | 0,900 | 0,595 | 0,819 | 1,000 | 1,000 | 1,000 | 0,898 |

La tâche T4 (parité 4 bits) est celle qui casse : 0,553 avec halo 25 %, 0,595 pour le
monolithique, 0,962 sans halo. C'est le halo qui emprunte et réécrit les neurones de T4.

## 3. Verdict selon les critères du protocole

Perte de rétention sur T1-T3 (moyenne de 3 graines) : `mono` = 0,0165. Le seuil est donc
0,5 × 0,0165 = 0,00825.

| bras | apprend 8/8 ≥ 0,80 | perte T1-T3 < 0,00825 | rétention T1-T3 ≥ 0,80 | routage ≥ 0,90 | verdict du bras |
|---|---|---|---|---|---|
| `full` (système complet) | oui (min 0,883) | **non (0,0208)** | oui (0,916) | oui (1,000) | **échoue** sur la rétention |
| `no_halo` | oui (min 0,879) | oui (0,0000) | oui (0,934) | oui (1,000) | **réussi** |
| `halo50` | oui (min 0,872) | non (0,0512) | oui (0,882) | oui (1,000) | échoue |
| `no_comm` | oui (min 0,881) | non (0,0326) | oui (0,903) | oui (1,000) | échoue |
| `no_growth` | **non (min 0,292)** | oui (0,0061) | oui (0,928) | oui (1,000) | échoue |
| `mono` (témoin) | oui (min 0,896) | référence | oui (0,923) | oui (1,000) | témoin |

**Verdict global : PARTIEL.**

- L'architecture demandée fonctionne : croissance adaptative, étiquettes, routeur 100 %,
  apprentissage de 8 tâches différentes dans un seul réseau.
- Le système **complet** (halo 25 %) **échoue** au critère de rétention qu'il s'était fixé :
  il perd 0,021 sur T1-T3, plus que la moitié de la perte du monolithique (0,008).
- Le **même système avec 0 % de halo réussit** tous les critères : rétention 0,958,
  perte 0,000, apprentissage min 0,879, routage 1,000.
- Le chiffre « 25 % » n'est donc **pas vérifié** : il est **contredit** sur ce banc.
  La perte croît avec le halo (0,000 → 0,021 → 0,051) et la part activée aussi
  (32 % → 53 % → 74 %) ; l'écart au 25 % visé est de +28 points de neurones activés.

## 4. Ce que chaque mécanisme apporte réellement

- **Croissance : indispensable, mais pour la capacité, pas pour la rétention.**
  Sans croissance (H = 160 dès le départ), T5 à T8 ne sont pas apprises (0,638 / 0,339 /
  0,298 / 0,556). Les étiquettes saturent les 160 neurones en six tâches. Avec croissance,
  chaque tâche coûte 0 à 24 neurones neufs (moyenne 10) et le total se stabilise à 88-96.
  La croissance s'arrête dans chaque tâche dès le seuil 0,90 atteint ; elle ne s'arrête pas
  globalement (8 neurones ajoutés à chaque nouvelle tâche), mais elle ne s'emballe pas :
  le plafond de 160 n'est jamais atteint.
- **Étiquettes + masque : c'est eux qui protègent la rétention.** `no_halo` garde 0,958 de
  moyenne et ne perd rien. C'est exactement le piège annoncé : un masque par tâche suffit.
- **Halo : coût net, aucun bénéfice mesuré.** À 25 % il ne fait pas mieux apprendre
  (exactitude à l'apprentissage 0,961 contre 0,958 sans halo) et il détruit T4.
  À 50 % il fait encore plus de dégâts.
- **Communication probabiliste : effet non mesurable.** `no_comm` = 0,899 de rétention
  moyenne contre 0,886 pour `full`, mais 0,033 de perte sur T1-T3 contre 0,021 : les deux
  écarts vont en sens inverse et restent dans la variabilité de 3 graines. Les liens sont
  bien tirés (p moyen 0,23-0,38, distances 0,80-1,07), mais ils n'améliorent ni
  l'apprentissage ni la rétention ici.
- **Étiquettes réelles** (graine 0) : T3 reçoit `T3-024` … `T3-031`, cœur = `T3-031`, `T3-028`,
  `T3-027`, `T3-025`, … Table complète dans `results/tags_full_s0.csv`.
- **Routeur : 100 %, mais le banc est facile.** Les descripteurs statistiques séparent
  parfaitement les 8 tâches synthétiques. Ce chiffre ne prouve rien sur des tâches réelles
  proches ; il prouve seulement que le montage (descripteur sans étiquette → MLP → symbole)
  fonctionne et ne voit pas les étiquettes de test.
- **Neurones par tâche** : T1 16, T2 8, T3 8, T4 24, T5 16, T6 8, T7 8, T8 8 (graines 0 et 1),
  total 96. La parité est la tâche la plus chère.

## 5. Pièges confirmés

1. Le masque par tâche suffit à la rétention : `no_halo` ne perd rien. La croissance et la
   communication n'y sont pour rien.
2. Le halo n'est pas un mécanisme de protection : il rend entraînables des neurones déjà
   étiquetés à d'autres tâches, donc il **crée** l'oubli qu'il était censé éviter.
3. Une croissance « qui s'arrête » se juge par tâche, pas globalement : le réseau continue
   d'ajouter 8 neurones par nouvelle tâche.
4. La tâche de parité est le point faible de tous les bras qui partagent des neurones
   (`full`, `mono`) ; seul `no_halo` la garde.

## 6. Ce que je n'ai pas mesuré

- Aucune comparaison avec le vrai P.U.L.S.E. : le dépôt était vide, je n'ai recalculé que
  mes propres chiffres.
- 8 tâches synthétiques de 16 dimensions, un seul ordre (T1→T8), pas de changement de domaine.
- Pas de balayage de K (taille du cœur étiqueté), de la taille de l'espace de travail (24),
  de sigma (0,7), de gamma (0,5) ni du pas d'attraction.
- Pas de test statistique : 3 graines, chiffres descriptifs. Les écarts de 0,01-0,03 sont
  dans le bruit.
- Pas de GPU, pas de réseaux profonds, pas d'apprentissage en flux avec rejeu.
- Le routage n'a pas été testé avec des tâches qui se ressemblent, ni avec des descripteurs
  bruités.

## 7. Recommandation pour P.U.L.S.E., avec le prix en calcul

À intégrer :

1. **Croissance par blocs sur échec du seuil** (8 neurones, seuil 0,90, plafond 160).
   Mesuré : sans elle, 4 des 8 tâches ne sont pas apprises. Prix : 0,74 ms/pas,
   3,7 k paramètres, 3,5 s pour les 8 tâches, 321 Mo.
2. **Étiquettes dures + activation par symbole, halo 0 %.** Prix identique ; c'est le
   réglage qui donne 0,958 de rétention contre 0,898 pour le monolithique.
3. **Routeur séparé sur descripteurs sans étiquettes**, à conserver mais à valider sur des
   tâches réelles avant de se fier aux 100 %.

À ne pas intégrer en l'état :

4. **Halo 25 %** : +0,021 de perte sur T1-T3, −0,41 sur T4, +21 points de neurones activés,
   aucun gain d'apprentissage.
5. **Communication latérale probabiliste** : aucun gain mesuré ; 0,14 ms/pas d'écart
   (0,74 contre 0,60), sur des tailles de réseau légèrement différentes.
   À réessayer seulement avec des poids latéraux appris et un sigma balayé.

Prix total de la campagne de mesure : 18 runs, 54 s de calcul CPU, 321 Mo de pointe.
Le bras sans croissance coûte 1,9× plus cher par pas (1,43 contre 0,74 ms) et apprend
4 tâches de moins : la croissance est aussi l'option la moins chère.
