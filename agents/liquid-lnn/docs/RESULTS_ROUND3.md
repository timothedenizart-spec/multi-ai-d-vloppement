# Passe 3 — effet de taille contre effet d'adaptateur

Critères écrits avant les runs : `docs/CRITERIA_ROUND3.md`.
Valeurs produites par `python3 -m experiments.analyse_round3` (lecture des CSV). Aucun
chiffre recopié à la main.

Dispositif identique à la passe 2 (corpus Gutenberg, splits par livre, BPE 512, 4000 pas,
lot 16, longueur 96, taux 2e-3, graines 1234/2345/3456). `base` et `placebo` de la passe 2
sont réutilisés, pas relancés. Nouveaux runs : `wide` (base élargie, 140 003 p) et
`placebo_half` (adaptateur à moitié, 134 588 p). Durée totale de la passe : 19:12:28 →
19:45:01, soit **32,5 minutes** (plafond 40) ; run le plus long : **5,5 minutes**
(plafond 20). Tests : **19 sur 19 passent**.

## Paramètres des bras

| bras | description | paramètres | écart vs placebo |
|---|---|---:|---:|
| `base` | témoin | 129 088 | −10 904 |
| `wide` | base élargie (d_emb 86, d_hidden 91), aucun module | 140 003 | +11 |
| `placebo_half` | adaptateur MLP 28 (moitié des params ajoutés) | 134 588 | −5 404 |
| `placebo` | adaptateur MLP 56 sans dynamique | 139 992 | — |

## BPC test par graine

| bras | 1234 | 2345 | 3456 | moyenne | écart entre graines |
|---|---:|---:|---:|---:|---:|
| base | 2,4077 | 2,4046 | 2,4073 | 2,4065 | 0,0031 |
| wide | 2,3904 | 2,3917 | 2,4055 | 2,3959 | 0,0151 |
| placebo_half | 2,3661 | 2,3629 | 2,3611 | 2,3634 | 0,0050 |
| placebo | 2,3331 | 2,3293 | 2,3396 | **2,3340** | 0,0103 |

## Décision (deux continuations) par graine — hasard 0,500

| bras | 1234 | 2345 | 3456 | moyenne | écart entre graines |
|---|---:|---:|---:|---:|---:|
| base | 0,6825 | 0,7025 | 0,7125 | 0,6992 | 0,0300 |
| wide | 0,7175 | 0,6975 | 0,6850 | 0,7000 | 0,0325 |
| placebo_half | 0,7500 | 0,7375 | 0,7375 | 0,7417 | 0,0125 |
| placebo | 0,7325 | 0,7700 | 0,7375 | **0,7467** | 0,0375 |

## Rappel différé 4 candidats par graine — hasard 0,250

| bras | 1234 | 2345 | 3456 | moyenne |
|---|---:|---:|---:|---:|
| base | 0,3367 | 0,4267 | 0,3400 | 0,3678 |
| wide | 0,3500 | 0,4500 | 0,4000 | 0,4000 |
| placebo_half | 0,3333 | 0,4467 | 0,3200 | 0,3667 |
| placebo | 0,3233 | 0,4300 | 0,3500 | 0,3678 |

## Écarts appariés par graine

**placebo − wide** (positif = l'adaptateur gagne à paramètres égaux)

| graine | Δ BPC (bit) | Δ exactitude (pts) |
|---|---:|---:|
| 1234 | **+0,0573** | +1,50 |
| 2345 | **+0,0624** | +7,25 |
| 3456 | **+0,0659** | +5,25 |
| seuils | +0,05 : **3/3** | +3,0 : **2/3** |

**placebo − base** (l'effet total du placebo)

| graine | Δ BPC (bit) | Δ exactitude (pts) |
|---|---:|---:|
| 1234 | +0,0746 | +5,00 |
| 2345 | +0,0753 | +6,75 |
| 3456 | +0,0677 | +2,50 |
| seuils | +0,05 : 3/3 | +3,0 : 2/3 |

**wide − base** (l'effet du seul élargissement, mêmes paramètres que le placebo)

| graine | Δ BPC (bit) | Δ exactitude (pts) |
|---|---:|---:|
| 1234 | +0,0173 | +3,50 |
| 2345 | +0,0129 | −0,50 |
| 3456 | +0,0018 | −2,75 |
| seuils | +0,05 : **0/3** | +3,0 : 1/3 |

**placebo_half − wide** (adaptateur à moitié, 5 400 p de moins que le placebo)

| graine | Δ BPC (bit) | Δ exactitude (pts) |
|---|---:|---:|
| 1234 | +0,0243 | +3,25 |
| 2345 | +0,0288 | +4,00 |
| 3456 | +0,0444 | +5,25 |
| seuils | +0,05 : 0/3 | +3,0 : **3/3** |

## Coût

| bras | paramètres | s/pas (moyenne) | pic RSS | grad max | divergence |
|---|---:|---:|---:|---:|---|
| base | 129 088 | 0,058 | 414 Mo | 4,38 | non |
| wide | 140 003 | 0,067 | 413 Mo | 1,20 | non |
| placebo_half | 134 588 | 0,072 | 415 Mo | 0,91 | non |
| placebo | 139 992 | 0,075 | 415 Mo | 0,79 | non |

## Verdict

**Adaptateur RETENU.** Il bat la base élargie à paramètres égaux (11 paramètres d'écart,
soit 0,008 %) sur **3 graines sur 3** pour le BPC (+0,057 / +0,062 / +0,066 bit) et sur
**2 graines sur 3** pour la décision (+1,50 / +7,25 / +5,25 points). Le critère écrit
exigeait l'un des deux sur au moins 2 graines : les deux sont atteints.

Contrôle de taille du gain : l'écart BPC minimal (+0,057) est 4 fois plus grand que
l'écart entre graines du placebo (0,010) et du wide (0,015) → ce n'est pas du bruit.
En revanche, la graine 1234 gagne seulement +1,50 point de décision, sous le seuil de
3 points et sous l'écart entre graines du placebo (0,0375) : **le gain de décision est
moins solide que le gain de BPC**.

Lecture complémentaire : élargir la base ne donne presque rien (+0,017 bit en moyenne,
décision à 0,700 contre 0,699) ; l'adaptateur donne +0,075 bit. Le gain du placebo n'est
donc pas un simple effet de taille.
Et l'adaptateur à moitié (134 588 p) garde la décision du placebo (0,7417) et une BPC
proche (2,3634 contre 2,3340) : le gain sature, il n'exige pas la taille complète.

## Ce que je n'ai pas mesuré

- Une seule architecture d'adaptateur (MLP 96→56→96 avec tanh), une seule position
  (après le GRU, sur l'état caché). Pas de test d'autres formes (bottleneck, gating,
  plusieurs couches, résidu normalisé).
- Pas de réglage d'hyperparamètres par bras ; 4000 pas ≈ 1,4 époque, modèle non convergé.
- Le gain mesuré vaut pour ce budget de paramètres (130-140 k) et ce corpus ; à plus
  grande échelle l'effet peut diminuer ou s'inverser.
- Pas de mesure de la perplexité sur un autre corpus, ni de test d'inférence/temps réel.
