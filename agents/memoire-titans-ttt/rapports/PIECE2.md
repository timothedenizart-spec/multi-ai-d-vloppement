# Pièce 2 — rétention, robustesse du gain, interférence Titans + TTT

Suite de `docs/RESULTATS.md`. Trois étapes, dans l'ordre demandé. Aucun run lourd
en parallèle, graine notée partout, tous les chiffres viennent des commandes
ci-dessous (`logs_seeds.txt`, `logs_remedes.txt`, `logs_interf.txt`,
`results/*.csv`).

```bash
.venv/bin/python -m bench.seeds          # 2 bras × 3 graines (1337, 2025, 4242)
.venv/bin/python -m bench.remedies       # socle, rejeu 10 %, EWC, Titans + rejeu
.venv/bin/python -m bench.interference   # correction de l'interférence, 1 essai
.venv/bin/python -m unittest discover -s tests   # 21 tests
```

Tests : **21 / 21 passent** (les 14 de la pièce 1 + 7 nouveaux : tampon de rejeu
et protection de la tâche A, Fisher, pénalité EWC nulle en θ puis positive,
monotonie en λ, découplage mémoire/TTT).

Critères, écrits avant les runs (dans l'en-tête de `bench/remedies.py`) :
un remède est **RETENU** s'il réduit la chute de bpc sur A d'au moins **50 %**
sans dégrader B de plus de **0,10 bit/token**. Le gain de Titans ne compte que
s'il dépasse l'écart entre graines.

## 1. Sécuriser le gain de Titans — `results/graines.csv`

Mêmes réglages que la pièce 1 : langue 600 pas, rappel associatif 1200 pas,
socle identique, seule l'option mémoire change.

| bras | bpc validation | rappel d = 100 | rappel d = 1000 |
|---|---|---|---|
| socle (3 graines) | 2,2865 ± 0,0123 | 0,3516 ± 0,0295 | 0,3425 ± 0,0303 |
| Titans momentum (3 graines) | 2,2490 ± 0,0125 | 0,9967 ± 0,0041 | 0,9701 ± 0,0325 |
| **gain apparié par graine** | **−0,0375 ± 0,0245** | **+0,6452 ± 0,0283** | **+0,6276 ± 0,0417** |

Détail par graine (bpc validation) : 1337 → 2,2952 / 2,2368 (−0,0584) ;
2025 → 2,2724 / 2,2618 (−0,0106) ; 4242 → 2,2919 / 2,2483 (−0,0436).

Lecture :

- **rappel associatif : gain massif et stable.** +62,8 points à d = 1000,
  écart-type 4,2 points. Le gain est 15 fois plus grand que la dispersion
  entre graines. Il tient.
- **langue : le gain tient, mais de peu.** −0,0375 bpc pour un écart entre
  graines de 0,0245. Le gain est plus grand que l'écart, donc il compte, mais
  la marge est de 1,5 écart-type, et la graine 2025 ne donne que −0,011 bpc.
  Il faut le présenter comme « petit mais reproductible », pas comme acquis.
  Une graine seule (celle de la pièce 1, −0,058) exagérait le gain.

## 2. Rétention — `results/remedes.csv`

Tâche A = langue (250 pas), tâche B = rappel associatif (250 pas), graine 1337.

| bras | params | bpc A avant | bpc A après | **chute** | réduction | exactitude B | bits/token B | verdict |
|---|---|---|---|---|---|---|---|---|
| socle | 147 450 | 2,6859 | 7,8479 | +5,1620 | — | 0,1562 | 4,8211 | référence |
| **rejeu 10 %** | 147 450 | 2,6859 | 2,7968 | **+0,1108** | **97,9 %** | 0,1406 | 4,8619 (+0,041) | **RETENU** |
| EWC (λ = 1e5) | 147 450 | 2,6859 | 4,2126 | +1,5267 | 70,4 % | 0,0820 | 5,4866 (+0,666) | rejeté |
| **Titans + rejeu 10 %** | 163 835 | 2,5852 | 2,7963 | **+0,2111** | **95,9 %** | 0,2109 | 3,9688 (−0,852) | **RETENU** |

Rejeu : tampon de 48 fenêtres de 129 tokens de la tâche A (~25 ko), réinjecté à
10 % de chaque lot de B (3 séquences sur 32). L'oubli tombe de 5,16 à 0,11 bpc
sans coût sur B (B perd 1,6 point d'exactitude, 0,041 bit/token).

EWC : Fisher diagonal estimé sur 8 lots de A, snapshot de θ après A, pénalité
`λ/2 · Σ F_i (θ_i − θ*_i)²`. Calibration de λ sur 3 valeurs × 40 pas de B
(`results/ewc_lambda.csv`) : 1e3 → chute +3,17 ; 1e4 → +2,29 ; 1e5 → +1,18.
λ = 1e5 retenu parce que c'est le moins destructeur. EWC coupe l'oubli de 70 %,
mais la tâche B perd 0,67 bit/token : **rejeté par le critère**, alors que la
moitié du remède fonctionne.

Titans + rejeu : même oubli que le rejeu seul (0,21 contre 0,11), et une
**meilleure tâche B que le socle** (0,211 d'exactitude, −0,85 bit/token) : les
deux mécanismes ne se gênent pas sur la rétention.

Coût mesuré du remède (mêmes 250 + 250 pas, graine 1337) : socle 13,9 s,
rejeu 22,5 s (×1,6), EWC 16,0 s (×1,2), Titans + rejeu 54,1 s (×3,9).

## 3. Interférence Titans + TTT — `results/interference.csv`

Essai unique : la mémoire est lue sur l'état GRU brut et le TTT travaille aussi
sur cet état brut ; les deux lectures partent de la même entrée, donc la lecture
mémoire est figée pour le pas (`decouple=True`, `pulse/model.py`).

| bras | d = 10 | d = 100 | d = 1000 |
|---|---|---|---|
| Titans seul (référence pièce 1) | 1,000 | 0,998 | 0,996 |
| les deux, sans correction | 1,000 | 0,988 | 0,340 |
| les deux, avec correction | 0,992 | 0,979 | **0,018** |

La correction **n'aide pas, elle empire** : 0,018 à d = 1000, c'est-à-dire la
chance. Le couplage que j'incriminais n'était donc pas la cause, ou pas la
cause principale : c'est la sortie du TTT elle-même qui dérive sur 1 000 pas
quand elle est entraînée sur l'état brut (les poids rapides accumulent du bruit
que la mémoire ne compense plus). Je n'ai pas d'autre essai autorisé.

**Décision : abandonner la combinaison Titans + TTT.** Titans seul, ou
Titans + rejeu. Le TTT seul était déjà à jeter (pièce 1 : +0,038 bpc, 0,010 à
d = 1000).

## Verdict par remède

| remède | réduction de l'oubli | coût sur B | retenu |
|---|---|---|---|
| rejeu 10 % | 97,9 % | +0,041 bit/token (−1,6 pt) | **oui** |
| EWC (λ = 1e5) | 70,4 % | +0,666 bit/token (−7,4 pts) | non |
| Titans + rejeu 10 % | 95,9 % | −0,852 bit/token (+5,5 pts) | **oui** |

## Ce que je n'ai pas mesuré

- la rétention n'a qu'**une graine** (1337) et un seul couple de tâches ;
- pas de balayage de la taille du tampon ni du taux de rejeu (10 % et 48 fenêtres
  seulement) ; le bon réglage est peut-être plus petit, donc moins cher ;
- EWC : 3 valeurs de λ seulement, choisies sur 40 pas de B ; une grille plus
  fine, ou une pénalité par couche, pourrait sauver la tâche B ;
- la tâche B est sous-entraînée (250 pas) : l'« exactitude B » compare des bras
  qui n'ont pas fini d'apprendre B ;
- pas de mesure du rejeu sur une troisième tâche, ni de consolidation de la
  mémoire Titans dans les poids lents ;
- pas d'isolation définitive de la cause de l'interférence : un seul essai de
  correction, comme demandé.

## Recommandation finale pour P.U.L.S.E.

1. **Garder Titans avec momentum.** Prix : +16 385 paramètres (+11 %),
   ×3,4 en temps par pas (84,6 ms contre 25,2 ms, T = 128, B = 16),
   +35 Mo de pic RSS. Gain : +62,8 points de rappel à d = 1000 sur 3 graines,
   −0,038 bpc de langue.
2. **Ajouter le rejeu 10 % comme mécanisme de rétention.** Prix : un tampon de
   48 séquences (~25 ko, aucun paramètre), ×1,6 sur le temps d'entraînement
   dans mon run. Gain : l'oubli passe de 5,16 à 0,11 bpc sur la tâche A.
   C'est le remède le moins cher et le plus efficace mesuré ici.
3. **Empiler les deux** si le budget le permet : ×3,9 de temps, 163 835
   paramètres, oubli 0,21 bpc et une tâche B meilleure que le socle.
4. **Ne pas intégrer EWC à ce stade** (dégrade B de 0,67 bit/token), ni le TTT,
   ni la combinaison Titans + TTT (0,018 à d = 1000).
5. Le vrai ordre de grandeur à retenir : la mémoire Titans n'empêche pas l'oubli
   (5,44 de chute pour Titans seul dans la pièce 1). C'est le rejeu qui protège
   les poids lents, pas la mémoire d'inférence.
