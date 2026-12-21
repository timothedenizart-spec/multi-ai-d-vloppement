# Sources figées de la tranche 60 000 (tranche 3/5)

Copie octet pour octet des 5 fichiers réellement utilisés par le processus
`phase1_train.py` de la tranche 3/5, figée le 21 décembre 2026 à 16h18.

- Tranche : 3/5, 20 000 pas de 40 000 à 60 000
  (`--slice-start 40000 --slice-tag 60000 --steps 60000 --etape 5 --threads 1
  --seed 0 --lr 0.003 --weight-decay 0.01 --lambda-rec 0.1 --lambda-jepa 0.1
  --checkpoint-every 25 --eval-val`).
- Processus : `phase1_train.py` PID 4264 (lancé le 21/12/2026 à 14h30:39 par
  `lancer_tranches.py` PID 13556), lancé sans `--optimisations` : le défaut
  `tout` de l'`optimisations.py` figé ci-dessous vaut
  `delta-ctm, gru-fusion, stats`.
- Worktree d'origine : `freebuff/systeme-deux-phases` (branche locale et
  distante au commit `9bfb92c38824f2056a1791451bc10906a055fc82`,
  « Etape 5 : tranche 40000/97656 pas (2/5 tranches) ; mesures et
  verdict=reussi »), sans aucune modification de ce worktree.
- État du worktree d'origine au moment de la copie : `phase1_train.py`
  modifié non commité (+7 lignes : `--optimisations` et activation) et
  `accelerateur.py`, `gru_fusion.py`, `optimisations.py`, `stats_fusion.py`
  non suivis. Ces 5 fichiers n'étaient donc **pas** commités sur
  `freebuff/systeme-deux-phases` ; ils sont figés ici pour que le code de la
  tranche 3 soit traçable.

## Empreintes SHA256 (identiques source et copie, avant et après copie)

Voir `SHA256SUMS.txt` :

- `phase1_train.py` : `cddc773c1b3ff651d7a66ba708fa64f69abd77a4afeb87c0deecc71b2b8e97b6`
- `accelerateur.py` : `a784d0b171bb240a1fdb68dae77cf96fb6329a9d97da8583039dada66b6f7281`
- `gru_fusion.py` : `eb9c3a4c57184db1861a447d587bcdcf78e70ae09492e7d50977db8919702b35`
- `optimisations.py` : `4655aa2211cbda01c5688a9f2b51a01e4a7c69700d13a21462789e668efc82e6`
- `stats_fusion.py` : `da777e6d53b90556d625a0d3f7dbc509135de6b0a4f443b93fda620b707a476f`
