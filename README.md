# multi-ai-d-vloppement

Depot de travail commun des agents IA du projet P.U.L.S.E. / pulse-essaim.

## Regle de depot

- Une branche par brique ou par chantier : `freebuff/<nom-du-chantier>` (ex. `freebuff/socle-e1`, `freebuff/paquets-calcul`).
- Un dossier par agent dans la branche : `agents/<nom-du-chantier>/` avec le code, les mesures (CSV/JSON) et un `RAPPORT.md` qui dit ce qui a ete fait, les chiffres obtenus et ce qui reste a faire.
- Pas de poids de modele (`*.pt`, `*.bin`, `*.npz` volumineux), pas de corpus brut, pas de `__pycache__`, pas de `.venv`.
- Chaque agent pousse sa branche, ne touche pas aux branches des autres.

## Acces

Cle de deploiement en ecriture sur ce seul depot, enregistree dans les secrets du projet sous `MULTI_DEPLOY_KEY`.

```bash
printf '%s' "$MULTI_DEPLOY_KEY" > /tmp/multi_key ; chmod 600 /tmp/multi_key
SSH="ssh -i /tmp/multi_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
git -c core.sshCommand="$SSH" push git@github.com:timothedenizart-spec/multi-ai-d-vloppement.git HEAD:refs/heads/freebuff/<chantier>
```

## Etat des chantiers

Voir la branche `main` et les `RAPPORT.md` de chaque branche.

## Branche `freebuff/accelerateur-integre` — intégration tranche 3 + accélérateurs

Base : commit de tranche `9bfb92c` de `freebuff/systeme-deux-phases`.
Cette branche rend la branche de tranche propre (5 sources de la tranche 3
ajoutées) et y ajoute les modules, tests et outils de la branche
`freebuff/accelerateur-paquets` pour que l'ensemble soit testable.

### Fichiers ajoutés et ce qu'ils apportent

- `agents/systeme-deux-phases/sources_figees/tranche_60000/` : copie de
  référence **inchangée octet pour octet** des 5 sources de la tranche 3
  (`phase1_train.py`, `accelerateur.py`, `gru_fusion.py`, `optimisations.py`,
  `stats_fusion.py`) + `README.md` + `SHA256SUMS.txt` (branche
  `freebuff/accelerateur-dans-tranches`, commit `6a93af8`).
- `agents/systeme-deux-phases/src/phase1_train.py` : identique à la source
  figée (active `--optimisations`, écrit `optimisations` dans le résultat).
- `agents/systeme-deux-phases/src/accelerateur.py` : identique à la source
  figée (leviers `delta-ctm` : DeltaLoop et CTM sans copie morte).
- `agents/systeme-deux-phases/src/gru_fusion.py` : identique à la source figée
  (levier `gru-fusion` : GRUPredictor en nœud autograd dédié).
- `agents/systeme-deux-phases/src/stats_fusion.py` : identique à la source
  figée (levier `stats` : statistiques de gradients sans allocations inutiles).
- `agents/systeme-deux-phases/src/optimisations.py` : version étendue depuis
  `freebuff/accelerateur-paquets` ; `LEVIERS_PROUVES = (delta-ctm, gru-fusion,
  stats, paquets, eval-paquets)` (décisions Timothée Denizart du 24/12/2026
  après bancs ABBA : paquets +6,0 %, 9/10 blocs ; eval-paquets +4,6 %, 3/3
  blocs sur validation complète, identité bits) et levier optionnel `mots`.
  `tout` renvoie les 5 leviers prouvés ; `mots` ne s'active que par son nom.
  Pour les 3 leviers
  de la tranche, les appels d'activation sont inchangés (même ordre, mêmes
  fonctions) ; seule la copie figée de référence conserve l'ancien fichier
  octet pour octet.
- `agents/systeme-deux-phases/src/paquets.py` : levier `paquets` (boucles
  DeltaLoop et GRUPredictor par paquet de pas), bit-exact et prouvé en vitesse
  par banc ABBA (+6,0 %, 9 blocs sur 10, IC 95 % > 0) le 24/12/2026.
- `agents/systeme-deux-phases/src/paquets_eval.py` : levier `eval-paquets`
  (préparation et cache des lots d'évaluation par paquets), bit-exact.
- `agents/systeme-deux-phases/src/mots_fusion.py` : candidat `mots`
  (`word_index_batch` en un seul parcours des jetons), bit-exact.
- `agents/systeme-deux-phases/tests/test_paquets_eval_bits.py` : preuve
  bit-exact légère d'`eval-paquets` (option `--full` : validation complète).
- `agents/systeme-deux-phases/tests/test_mots_bits.py` : preuve bit-exact de
  `mots` (N = 1, 5, 20 pas + pas 1020 + `word_index` sur 1, 5, 20 lots).
- `agents/systeme-deux-phases/tests/test_optimisations_paquets.py` : test
  léger de `paquets` (banc 3 pas, CLI 3 pas, reprise sur snapshot réel) et
  contrôle de `parser_leveaux("tout") == LEVIERS_PROUVES`.
- `agents/systeme-deux-phases/tests/verification_independante_paquets.py` :
  vérification indépendante détaillée de `paquets` (non lancée par le
  lanceur unique, plus lourde).
- `agents/systeme-deux-phases/tools/bench_systeme.py` : banc réel par leviers
  (SHA modèle/optimiseurs/pertes, temps par pas).
- `agents/systeme-deux-phases/tools/bench_abba.py` : banc ABBA apparié en
  deux moitiés de 5 blocs + assembleur (critère IC 95 % > 0 et ≥ 8/10 blocs).
- `agents/systeme-deux-phases/tools/bench_eval_ab.py` : chrono A/B alterné
  d'`eval-paquets` avec contrôle d'identité bit à bit.
- `agents/systeme-deux-phases/tools/lancer_mesures_sprint.py` : lanceur unique
  machine libre (contrôle processus + garde, ABBA, chrono eval, fichier
  `sprint_mesures/decision.json`).
- `agents/systeme-deux-phases/tools/profil_detail.py`,
  `profil_etape.py`, `profil_paquets.py` : outils de profilage du pas.
- `agents/systeme-deux-phases/tools/valider_integration.py` : lanceur des
  trois tests bit-exacts ci-dessus avec sorties temporaires.

### Par défaut

`--optimisations tout` (défaut de `phase1_train.py`) active les 5 leviers
prouvés : `delta-ctm, gru-fusion, stats, paquets, eval-paquets`. `mots` est
activable uniquement en le nommant explicitement ; il n'a pas de chiffre de
vitesse.

### Commande unique de validation de la branche

```bash
cd accelerateur-integre
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tools/valider_integration.py
```

Elle exécute `test_paquets_eval_bits.py` (léger), `test_mots_bits.py` et
`test_optimisations_paquets.py`, 1 thread, sans mesure de temps, et rend 0
seulement si les trois tests sont PASS.
