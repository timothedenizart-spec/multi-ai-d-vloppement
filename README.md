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
