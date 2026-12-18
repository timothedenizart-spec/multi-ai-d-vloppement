# Brief agent C — verification, raffinage, correction humaine

Branche : `freebuff/verif-raffinage` (a creer depuis `freebuff/axone-boucle`),
copie du dossier `agents/axone-boucle/`. Statut : code dans la branche `axone-boucle`,
tests unitaires verts, aucun chiffre mesure.

## Ce qui est deja code (a reprendre et mesurer)

- `src/verification.py` :
  - `Verifier.check(answer, expected, second_answer, model_conf)` : signaux de verification
    (similarite lexicale avec la reponse attendue, second passage, confiance -log p).
    Sans signal, retourne `has_error = None` (aucune reecriture systematique).
  - `refine_if_error(...)` : n'appelle le raffinage QUE si `has_error` est vrai.
  - `evaluate_verifier(records)` : fausses alarmes, erreurs detectees, taux de detection.
- `src/boucle.py` : `run_boucle(...)` enchaine : reponse -> verification -> (raffine si
  erreur) -> like/dislike -> correction humaine -> entrainement -> version -> remesure
  sur le banc fige ; journal JSONL.
- `src/run_axone_boucle.py` : point d'entree avec preflight bloquant (banque etanche,
  poids v6, aucun autre entrainement lourd actif).

## Travail attendu de l'agent C

1. Tester avec une reponse correcte (doit etre laissee telle quelle) et une reponse
   fausse (doit etre detectee puis corrigee).
2. Mesurer : taux de fausses alarmes, taux d'erreurs detectees, gain avant/apres
   raffinage, cout en temps.
3. Correction humaine : montrer avant/apres que la probabilite de la bonne reponse
   monte et celle de la mauvaise baisse ; verifier le journal et le rollback.
4. Versionner chaque correction (comme les versions d'expert AXONE).

## Interdits

- Ne pas modifier `src/distillation.py` (agent B).
- Pas de chiffres inventes ; un seul calcul lourd a la fois.
