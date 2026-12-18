# Brief agent B — distillation + like / dislike

Branche : `freebuff/distillation-feedback` (a creer depuis `freebuff/axone-boucle`),
copie du dossier `agents/axone-boucle/`. Statut : code dans la branche `axone-boucle`,
tests unitaires verts, aucun chiffre mesure.

## Ce qui est deja code (a reprendre et mesurer)

- `src/distillation.py` :
  - `distill_text(model, tok, question, teacher_answer, lr, steps, weight)` : distillation
    sur la reponse texte de l'enseignant (CE sur ses jetons).
  - `distill_distribution(model, input_ids, teacher_logits, lr, steps, weight, temperature)` :
    KL eleve || enseignant a partir de logits enseignant alignes sur le vocabulaire BPE 1024.
  - `distill_answer(..., mode="text"|"distribution")` : refuse honnetement `distribution`
    sans logits enseignant (AXONE fournit du texte en vocabulaire mots 1723).
- `src/feedback.py` :
  - `apply_feedback(model, tok, question, kind, target_answer, lr, steps, weight)` :
    - `like` : descente de gradient sur la CE de la reponse approuvee (probabilite monte) ;
    - `dislike` : montee de gradient sur la CE de la reponse rejetee (probabilite baisse) ;
    - `correction` : entrainement sur la bonne reponse.
    Retourne `nll_before/after`, `prob_before/after`, `delta_prob`, `effect_ok`.
  - `VersionStore` : sauvegarde versionnee + rollback verifie au bit (sha256 de l'etat).

## Travail attendu de l'agent B

1. Comparer a budget egal `distill_text` contre un enseignant fournisseur de logits
   (`distill_distribution`) sur les reponses predefinies, 3 graines minimum, deltas
   apparies avec SE, t, p, graines gagnantes.
2. Mesurer l'effet d'un like et d'un dislike sur la probabilite de la reponse
   (avant/apres), et l'effet d'une correction ; verifier qu'un dislike sans correction
   ne cree pas de derive (retenue sur le banc fige).
3. Mesurer temps, pic RSS, nombre de parametres.
4. Ne pas toucher a `src/verification.py` (agent C).

## Interdits

- Pas de simulation ; aucun chiffre sans commande executee.
- Un seul entrainement lourd a la fois ; garde 5,80 Go ; 1 thread.
