# Brief agent D — verification independante a l'aveugle

Branche : `freebuff/axone-boucle-verif` (a creer depuis `freebuff/axone-boucle`).
Dossier : `agents/axone-boucle-verif/`. Statut : pas encore lance ; aucun resultat a verifier.

## Objectif

Relire, reexecuter et redire les chiffres ; chercher les fuites, les triches et ce
qui casse. Ne rien arranger.

## Points a controler

1. **Banque etanche** : recompter 305 lecons, verifier le split, refaire le controle
   8-grammes independamment, verifier le sha256.
2. **Portes a zero** : logits identiques au bit a la reference v6 avec les couches de
   liaison (delta = 0.0) ; puis gradient non nul dans les couches apres un pas.
3. **Like / dislike** : verifier que la probabilite de la reponse change vraiment
   (avant/apres), pas seulement un compteur ; verifier le signe (like monte, dislike baisse).
4. **Correction humaine** : probabilite de la bonne reponse en hausse, de la mauvaise
   en baisse ; journal complet ; rollback identique au bit.
5. **Distillation** : budget egal entre texte et distribution ; verifier que la variante
   distribution n'est pas simulee sans logits enseignant.
6. **Verification** : le raffinage n'est jamais appele quand la reponse est jugee correcte ;
   fausses alarmes et erreurs detectees recalculees depuis les journaux.
7. **Chiffres** : redire toutes les valeurs depuis `axone-boucle-work/runs/*/journal.jsonl`,
   pas depuis le RAPPORT. Signaler tout ecart.

## Interdits

- Ne pas modifier le code des agents A/B/C.
- Pas de poids, corpus brut ni `__pycache__` dans le commit.
- Un seul calcul lourd a la fois.
