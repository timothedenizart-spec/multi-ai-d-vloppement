# Brief agent C — verification independante a l'aveugle

Branche dediee demandee par le plan : `freebuff/wiki-verif` (a creer depuis `freebuff/wiki-couches`).
Dossier : `agents/wiki-verif/`.
Statut : pas encore lance. Aucun resultat a verifier pour l'instant.

## Objectif

Relire et reexecuter le travail de `agents/wiki-couches/` et dire ce qui casse, sans
arranger les chiffres.

## Points a controler

1. **Le modele choisit vraiment** : la page selectionnee vient de `rank_and_select` sur les
   resultats de la recherche, sans liste figee. Verifier le journal (`ranking`, `selected`).
2. **5 pages differentes** : exactement 5 titres distincts (cas normal), pas de page deja vue ;
   verifier aussi le comportement quand Wikipedia renvoie moins de 5 resultats ou rien.
3. **Apprentissage reel** : perte sur chaque page avant/apres les 200 epoques ; gradient non nul ;
   etat sauvegarde modifie.
4. **Reponse issue de l'appris** : comparer la generation avant/apres la boucle ; chercher une
   fuite (texte de la page recopie dans le prompt ? question contenant deja la reponse ?).
5. **Retention** : val_full, test40, test large, test externe avant/apres ; signaler tout oubli
   catastrophique ; verifier que le rollback restaure l'etat au bit.
6. **Cache Wikipedia** : URL, date et sha256 presents ; aucun texte de page entiere commite.
7. **Chiffres** : redire les chiffres depuis les JSON de `wiki-work/runs/`, pas depuis le rapport.
   Verifier temps, pics RSS, nombre de passages par page.

## Interdits

- Ne pas modifier le code des agents A/B : ecrire ses constats dans `RAPPORT.md` et des mesures
  dans `mesures/`.
- Pas de calcul lourd en parallele d'un autre ; pas de poids ni `__pycache__` dans le commit.
