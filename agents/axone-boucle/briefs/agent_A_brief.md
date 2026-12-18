# Brief agent A — branchement P.U.L.S.E. <-> AXONE

Branche : `freebuff/axone-boucle` — dossier `agents/axone-boucle/`.
Statut : code et tests unitaires ecrits ; aucun run lourd lance ; aucun chiffre mesure.

## Ce qu'il possede

- `src/predifinies.py` : extraction de la banque Q/R AXONE depuis
  `axone_ref/corpus.ts` (SEED_EXPERTS + EXTRA_LESSONS + lessonsFor reproduit ;
  72 experts, 305 lecons uniques). Split etanche : entrainement = 4 lecons de base
  par expert ; test = lecons supplementaires (uniques), moins celles qui partagent un
  8-gramme avec l'entrainement (deplacees en train). Controle independant des 8-grammes,
  sha256 de la banque. Sortie : `axone-boucle-work/predefinies_bank.json`.
- `src/couches.py` : couches de liaison (portes a zero exactement, delta logits = 0.0) :
  - `AxoneLatentAdapter` 256-D -> 48-D (MLP + LayerNorm + porte 48 a zero) ;
  - `FeedbackInjector` vecteur de retour -> 48-D (porte a zero) ;
  - `ExpertRouter` : routage par cosinus du signal AXONE 256-D sur les 72 centroides
    exportes (`assets/axone_spec.json`), journalise top-3 et score ;
  - `PulseAxoneBoucle` : socle P.U.L.S.E. + pont v6 (d) optionnel + injection dans
    l'etat cache avant CTM.
- `src/axone_hash.py` : port Python exact du hachage/encodeur AXONE (copie de axone-couche).

## Travail attendu de l'agent A

1. Executer `python src/predifinies.py` et verifier le compte (305), le split et la
   sortie du controle 8-grammes.
2. Verifier sur le vrai modele que les portes a zero donnent des logits identiques
   au bit a la reference v6 (test unitaire deja vert sur un socle non entraine).
3. Verifier que le routage `ExpertRouter` choisit des experts plausibles sur des
   questions AXONE reelles et journaliser les choix.
4. Mesurer le cout (temps, pic RSS) de l'injection des couches, sans entrainement lourd
   en parallele.

## Interdits

- Ne pas modifier le protocole de mesure ni inventer de chiffres.
- Pas de poids, pas de corpus brut, pas de `__pycache__` dans le commit.
- Un seul entrainement lourd a la fois sur le PC.
