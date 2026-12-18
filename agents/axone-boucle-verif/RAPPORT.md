# Verification independante de `axone-boucle` (agent D, a l'aveugle)

Date : 18 decembre 2026. Branche : `freebuff/axone-boucle-verif` (depuis
`freebuff/axone-boucle`, commit `2a44f68`). Dossier : `agents/axone-boucle-verif/`.
Aucun code teste n'a ete modifie. Script : `check_axone_boucle.py`, sortie :
`mesures/verif.json` (relance : `python check_axone_boucle.py`, calcul leger, 1 thread).

## Verdict : **PARTIEL**

- **10 controles sur 10 passes** sur le coeur du code (banque etanche, portes a zero,
  like/dislike, verification, rollback, distillation, gradient).
- **2 defauts reels confirmes** empechent le lancement reel tel quel :
  1. **Chargeur casse** : `common.load_boucle_model` appelle `load_state_dict(strict=True)`
     sur les poids v6, qui ne contiennent pas les cles `latent.*` et `feedback.*`.
     `run_axone_boucle.py` echouerait au chargement, avant tout pas.
     Correction attendue : `strict=False` en verifiant que seules ces 12 cles manquent.
  2. **Texte non nettoye** : le tokenizer du socle n'accepte que minuscules sans accents
     (alphabet 33 caracteres). `feedback.encode_qa` (utilise par feedback, distillation,
     boucle, run_axone_boucle) encode le texte brut. Exemple mesure : la question
     `Explique la conversation.` leve `ValueError: text contains symbols outside the
     alphabet: ['E']`. Les questions predefinies AXONE echoueraient au premier encodage.
     Correction attendue : normaliser (minuscules, sans accents, caracteres hors alphabet
     remplaces) avant l'encodage.
- Les tests unitaires du chantier (8/8) ne voyaient pas ces deux defauts : ils utilisent
  un tokenizer jouet et un modele construit sans charger les poids.

## 1. Banque predefinie — relecture independante

| controle | resultat |
|---|---|
| experts dans `corpus.ts` (recompte) | 72 |
| lecons supplementaires (recompte) | 17 |
| lecons attendues (72 × 4 + 17) | 305 |
| lecons dans la banque | 305 (289 train / 16 test) |
| questions uniques | oui |
| aucune lecon de base dans le test | oui |
| 8-grammes partages train/test (recalcule) | 0 |
| sha256 declare = sha256 reconstruit | `3fdb452f31894eb0…6b87`, identiques |
| split identique a la reconstruction | oui |

## 2. Tests unitaires reexecutes

`tests/test_axone_boucle.py` : code de sortie 0, 8/8 OK.

## 3. Portes a zero sur les vrais poids v6 (d), graine 0

Modele reconstruit avec mon propre chargeur (cles de liaison gardees a l'initialisation) :
- ecart max logits reference v6 vs `PulseAxoneBoucle` sans signal = **0,0** ;
- logits egaux au bit sans signal : oui ; avec signal 256-D + retour : oui ;
- normes des portes : `latent_gate_norm = 0.0`, `feedback_gate_norm = 0.0`.
- Apres un pas de gradient : portes non nulles (0,48 chacune), gradient non nul
  (`grad_latent` 0,0184 ; `grad_feedback` 0,0147).

## 4. Like / dislike / correction sur le vrai modele v6

| action | -log p avant | -log p apres | proba avant | proba apres | delta |
|---|---:|---:|---:|---:|---:|
| like (reponse approuvee) | 5,2428 | 4,0782 | 0,005285 | 0,016938 | +0,011653 |
| dislike (reponse rejetee) | 8,5051 | 11,3107 | 0,0002024 | 0,0000122 | -0,0001902 |
| correction (bonne reponse) | 5,2428 | 4,0782 | 0,005285 | 0,016938 | +0,011653 |

Un like augmente reellement la probabilite, un dislike la diminue, une correction
entraine sur la bonne reponse. Ce sont de vrais pas de gradient, pas un compteur.

## 5. Verification : raffine seulement si erreur

- Reponse correcte jugee correcte : `refined = false`, 0 appel au generateur de correction.
- Reponse fausse detectee : `has_error = true`, `refined = true`, 1 appel.
- Sans signal : `has_error = null` (aucune reecriture systematique).

## 6. Rollback

Etat initial hash `h0` = hash de la version 0 ; apres un like l'etat change ;
`rollback` restaure `h0` exactement (identiques au bit) ; retour a la version 1 exact.
Teste dans un dossier temporaire sur le vrai modele v6.

## 7. Distillation

- Texte : -log p de la reponse enseignant 5,7949 -> 3,1694 en 2 pas a lr 1e-3 ; la mesure
  avant egale ma mesure independante (ecart < 1e-9).
- Distribution sans logits enseignant : `available = false` avec la raison (AXONE ne
  fournit pas de logits alignes sur le BPE 1024). Aucune simulation.
- Distribution avec logits enseignant jouets : KL 4,3470 -> 3,5561 en 1 pas.

## 7 bis. Mise a jour apres correction (18 decembre, apres le signalement)

Les 2 defauts ont ete corriges dans `freebuff/axone-boucle` :
- `load_boucle_model` charge en `strict=False` et exige que les seules cles manquantes
  soient `latent.*` / `feedback.*` (sinon erreur explicite) ; test ajoute
  `test_chargement_vrai_v6` sur les poids reels `ref_v6_s0.pt` (logits finis, portes a zero).
- `common.sanitize_for_socle` (NFD + retrait des accents, minuscules, œ/æ -> oe/ae,
  caracteres hors alphabet remplaces) est applique avant tout encodage via `encode_socle`
  dans `feedback.encode_qa`, `boucle.generate_greedy`, `distillation.distill_answer` ;
  test ajoute `test_sanitize_et_encodage_reel` (`Explique la conversation.`, phrases accentuees).

Rejeu du script `check_axone_boucle.py` apres correction : **10/10 controles OK,
verdict = reussi** (`defaut_chargeur = false`, `chargeur_commun` : chargement commun OK,
`texte_non_nettoye` : encodage du texte brut OK). Tests du chantier : 10/10 OK.

## 8. Ce que je n'ai pas verifie

- Le run complet `run_axone_boucle.py` : il echoue au chargement (defaut 1) ; je ne l'ai
  pas corrige, comme demande.
- Comparaisons a budget egal sur 3 graines (agent B) : pas encore executees.
- Retention sur les bancs v6 apres like/dislike : pas encore mesuree.
- Aucun chiffre n'est recopie du RAPPORT du chantier : tout est remesure ou recalcule ici.
