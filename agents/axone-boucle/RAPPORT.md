# Boucle AXONE — P.U.L.S.E. <-> AXONE, like/dislike, distillation, verification, correction

Date : 18 decembre 2026. Branche : `freebuff/axone-boucle` (creee depuis
`origin/freebuff/axone-couche`, commit `ce25a71`). Dossier : `agents/axone-boucle/`.

**Aucun entrainement lourd n'a ete lance et aucun chiffre n'est encore mesure.**
Ce rapport decrit le code ecrit, les tests unitaires (jouets, calcul leger) et ce qui
reste a mesurer. Le plan (`etape-apres-sg-jepa-axone.md`) prevoit 4 agents A–D.

## 1. Ce qui est code

| fichier | role |
|---|---|
| `src/predifinies.py` | reponses predefinies AXONE extraites de `axone_ref/corpus.ts` (72 experts, 305 lecons), split etanche train/test, controle 8-grammes, sha256 |
| `src/couches.py` | couches de liaison P.U.L.S.E. <-> AXONE : adaptateur de latents 256-D -> 48-D, injecteur de retour like/dislike/correction, routeur d'experts par cosinus sur les 72 centroides, enveloppe `PulseAxoneBoucle` (pont v6 + portes a zero) |
| `src/feedback.py` | like (renforce), dislike (penalise), correction (entraine sur la bonne reponse) ; mesure avant/apres de la probabilite ; `VersionStore` avec rollback verifie au bit |
| `src/distillation.py` | distillation sur reponse texte et sur distribution (KL), budget egal ; variante distribution refusee sans logits enseignant |
| `src/verification.py` | couche de verification (reponse attendue, second passage, confiance), raffinage seulement si erreur, taux de fausses alarmes et d'erreurs detectees |
| `src/boucle.py` | boucle complete : question -> reponse -> verification -> (raffinage si erreur) -> like/dislike -> correction -> entrainement -> nouvelle version -> remesure sur banc fige ; journal JSONL |
| `src/run_axone_boucle.py` | point d'entree avec preflight bloquant (banque etanche, poids v6, aucun autre entrainement lourd) |
| `src/common.py`, `src/model_v6.py`, `src/axone_hash.py` | chemins, chargement des poids v6 (d), evaluation des bancs, hachage AXONE (copie exacte) |
| `vendor/socle_e1/pulse/` | socle P.U.L.S.E. copie de `freebuff/axone-couche` |
| `tests/test_axone_boucle.py` | 8 tests unitaires sans reseau, calcul leger (socle jouet 605k params) |
| `briefs/agent_A_brief.md` ... `agent_D_brief.md` | briefs des agents A (branchement), B (distillation + like/dislike), C (verification + correction), D (verification independante) |

## 2. Points de conception et limites honnetes

- **Portes a zero** : adaptateur de latents et injecteur de retour ont une porte
  vectorielle initialisee a 0. Verifie par test : logits identiques au bit avec ou sans
  signal/retour. Apres un pas, le gradient atteint les deux portes et elles bougent.
- **Reponses predefinies** : la banque vient de `corpus.ts` (le code AXONE dit lui-meme
  que ce sont des documents d'entrainement, pas des reponses parfaites). Elle est petite
  (305 lecons ecrites a la main). Le split separe les lecons de base (entrainement) des
  lecons supplementaires (test), et deplace en entrainement toute lecon de test qui
  partage un 8-gramme avec l'entrainement.
- **Distillation sur distribution** : AXONE fournit du texte en vocabulaire mots (1723),
  pas des logits alignes sur le vocabulaire BPE 1024 de P.U.L.S.E. La variante
  `distribution` exige un fournisseur de logits enseignant ; sans lui, elle retourne
  `available: false` avec la raison. Aucune simulation.
- **Like / dislike** : ce sont de vrais pas de gradient (like = descente sur la CE de la
  reponse approuvee, dislike = montee sur celle de la reponse rejetee). L'effet
  `delta_prob` est mesure avant/apres.
- **Correction humaine** : entrainement sur (question, bonne reponse), version sauvegardee,
  rollback possible au bit.
- **Verification** : sans signal (pas de reponse attendue, pas de second passage, pas de
  confiance), la verification ne conclut pas et ne raffine pas.

## 3. Tests executes

`python tests/test_axone_boucle.py` -> `mesures/tests.json` : **10/10 OK**
(banque etanche, routeur, portes a zero bit-exactes, portes entrainables, like/dislike/
correction + versions + rollback, distillation texte et distribution, verification,
boucle complete, chargement des vrais poids v6 graine 0, normalisation du texte et
encodage reel de phrases avec majuscules et accents).

Corrections apres la verification independante (`freebuff/axone-boucle-verif`) :
- `common.load_boucle_model` charge en `strict=False` et n'accepte que les cles manquantes
  de liaison (`latent.*`, `feedback.*`), qui restent a zero ;
- `common.sanitize_for_socle` (accents retires par NFD, minuscules, œ/æ -> oe/ae,
  caracteres hors alphabet remplaces) est applique avant tout encodage (`encode_socle`).
Verdict apres correction : reussi (10/10 controles de l'agent D).

## 4. Reste a faire (agents)

- Agent A : executer la banque, valider le routage et le cout des couches sur le vrai modele.
- Agent B : mesures a budget egal texte vs distribution (3 graines), effet like/dislike,
  retention.
- Agent C : mesures de detection d'erreur, fausses alarmes, gain apres raffinage,
  correction humaine versionnee.
- Agent D : verification independante a l'aveugle sur `freebuff/axone-boucle-verif`.
- Push : branche poussee sur GitHub (sans poids ni `__pycache__`).

## 5. Commandes

```bash
cd agents/axone-boucle
python src/predifinies.py                 # construit la banque etanche (aucun gradient)
python tests/test_axone_boucle.py         # 8 tests unitaires, calcul leger
python src/run_axone_boucle.py --seed 0 --limit 5   # boucle reelle (calcul lourd, a lancer seul)
```
