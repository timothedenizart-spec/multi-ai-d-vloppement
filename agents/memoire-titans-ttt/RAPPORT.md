# Mémoire Titans + TTT — rapport consolidé

Prototype P.U.L.S.E. « pulse-essaim » : un petit LM français (GRU, 147 450 paramètres,
vocabulaire BPE 378 tokens, 5 livres Gutenberg) auquel on ajoute une mémoire Titans
(état M 32×32, clés normalisées, η appris, μ = 0,9) et/ou un adaptateur Test-Time
Training (poids rapides de rang 16, 2 pas SGD par bloc de 32 tokens).

Tous les chiffres viennent de commandes exécutées sur CPU (PyTorch 2.15.0+cpu, 4 cœurs).
Aucune nouvelle expérience n'a été lancée pour ce dépôt. Les critères de verdict ont été
écrits avant les runs (`rapports/PROTOCOLE.md`). Graines : 1337, 2025, 4242.

## Verdict global : PARTIEL

La mémoire Titans réussit le rappel à long terme et améliore légèrement la perte de
langue, mais le gain de rappel long sur texte naturel reste sous le seuil fixé d'avance.
Le TTT et l'EWC sont rejetés. La configuration finale retenue est **Titans momentum +
rejeu simple 10 %**.

## Pièce 1 — familles a, b, c (graine 1337, 14/14 tests)

- **a) Rappel associatif** (8 paires, 1200 pas) : exactitude à d = 1000 : socle 0,320,
  titans-momentum **0,996** (+67,6 pts), titans sans momentum 0,910, porte d'oubli apprise
  0,465, TTT 0,010, les deux 0,340. Seuil +25 pts atteint → **réussie**.
- **b) Langue** (600 pas) : bpc validation : socle 2,2952, titans **2,2368** (−0,058),
  TTT 2,3333 (+0,038), les deux 2,2837. Rappel 50–120 : socle 0,6482, titans 0,6598
  (+1,16 pt, seuil +3 non atteint) ; TTT 0,6427. → **échec partiel**.
- **c) Rétention** (A langue 250 pas → B associatif 250 pas) : chutes de bpc sur A :
  socle 5,1620, titans 5,4422, TTT 3,8692, les deux 4,4459. → **réussie**, mais oubli
  massif partout.
- **Coût** : 25,2 / 84,6 (×3,4) / 42,4 (×1,7) / 100,2 (×4,0) ms par pas ; RSS 350 / 386 /
  356 / 392 Mo.

## Pièce 2 — 3 graines, remèdes, interférence (21/21 tests)

- **Gain Titans sur 3 graines** : bpc validation 2,2865 ± 0,0123 (socle) contre
  2,2490 ± 0,0125 (titans), gain apparié −0,0375 ± 0,0245 ; exactitude d = 1000
  0,3425 ± 0,0303 contre 0,9701 ± 0,0325, gain +0,6276 ± 0,0417.
- **Remèdes** (critère : chute réduite d'au moins 50 % sans perdre plus de 0,10 bit/token
  sur B) :
  - rejeu 10 % : chute 0,1108 (−97,9 %), bits B 4,8619 → **RETENU** ;
  - EWC λ = 1e5 : chute 1,5267 (−70,4 %), bits B 5,4866 (+0,666) → rejeté ;
  - Titans + rejeu 10 % : chute 0,2111, bits B 3,9688 → **RETENU**.
- **Interférence Titans + TTT** : les deux 0,340 à d = 1000, les deux avec correction
  (lecture découplée) 0,018 → **combinaison abandonnée**.

## Pièce 3 — rejeu sur 3 graines, taux, 3 tâches (25/25 tests)

- **Rejeu 10 % sur 3 graines** : chute sur A 0,1075 ± 0,0037 (socle 5,1476 ± 0,0511),
  gain −5,0400 ± 0,0528 ; bits B +0,1156 ± 0,1241 (non distinguable de zéro).
  Titans + rejeu : chute 0,2116 ± 0,0029, bits B 3,8512 ± 0,1132.
- **Balayage du taux** (5 / 10 / 25 %) : chutes 0,3025 / 0,2111 / 0,2699 → plateau ;
  10 % retenu, 25 % à éviter.
- **Suite A → B → C** (C = comptage mod 10) : A protégée à 96 % (rejeu) et 91 % (Titans) ;
  B tombe de 0,141 à 0,065 (rejeu) et de 0,228 à 0,112 (Titans) ; socle 0,000 ;
  C ≈ 0,45 dans tous les bras.

## Pièce 4 — quota de rejeu fixe par tâche (28/28 tests)

3 bras × 3 graines, suite A → B → C. Exactitude finale de B : rejeu10 0,0651 ± 0,0229,
quota 0,0794 ± 0,0176, quota_titans 0,1159 ± 0,0254. Bits B finaux : 6,3045 / 6,1328 /
6,2073. C ≈ 0,448 / 0,464 / 0,448. Tampon : 24,2 ko après A, ~327 ko après B.
Cycle complet : 23,6 / 23,9 / 74,9 s. **Quota non retenu** : ratio d'exactitude de B
×1,22 et ×1,035 pour un seuil de 1,5 ; gain ≈ écart entre graines.

## Fiche finale

| brique | réglage retenu | gain mesuré | prix mesuré |
|---|---|---|---|
| Titans | d_k = d_v = 32, η appris, μ = 0,9, sans porte d'oubli | rappel d = 1000 : 0,970 contre 0,343 (+62,8 pts) ; langue −0,038 ± 0,025 bpc | +16 385 paramètres (+11 %) ; 84,6 ms/pas contre 25,2 (×3,4) ; +35 Mo RSS |
| Rejeu simple | tampon par tâche, 48 fenêtres de 129 tokens (24,2 ko), 10 % du lot | oubli A : 5,16 → 0,11 bpc (2 tâches), 3,21 → 0,13 bpc (3 tâches) | ×1,6 en temps, aucun paramètre |
| Quota par tâche | non retenu | exactitude B ×1,22 (seuil 1,5) | — |
| TTT (seul ou combiné) | non retenu | +0,038 bpc ; 0,018 à d = 1000 | — |
| EWC | non retenu | −70 % d'oubli mais B +0,67 bit/token | — |

**Configuration finale : Titans momentum + rejeu simple 10 %** — 163 835 paramètres,
cycle complet ×3,9 (54 s contre 14 s, 250 + 250 pas), 326 ko de tampon pour deux tâches.

## Limites connues

- La première tâche est protégée, mais une tâche intermédiaire perd encore environ la
  moitié de son exactitude quand une nouvelle tâche arrive (0,141 → 0,065).
- Le quota testé (3 séquences) et l'EWC ne corrigent pas ce point.
- Pistes non testées : quota plus grand (6 ou 9 séquences), pondération par token,
  tête par tâche avec routeur, modèle gelé par compétence.
- Une seule graine pour la rétention et le balayage du taux ; tâches à 250 pas,
  aucune convergée ; pas de GPU ni d'échelle (> 170 k paramètres non testé).

## Contenu du paquet

- `agents/memoire-titans-ttt/code/` : `pulse/` (modèle, mémoire Titans, TTT, remèdes,
  tâches), `bench/` (harnais de mesure), `tests/` (28 tests), `scripts/`.
- `agents/memoire-titans-ttt/mesures/` : 11 CSV de résultats, `bpe.json`, 10 logs de runs.
- `agents/memoire-titans-ttt/rapports/` : PROTOCOLE, RESULTATS, TITANS, PIECE2, PIECE3,
  PIECE4, README.
- `agents/memoire-titans-ttt/RAPPORT.md` : ce fichier.
