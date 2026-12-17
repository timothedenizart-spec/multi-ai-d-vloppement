# Choix de la piste — multi-jetons (MTP) + décodage spéculatif auto-vérifié

## Piste (5 lignes)

1. J'attaque le **décodage** : le socle P.U.L.S.E. décode aujourd'hui un jeton par passe complète (recalcul des 128 positions, boucle récurrente DeltaNet O(L) à chaque jeton, ~7–20 jetons/s mesurés sur CPU).
2. J'entraîne le socle avec un **objectif multi-jetons** (MTP, style DeepSeek-V3 / EAGLE) : une petite tête récurrente partagée prédit les 3 jetons suivants à partir de l'état caché `h_t` et du jeton précédent (embeddings, norm et tête de sortie du socle partagés et gelés pendant la phase tête).
3. Au décodage, la tête **propose** jusqu'à 4 jetons (le 1er par le socle, 3 par la tête) et le socle les **vérifie en une seule passe** (longueur L+4) ; seuls les jetons acceptés sont émis, le premier désaccord est corrigé par le socle.
4. Ce n'est pas un pont ajouté aux logits : la distribution décodée est **exactement** celle du socle (décodage glouton identique jeton à jeton, vérifié), et la tête ne sert qu'à proposer ; elle est inutilisée dans le calcul de la bpc.
5. À budget égal (ordre B : 600 pas conjoints + 800 pas tête seule, mêmes graines, lots, lr socle 1,5e-3 / tête 3e-3), je mesure la bpc (val_full, test40, test élargi, test externe), l'exactitude top-1, les jetons/s et le pic RSS contre le contrôle socle seul et la référence v6 retenue (MLP dense 384 seul).

## Pré-chiffrage (mesuré avant code, base_s0, 1 thread, PC chargé)

| grandeur | valeur mesurée / calculée |
|---|---|
| socle P.U.L.S.E. | 605 538 paramètres, 2,45 Mo (state_dict) |
| tête MTP | 14 448 paramètres (+2,39 %) : `LayerNorm(96)` 192 + `Linear(96→96)` 9 312 + `Linear(96→48)` 4 656 + `Embedding(3×96)` 288 ; réutilise `emb`, `norm`, `head` du socle (gelés en phase gelée) |
| total bras MTP | 619 986 paramètres ; référence v6 (d_mlp384) : 642 978 p ; contrôle : 605 538 p |
| RAM processus | RSS 0,44 Gio, pic 0,49 Gio sur un pas d'entraînement + passes de décodage ; garde 5,80 Gio inchangée |
| coût d'un pas d'entraînement | 0,70–1,00 s (lot 8 × 128, 1 thread, charge machine actuelle) |
| passe de décodage | L=32 : 0,050 s (20,1 jetons/s) ; L=96 : 0,142 s (7,0 j/s) ; L=128 : 0,105 s (9,5 j/s) |
| vérification L+4 | ≈ même ordre que L (0,10–0,15 s) ; si 2–4 jetons acceptés par passe, gain attendu ≈ ×2–3 jetons/s |
| temps entraînement par graine | ctrl 600 pas ≈ 7 min ; ref 1 400 pas ≈ 14–16 min ; mtp 1 400 pas ≈ 14–17 min (3 graines, 3 processus max, 1 thread chacun) |
| temps décodage banc | 8 prompts × 48 jetons = 384 jetons par bras et par graine (banc final), temps mural et temps CPU ; ~35–60 s par bras glouton, ~15–25 s en spéculatif |
| données / budget | base_s0..2 (2 800 pas, copiés de `assemblage-v7/work/base`, même `e10_tok.pt`), batchs 3601..4200 (conjoint) puis 2801..3600 (gelé), lr socle 1,5e-3, tête 3e-3, λ_MTP = 0,3 (poids initial DeepSeek-V3), AdamW wd 0,01, clip 1,0 |
