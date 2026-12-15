# P.U.L.S.E. — Pré-enregistrement des critères (écrit AVANT le premier run)

Date de rédaction : 2026-12-14, avant tout entraînement.
Aucun chiffre de résultat n'est présent dans ce document : il ne contient que des seuils et des procédures.

## 0. Question

Un module qui prédit dans l'espace des représentations (JEPA) apporte-t-il de la
compréhension à un petit modèle de langue français, et à quel prix de calcul ?

## 1. Bras comparés (graines 0 et 1)

| nom | description |
|---|---|
| `base` | petit LM causal seul (BPE), budget de pas P, paramètres N0 |
| `base_wide` | témoin apparié en paramètres : même architecture, `d_model` élargi pour approcher le total de `aux`, sans JEPA |
| `aux` | `base` + perte JEPA en parallèle : `L = L_lm + λ · L_jepa`, λ = 0.5 |
| `inject` | `aux` + injection : `proj(z_hat)` (prédiction latente du futur, calculée **uniquement** sur les tokens de contexte) est ajoutée aux embeddings d'entrée aux positions ≥ s, avec s = 96 sur 128 |

Balayage du coefficient (aux seul, graine 0) : λ ∈ {0.1, 1.0, 2.0}.

## 2. Données et budget

- Corpus : textes français du domaine public (Project Gutenberg), découpés en
  train / val / test contigus (85 / 7.5 / 7.5 %).
- Tokenizer : BPE par octets, vocabulaire 512, appris sur un échantillon du train.
- Contexte 128, lot 16, AdamW, 4 threads, CPU uniquement (PyTorch CPU).
- Budget de pas identique pour tous les bras principaux (valeur notée dans `docs/REPORT.md`
  après le calibrage de durée ; objectif ≤ 20 min par run).

## 3. Mesure (a) — Langue

- Métrique : **bits par caractère** (bpc) sur validation et sur test.
  `bpc = (perte moyenne par token en nats / ln 2) / (caractères par token du split)`.
- Gain à retenir contre `base` : **≥ 0.05 bpc de mieux** (plus bas = mieux) sur test,
  avec la même conclusion sur validation.
- Garde-fous : gain identique ou meilleur contre `base_wide` (paramètres appariés) ;
  gain reproduit sur les deux graines (moyenne), écart-type rapporté.

## 4. Mesure (b) — Qualité des représentations

- **Sonde linéaire gelée** (régression logistique à 1 couche, 300 pas d'Adam,
  features standardisées) sur les états cachés gelés du LM, tâche : classe
  grammaticale d'un mot (DET, PREP, PRON, VERB, OTHER), étiquettes produites par
  un étiqueteur à règles (bruit documenté, même étiqueteur pour tous les bras).
  Rapporté : précision de sonde, précision de la classe majoritaire, support par classe.
- **Prédiction de visée** (bras JEPA) : cosinus moyen entre `z_hat` et la cible
  `z_target` (encodeur cible, sans gradient). Adversaire : **copie naïve** =
  cosinus entre le latent de contexte (moyenne poolée) et `z_target`.
  Critère : la prédiction doit battre la copie naïve de **≥ 0.05 en cosinus**
  (absolu) sur les deux graines.
- La sonde n'est un argument que si le bpc ne se dégrade pas de plus de 0.05.

## 5. Mesure (c) — Effondrement et stabilité

Mesuré sur un lot fixe de 256 fenêtres de validation, aux pas {0, P/4, P/2, P} :
- rang effectif (entropie du spectre singulier des latents),
- variance moyenne et écart-type minimal par dimension,
- part de dimensions mortes (écart-type < 1e-3 sur le lot).

Seuils :
- **effondrement** si rang effectif < 25 % de la dimension latente (48) ou part de
  dimensions mortes > 50 % ;
- un gain de bpc ne compte **pas** si l'effondrement est atteint au pas final ;
- stabilité : pas de divergence (perte finie, pas de NaN) sur tous les bras.

## 6. Coût

Rapporté par bras : paramètres LM, paramètres JEPA, total, secondes par pas,
secondes totales du run, mémoire vive maximale (RSS), et le surcoût relatif
de `aux` / `inject` contre `base`.

## 7. Verdict (règle écrite d'avance)

- **réussi** : (a) gain ≥ 0.05 bpc test vs `base` **et** vs `base_wide`, sur les deux
  graines ; (b) prédiction > copie naïve de ≥ 0.05 en cosinus ; (c) pas d'effondrement ;
  coût mesuré et rapporté.
- **partiel** : un des trois points (a)/(b)/(c) manque, ou le gain n'apparaît que sur
  un bras ou une graine.
- **échoue** : pas de gain de bpc qui survit aux garde-fous, ou effondrement, ou
  impossibilité de mesurer.

## 8. Ce qui ne sera pas mesuré

Pas de comparaison avec les chiffres du projet P.U.L.S.E. (aucun code commité ici).
Une seule taille de modèle, un seul corpus, deux graines, CPU seulement : pas de
conclusion sur le passage à l'échelle ni sur des tâches de compréhension au-delà du bpc
et de la sonde POS.
