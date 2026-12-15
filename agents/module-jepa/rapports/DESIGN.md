# P.U.L.S.E. — module JEPA + petit LM français : conception et harnais

Document d'architecture. Les chiffres sont dans `docs/REPORT.md` et dans `results/`.
Rien ici n'est mesuré : ce sont les choix, les raisons et les limites.

## 1. Arborescence

```
src/pulse/tokenizer.py   BPE par octets (Python pur, prétokénisation qui garde les espaces)
src/pulse/data.py        nettoyage Gutenberg, découpage contigu train/val/test, lots
src/pulse/model.py       petit LM causal (pre-LN, embeddings liés, têtes multiples)
src/pulse/jepa.py        encodeur contexte, encodeur cible EMA, prédicteur, perte VICReg
src/pulse/metrics.py     bpc, rang effectif, variance/dimensions mortes, cosinus de visée
src/pulse/probe.py       étiqueteur POS à règles + sonde linéaire gelée
src/pulse/train.py       une expérience = (bras, graine) ; renvoie les lignes CSV
scripts/fetch_corpus.py  télécharge des livres français du domaine public
scripts/prepare.py       tokenizer + tenseurs de tokens, une seule fois pour tous les bras
scripts/suite.py         plan de runs séquentiel, plafond de temps, CSV en ajout
scripts/summarize.py     tableaux + application mécanique des critères pré-enregistrés
tests/test_jepa.py       11 tests unitaires
```

## 2. Le module JEPA (état après le deuxième passage)

Le deuxième passage (voir `docs/REPORT_PASS2.md`) a changé quatre choses, toutes actives
par défaut :

1. charnière de variance visant un écart-type de 1 par dimension, sur les latents prédits
   **et** sur le latent de contexte, avec décorrélation entre dimensions ;
2. blanchiment périodique : moyenne et racine carrée inverse de la covariance des latents
   cibles, recalculées tous les 250 pas et appliquées aux deux côtés avant la perte cosinus ;
3. prédicteur plus profond que l'encodeur (3 couches, largeur 4·d) et arrêt de gradient sur
   la cible (déjà en place) ;
4. équilibrage des gradients : pour `aux_sh`, le gradient de la perte latente ne peut pas
   dépasser la moitié de la norme du gradient de langue (`aux_grad_ratio = 0.5`), sinon la
   perte auxiliaire noie la langue (mesuré : 2,93 bpc au lieu de 2,19).

La visée est apprise sur trois horizons (1, 4 et 8 segments de 8 tokens).

### Architecture d'origine (premier passage)


Trois pièces, et une seule perte : celle de l'espace latent.

- **Encodeur de contexte** : petit transformer bidirectionnel sur les tokens de contexte
  `idx[:, :s]` (s = 96), dimension latente 48, 1 couche. Sortie moyennée sur le temps.
- **Encodeur cible** : copie de l'encodeur contexte, mise à jour par **moyenne mobile
  exponentielle** (m = 0,996) après chaque pas d'optimisation. Paramètres
  `requires_grad=False` : aucun gradient ne passe (test unitaire dédié).
  Il encode le segment futur `idx[:, s:]` (32 tokens) et donne `z_target`.
- **Prédicteur** : MLP 48 → 96 → 48 avec une requête « futur » apprise, plus LayerNorm.
  Il ne voit que `z_pool` (latent du contexte) et produit `z_hat`.

Perte : `1 - cos(z_hat, z_target)` + 1,0 · `variance_loss(z_hat)` + 0,04 · `covariance_loss(z_hat)`.
Variance et covariance sont de style VICReg (charnière sur l'écart-type, pénalité sur les
termes hors diagonale de la covariance). Aucun token n'est jamais prédit par ce module :
la perte n'a pas de dimension vocabulaire.

**Anti-effondrement mesuré, pas supposé** : à chaque instantané on calcule le rang effectif
(entropie du spectre singulier), la variance par dimension, l'écart-type minimum et la part
de dimensions mortes, sur les latents de l'encodeur cible et du prédicteur.

## 3. Coopération avec le réseau principal

- **`aux` (perte auxiliaire découplée)** : `L = L_lm + λ · L_jepa`, λ = 0,5. Le module
  JEPA a son propre encodeur et sa propre table d'embeddings : il ne partage aucun
  paramètre avec le LM, donc son gradient n'atteint pas le LM. Mesuré : résultat
  identique à `base` au chiffre près. Gardé comme témoin de ce découplage.
- **`aux_sh` (perte auxiliaire branchée)** : même perte, mais l'encodeur JEPA lit les
  états cachés du LM (projection 88 → 48). Le gradient de la perte latente remonte donc
  dans le LM. C'est le seul bras où la perte auxiliaire peut changer la langue.
- **`inject` (injection)** : `proj(z_hat)` (linéaire 48 → 88) est **ajouté** aux embeddings
  d'entrée du LM aux positions ≥ s, et seulement là. `z_hat` ne dépend que des tokens
  `< s` : à l'inférence, ces tokens sont dans le passé du modèle, donc il n'y a pas de
  fuite du futur. Deux tests le vérifient (le prédicteur est invariant aux changements du
  futur ; l'injection ne modifie pas les positions `< s`). L'encodeur cible, lui, encode
  le futur, mais il est hors du graphe et ne sert que de cible.
- **Témoin sans JEPA** : `base`. **Témoin apparié en paramètres** : `base_wide`
  (`d_model` élargi) pour que le budget de paramètres soit comparable à `aux`.

## 4. Socle de comparaison

Même tokenizer (BPE 512, appris sur le train), mêmes fenêtres d'évaluation fixes
(graine 12345 / 999), mêmes pas, même ordre de données (graine par bras identique),
mêmes hyperparamètres. Le seul changement entre bras est le module JEPA et son mode
de coopération.

LM : 2 couches, 4 têtes, `d_model` 88 (112 pour `base_wide`), contexte 128, `mlp` ×2,
embeddings liés. AdamW, lr 3e-3, warmup 100, cosinus, clip 1,0, lot 16, 4000 pas.

## 5. Métriques

- **bpc** = (perte moyenne nats/token ÷ ln 2) ÷ (caractères par token du split).
  Les caractères par token sont mesurés sur le split (1,579 en val, 1,586 en test).
- **Sonde linéaire gelée** : features = état caché du LM à la fin de chaque mot,
  standardisées, classifieur linéaire 300 pas d'Adam, découpage chronologique 70/30,
  étiquettes POS par règles (DET, PREP, PRON, VERB, OTHER). Bruit des étiquettes documenté ;
  l'étiqueteur est le même pour tous les bras, et la classe majoritaire est rapportée.
- **Prédiction de visée** : cos(`z_hat`, `z_target`) contre cos(latent de contexte, `z_target`)
  — la copie naïve du présent est le vrai adversaire.

## 6. Tests unitaires (12)

1. aller-retour du tokenizer, 2. formes du LM, 3. causalité du LM (aucune fuite du futur),
4. encodeur cible sans gradient + EMA = m·cible + (1−m)·contexte, 5. prédicteur invariant au
futur, 6. signal présent dans la cible (test miroir du 5), 7. encodeur contexte aveugle au
futur, 8. injection limitée aux positions ≥ s, 9. termes VICReg + détection d'effondrement,
10. arithmétique du bpc, 11. budget de paramètres et gradient qui circule pour tous les bras
(y compris que la cible n'a jamais de `.grad`), 12. pour `aux_sh`, la perte latente
atteint bien les paramètres du LM et jamais l'encodeur cible.

## 7. Limites assumées

- Un corpus, une taille de modèle, deux graines, CPU : les écarts de bpc de l'ordre de
  0,05 sont proches du bruit d'échantillonnage ; les deux graines et le témoin apparié
  sont là pour ça, pas pour faire une preuve statistique.
- Étiquettes POS par règles : la sonde mesure la décodabilité linéaire d'une tâche
  bruitée, pas la compétence grammaticale réelle.
- `inject` ajoute un résumé du passé : le gain éventuel peut venir du résumé, pas de la
  prédiction. Le cosinus de visée et l'ablation λ aident à distinguer les deux.
- Pas de comparaison possible avec les chiffres du projet P.U.L.S.E. : le dépôt est vide ici.
