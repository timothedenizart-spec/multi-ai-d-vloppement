# Piste `softcap` — Plafonnement doux des logits (logit softcap)

**Verdict : non mesurée.**

## 1. Idée

Ecraser la queue des logits finaux par une tangente hyperbolique : les grands logits sont compresses, les petits restent quasi lineaires. C'est un terme ajoute sur le chemin de sortie du modele (apres la tete et le terme auxiliaire CTM), sans aucun parametre. Sur un domaine hors distribution comme Wikipedia, cela borne la sur-confiance et peut ameliorer la calibration et le bpc.

## 2. Formule

```
Base:  logits = head(norm(h)) + aux_scale * ctm_logits
softcap: logits' = 10 * tanh(logits / 10)
Cap choisi = 10 apres mesure des logits du controle base384 s0 sur wiki_ext : ecart-type ~2,7, plage [-12,4 ; 13,8] ; un cap de 15 ne touchait presque rien, 10 agit sur la queue haute (logits > 10).
```

## 3. Coût (chiffré d'avance)

params pont 37 440 (0) ; total 642 978 (0) ; cout en operations : par jeton, 1024 divisions + 1024 tanh + 1024 multiplications sur le vocabulaire = ~2 048 operations elementaires, soit ~+0,32 % en equivalent MACs (total ~636 867,5). Cout << +10 %.

- Code : `src/mesurer.py (bras softcap, SOFTCAP = 10.0)` (bras implémenté dans le script).

## 4. Prédiction (écrite avant les résultats)

Effet tres petit. Possible leger gain sur un domaine hors distribution (logits trop confiants), sinon nul. Attendu |delta| < 0,001 bpc.

## 5. Résultat

**Piste non mesurée.** Le bras est implémenté dans `src/mesurer.py`, mais les 6 graines n'ont pas été lancées avant la fin du temps machine disponible (machine saturée par d'autres tâches : un run de 400 pas est passé de ~150 s CPU à 17–21 min en temps mural sous contention). Aucun chiffre n'est inventé ; aucun tableau de graines n'est fourni. Pour la lancer : `python src/mesurer.py --arms softcap --workers 4`.

Verdict retenu : **non mesurée**.
