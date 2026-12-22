# Piste `scalargate` — Porte de sortie scalaire au lieu du vecteur de 48 portes

**Verdict : non mesurée.**

## 1. Idée

Le controle a une porte statique apprise de 48 valeurs (une par canal) initialisee a 0,1. On la remplace par une seule porte scalaire apprise, initialisee a 0,1, partagee par tous les canaux. Cela teste si la granularite par canal de la porte sert a quelque chose.

## 2. Formule

```
Base:  sortie = g (vecteur 48, init 0,1) * delta
Variante: sortie = g (scalaire, init 0,1) * delta
```

## 3. Coût (chiffré d'avance)

params pont 37 393 (-47 p, -0,13 %) ; total 642 931 (-0,0073 %) ; MACs/jeton total 634 819,5 -> ~634 772,5 (-47 multiplications, -0,0074 %). Cout << +10 %.

- Code : `src/mesurer.py (bras scalargate)` (bras implémenté dans le script).

## 4. Prédiction (écrite avant les résultats)

Neutre a tres legerement moins bon : la porte vectorielle donne plus de liberte par canal mais la porte scalaire suffit peut-etre. Attendu |delta| < 0,001 bpc.

## 5. Résultat

**Piste non mesurée.** Le bras est implémenté dans `src/mesurer.py`, mais les 6 graines n'ont pas été lancées avant la fin du temps machine disponible (machine saturée par d'autres tâches : un run de 400 pas est passé de ~150 s CPU à 17–21 min en temps mural sous contention). Aucun chiffre n'est inventé ; aucun tableau de graines n'est fourni. Pour la lancer : `python src/mesurer.py --arms scalargate --workers 4`.

Verdict retenu : **non mesurée**.
