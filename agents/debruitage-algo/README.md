# Débruitage signal — banc réutilisable et système prédictif en étapes

Voir `RAPPORT.md` pour le protocole, les chiffres et le verdict.

## Banc réutilisable

Depuis un autre chantier, ajouter ce dossier au `sys.path` puis :

```python
from bench.signaux import CONDITIONS, TAILLES, GRAINES_TEST, generer_jeu, generer_segment
from bench.metriques import snr_db, rmse, gain_snr_db

jeu = generer_jeu("test", "gauss_5db", graine_jeu=0)  # dict propre, bruit, bruite, snr_entree (400, 1024)
seg = generer_segment(0, "test", "impulsif", 3)        # un segment déterministe
```

Conditions : `gauss_0db`, `gauss_5db`, `gauss_10db`, `impulsif`, `mixte`.
Tailles : train 2000, val 400, test 400 segments de 1024 échantillons.
Graines de test recommandées : 0, 1, 2 (jeux disjoints).

## Système en étapes

```python
from systeme.calage import calibrer
from systeme.etapes import etape1_impulsions, etape2_predictive_locale, etape3_raffinement

params = calibrer(train, val, "gauss_5db")
y1 = etape1_impulsions(bruite, params["etape1"]["fenetre"], params["etape1"]["k"])
y2 = etape2_predictive_locale(y1, params["etape2"]["ordre"], params["etape2"]["r"])
y3 = etape3_raffinement(y2, params["etape2"]["a"], params["etape3"]["lam"])
```
