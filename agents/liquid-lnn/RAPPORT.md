# Liquid Neural Network — rapport final (chantier liquid-lnn)

## Question

Un petit module liquide (LNN, LTC simplifié) couplé à un petit LM apporte-t-il un gain mesurable (compréhension, décision, robustesse) pour P.U.L.S.E. ?

## Verdict

- **Abandonner le module liquide** (passe 2 : REJETÉ, 0/3 graines sur la perte par bit et la décision face au placebo apparié).
- **Intégrer l'adaptateur MLP sans état** `h + MLP(h)` (passe 3 : RETENU, le placebo bat la base élargie à paramètres égaux sur 3/3 graines en BPC et 2/3 en décision).
- **Ne pas seulement élargir** le modèle de base : la base élargie à nombre de paramètres égal (`wide`, 140 003 p) n'apporte quasi rien face à la base (129 088 p).

## Chiffres clés (passe 3, 3 graines, corpus Gutenberg, test)

- BPC test, base / wide / placebo_half / placebo : 2,4077–2,4046–2,4073 / 2,3904–2,3917–2,4055 / 2,3661–2,3629–2,3611 / 2,3331–2,3293–2,3396.
- Critère écrit d'avance : l'adaptateur est RETENU si le placebo bat la base élargie de ≥ 0,05 bit ou ≥ 3 points de décision sur ≥ 2 graines sur 3.
- Écart placebo − wide : ΔBPC +0,0573 / +0,0624 / +0,0659 bit (3/3 ≥ 0,05) ; Δdécision +1,50 / +7,25 / +5,25 pts (2/3 ≥ 3) → **RETENU**.
- Écart wide − base : ΔBPC +0,0173 / +0,0129 / +0,0018 bit (0/3) ; Δdécision +3,50 / −0,50 / −2,75 pts (1/3) → l'élargissement seul ne suffit pas.
- Passe 2 (liquide `read4`, ~3,1× le coût par pas) − placebo : −0,0864 / −0,0673 / −0,0734 bit et −4,50 / −7,50 / −3,00 pts (0/3) → **REJETÉ**.
- Coût par pas : base 0,058 s ; wide 0,067 s ; placebo_half 0,072 s ; placebo 0,075 s ; read4 0,181 s.
- Robustesse : bruit 15 % ≈ +4 à +6 % de dégradation pour tous les bras ; troncature et changement de contexte ≈ 0 %.
- Temps : 32,5 min pour la passe 3 (9 runs), run max 5,5 min, un seul run lourd à la fois.
- Tests unitaires : 19/19 passent (`python3 -m unittest discover -s tests`).

## Fiche fusion « ce qu'on intègre »

Intégrer `h + MLP(h)` (adaptateur MLP sans état) après le bloc caché du LM. Ne pas intégrer le liquide. Ne pas se contenter d'élargir le modèle. Voir `docs/FUSION_SHEET.md`.

## Contenu du dossier

- `docs/` : critères écrits (`CRITERIA*.md`), design, résultats (`RESULTS*.md`), fiche fusion (`FUSION_SHEET.md`).
- `pulse_lnn/` : code du modèle (LM, cellule liquide, tokenizer BPE, tâches de décision, corpus).
- `experiments/` : entraînement, évaluation, analyse, scripts de passe.
- `tests/` : 19 tests unitaires.
- `results/` : 10 CSV de mesures + 22 logs de runs.
- `data/corpus/MANIFEST.json` : manifeste du corpus (pas de corpus brut).
- `README.md` : point d'entrée.

## Ce qui n'a pas été mesuré

Pas de taille intermédiaire entre 64/96 et le modèle complet ; pas de génération longue ; pas de sortie en langage naturel ; pas de brassage multi-graines au-delà de 3 ; le gain en décision reste partiel (2/3 graines).
