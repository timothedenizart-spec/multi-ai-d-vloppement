# Rapport — concept VITAL (fatigue homéostatique + ré-adressage dynamique)

Branche : `freebuff/amelioration-concepts-calcul` (depuis `00272cb`).
Dossier : `agents/amelioration-concepts-calcul/`.
Concept d'origine : `CONCEPT_VITAL.md` (prédictions écrites avant mesure).

## 1. Protocole et implémentation

Protocole identique à SURSAUT (`RAPPORT_SURSAUT.md` §1) : socle `base_s{seed}.pt` gelé, 400 pas,
lots 2801..3200, batch 8, séquence 128, lr 3e-3, AdamW wd 0,01, clip 1, platine 1 thread,
entraînement CE **lissage 0,05**, évaluation CE **non lissée** sur `wiki_ext` et `wiki_large`,
contrôle apparié `base384` réentraîné avec le même lissage. Graines 0–5 (6 graines), plus
comparaison à NAB 512/128 réentraîné dans le même protocole (6 graines).

Implémentation (`src/models.py`, classe `VitalNAB`) : NAB 512 neurones, top-128 actifs,
+ scalaire appris `β` (init 0,1), trace d'usage causale `U_j(t) = γ·U_j(t−1) + (1−γ)·1[j∈J_t]`
avec `γ = 0,99`, score `s = a_j·z − β·log(U_j + 1e-3)` (le terme −β log U favorise les neurones
peu utilisés), même perte auxiliaire d'équilibrage `0,01·L_aux` que NAB. Ré-adressage prévu
tous les 100 pas. Deux précisions :
1. le concept définit `V_j = 1 − U_j` puis appelle « dormants » les neurones avec `V_j < 0,05` ;
   c'est inversé (V petit = neurone très utilisé). Nous avons implémenté l'intention écrite
   (« neurones jamais sélectionnés » : `U_j = 0` sur la fenêtre de 100 pas) ;
2. la boucle sur `t` (128 pas) est en `no_grad` pour la sélection ; les poids `w` restent
   différentiables via `β` et le routeur.

Coût (`mesures/couts.json`, avant entraînement) : pont 74 945 p (+1 param `β` vs NAB), total
680 483 p ; **36 864 MACs/jeton** (identique à NAB et à `base384`, ×1,0000 du v7) + ~1 500
opérations scalaires (log/EMA).

## 2. Prédictions et résultat

| prédiction (écrite avant mesure) | seuil | observé | verdict |
|---|---|---|---|
| Δ(VITAL − NAB statique) sur `wiki_ext` à 4 000 pas | ≤ −0,0010, ≥ 2/3 | mesuré à 400 pas, 6 graines : **−0,000188** (4/6, p = 0,82) | **non confirmée** (protocole 400 pas, pas 4 000) |
| Δ(VITAL − NAB statique) sur `wiki_large` | ≤ −0,0010 | **−0,000724** (3/6, p = 0,35) | **non confirmée** |
| fraction dormante chute d'au moins 50 % | — | **0 neurone dormant, 0 ré-adressage** sur les 6 graines × 4 fenêtres | **non testable** (NAB n'a déjà aucun mort) |
| entropie normalisée +0,03 | — | 0,9987–0,9992 (identique NAB) | **non observée** |

## 3. Résultats par graine (6 graines, base384 ls005)

| graine | bras | wiki_ext (bpc) | wiki_large (bpc) | Δ ext vs base384 | Δ large vs base384 |
|---:|---|---:|---:|---:|---:|
| 0 | vital | 3,364140 | 3,121622 | −0,002348 | −0,007569 |
| 1 | vital | 3,353765 | 3,127531 | −0,001821 | −0,006274 |
| 2 | vital | 3,293061 | 3,071104 | −0,002360 | −0,002004 |
| 3 | vital | 3,341666 | 3,109048 | −0,014938 | −0,013073 |
| 4 | vital | 3,314941 | 3,080902 | −0,012832 | −0,013588 |
| 5 | vital | 3,315356 | 3,075340 | −0,012064 | −0,016088 |
| 0 | base384 | 3,366488 | 3,129191 | 0 | 0 |
| 1 | base384 | 3,355586 | 3,133805 | 0 | 0 |
| 2 | base384 | 3,295421 | 3,073108 | 0 | 0 |
| 3 | base384 | 3,356604 | 3,122120 | 0 | 0 |
| 4 | base384 | 3,327773 | 3,094490 | 0 | 0 |
| 5 | base384 | 3,327420 | 3,091428 | 0 | 0 |

## 4. Agrégats appariés (n = 6)

| comparaison | banc | Δ moyen | SE | t | p | gagnantes | contrôle | bras |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **VITAL − base384** | wiki_ext | **−0,007727** | 0,002513 | −3,07 | **0,0276** | **6/6** | 3,338215 | 3,330488 |
| | wiki_large | **−0,009766** | 0,002181 | −4,48 | **0,0065** | **6/6** | 3,107357 | 3,097591 |
| VITAL − NAB | wiki_ext | −0,000188 | 0,000799 | −0,24 | 0,8230 | 4/6 | 3,330676 | 3,330488 |
| (même protocole, 6 graines) | wiki_large | −0,000724 | 0,000698 | −1,04 | 0,3470 | 3/6 | 3,098315 | 3,097591 |

Pour référence, NAB seul (512/128, réentraîné avec ls005) contre `base384` sur 6 graines :
`wiki_ext` −0,007539 (SE 0,002849 ; 6/6 ; p = 0,0456), `wiki_large` −0,009042
(SE 0,002372 ; 6/6 ; p = 0,0125).

## 5. Diagnostics par graine

| graine | β final | entropie de charge | neurones morts | L_aux moyen | porte g | ré-adressages |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0,267 | 0,9992 | 0 | 1,0167 | 0,165 | 0 |
| 1 | 0,197 | 0,9991 | 0 | 1,0180 | 0,171 | 0 |
| 2 | 0,243 | 0,9990 | 0 | 1,0190 | 0,172 | 0 |
| 3 | 0,220 | 0,9990 | 0 | 1,0187 | 0,170 | 0 |
| 4 | 0,244 | 0,9992 | 0 | 1,0166 | 0,166 | 0 |
| 5 | 0,190 | 0,9990 | 0 | 1,0193 | 0,166 | 0 |

`β` est passé de 0,1 à 0,20–0,27 : l'optimiseur amplifie la fatigue, comme la porte `g`.
La trace `U` reste saine (entropie ≈ 0,999, aucun neurone mort, `L_aux` ≈ 1,017–1,019).

## 6. Verdict honnête

**VITAL passe le seuil strict contre le contrôle `base384`** : −0,00773 bpc sur `wiki_ext`
(6/6, p = 0,028) et −0,00977 sur `wiki_large` (6/6, p = 0,0065), au même coût en MACs que
`base384` et que NAB (+1 paramètre). **Mais ce gain n'est pas imputable à VITAL par rapport à
NAB** : contre NAB statique à 6 graines, l'écart est −0,00019 (4/6, p = 0,82) sur `wiki_ext`
et −0,00072 (3/6, p = 0,35) sur `wiki_large` — dans le bruit. Le bras NAB seul, avec le lissage
0,05, passe lui aussi le seuil strict sur les deux bancs (p = 0,046 / 0,013). De plus, le
**ré-adressage n'a jamais été déclenché** (0 neurone dormant sur les 6 graines × 4 fenêtres) :
la partie originale du concept (ré-adresser les neurones dormants) n'est donc **pas testée**
sur ce protocole ; seul le terme de fatigue agit, et son effet propre n'est pas démontré.

Temps mesuré (chrono 200 pas, même salve) : **411,5 ms/pas** (médiane 406,6 ; p90 448,9)
contre 403,0 ms pour NAB et 286,9 ms pour `base384`, soit ×1,43 de `base384` et ×1,02 de NAB
(la boucle de fatigue sur 128 positions ajoute ~8 ms/pas) ; total 82,3 s pour 200 pas,
RSS pic 0,539 GiB. Un run complet 400 pas + éval a pris 177–196 s sur machine partagée.

Autres limites : 400 pas gelés (le concept prévoyait lui-même ≥ 4 000 pas pour le ré-adressage),
un seul `γ = 0,99`, un seul `β` initial, un seul domaine. La forte hétérogénéité entre graines
(Δ ext ≈ −0,002 sur s0–s2 contre −0,012 à −0,015 sur s3–s5) gonfle l'écart-type apparié.
**Conclusion : retenu comme variante valide contre `base384` (seuil strict atteint), non
retenu comme amélioration démontrée de NAB ; le concept de ré-adressage reste à tester.**

## 7. Repro

```bash
cd agents/amelioration-concepts-calcul
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python src/run_all.py --phase controls --workers 2
python src/run_all.py --phase concepts --workers 2
python src/run_all.py --phase final --workers 2
python src/run_all.py --phase nab6 --workers 2
python src/aggregate.py --arm-dir mesures --arm-pattern "proto_vital_s{seed}.json" \
  --ctrl-dir mesures --ctrl-pattern "proto_base384_s{seed}.json" --seeds 0,1,2,3,4,5 \
  --out mesures/synthese_vital_vs_base384_s6.json --comparison "vital - base384 (ls005, 6 graines)"
```
JSON : `mesures/proto_vital_s{0..5}.json`, `mesures/synthese_vital_vs_base384_s6.json`,
`mesures/synthese_vital_vs_nab_s6.json`.
