# Grille de 30 phrases — figee avant les mesures (tour 3)

Ecrite le 2026-12-14 avant tout resultat du tour 3, et non modifiee apres.

## Protocole

- 30 amorces, listees ci-dessous dans cet ordre.
- Pour chaque amorce, generation de 160 octets a temperature 0,7 avec le modele indique,
  l'amorce complete servant de contexte (comme un utilisateur qui tape le debut d'une phrase).
- Une seule passe par (modele, graine) : l'amorce i donne l'echantillon i. Pas de tri, pas de
  nouvel essai si le resultat est mauvais.

## Notation (regle figee)

Un echantillon est **accepte** si les trois conditions sont vraies :

1. **Francais correct** : un lecteur francophone accepte le texte produit comme au moins une
   phrase complete et grammaticale. Les mots inventes, les accords impossibles ou les suites de
   groupes nominaux sans verbe font echouer ce critere. Les noms propres et les citations sont
   toleres.
2. **Au moins 4 mots** dans le texte produit (hors amorce).
3. **Pas de repetition** : aucune suite de 3 mots consecutifs ne revient deux fois.

Score = nombre d'echantillons acceptes sur 30. Le score est juge a la main, echantillon par
echantillon, et la ligne de jugement est ecrite dans le CSV de resultats.

## Les 30 amorces

| # | amorce |
|---|---|
| 01 | Le capitaine se retourna lentement et dit : |
| 02 | Ce matin-là, la ville était calme et le ciel |
| 03 | Elle ouvrit la lettre, la lut deux fois, puis |
| 04 | Le train partait à huit heures et nous avions |
| 05 | Il faut d'abord comprendre que la mer |
| 06 | Mon père répétait souvent qu'un homme sans |
| 07 | La porte s'ouvrit sur une pièce sombre où |
| 08 | Nous marchions depuis une heure quand le vent |
| 09 | Le vieux professeur posa son livre et demanda |
| 10 | Dans ce pays, les hivers sont longs et les |
| 11 | Je ne savais pas encore que cette rencontre |
| 12 | La cuisine sentait le pain chaud et la soupe |
| 13 | Le maire annonça que les travaux commenceraient |
| 14 | Elle avait peur, mais elle continua d'avancer |
| 15 | Un chien dormait devant la porte de l'église |
| 16 | Les enfants couraient dans le jardin pendant que |
| 17 | Il prit la carte sur la table et montra |
| 18 | Le navire quitta le port au lever du jour |
| 19 | Personne ne savait pourquoi la cloche |
| 20 | Au bout de la rue, une lumière |
| 21 | Le médecin lui dit de se reposer et de |
| 22 | Nous avons parlé longtemps de ce voyage et |
| 23 | La pluie tombait depuis trois jours sur |
| 24 | Ce livre raconte l'histoire d'un homme qui |
| 25 | Le marché du village se tenait chaque |
| 26 | Il ferma les yeux et se rappela |
| 27 | La lettre disait seulement : « Je serai |
| 28 | Les soldats avançaient sans bruit le long |
| 29 | Quand le soleil se coucha, nous étions |
| 30 | Le professeur expliqua que la lumière |
