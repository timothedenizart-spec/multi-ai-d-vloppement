# M2 — Trois strategies de conservation sur mes 8 taches

Question : laquelle garde le plus de competences — copies gelees par competence, tete par tache,
ou le rejeu actuel ? Meme socle (d48 + adaptateur + Titans), meme budget par bras
(300 pas de texte + 900 pas par tache), 3 graines.

Critere ecrit d'avance : retenue seulement si la moyenne depasse 0,90 **et** le minimum 0,80
sur au moins 2 graines sur 3.

## Ce qui est mesure

- 7 taches synthetiques (B rappel, C comptage, D copie, E inverse, F parite, G selection,
  H majorite) : exactitude du token de reponse sur 300 exemples neufs.
- 8e tache A (langue) : top-1 sur 40 fenetres de validation, donnee a part : un top-1 de langue
  (0,34) n'est pas comparable a une exactitude de tache, l'inclure dans la moyenne la fausserait.
- Retention = score de la tache apres tout le curriculum.
- `frozen` : retention dite **plafond** = chaque copie notee sur sa propre tache (aucune
  interference possible). Le routage est mesure separement.
- `head` : chaque tache notee avec sa propre tete, sur le socle final.
- `replay` : le modele final note sur les 7 taches.

Logs : `runs/m2_frozen.json`, `runs/m2_head.json`, `runs/m2_replay.json`, journal `runs/m2.log`,
commandes : `python3 -m pulse.m2 --arms frozen,head,replay --steps_task 900 --seeds 0,1,2`.

## Resultat principal

| bras | moyenne 7 taches (par graine) | minimum (par graine) | critere 0,90 / 0,80 |
|---|---|---|---|
| modele gele par competence (plafond) | **0,634** (0,780 / 0,601 / 0,522) | 0,249 (0,520 / 0,113 / 0,113) | **echoue** |
| tete par tache | 0,402 (0,404 / 0,394 / 0,408) | 0,098 (0,080 / 0,093 / 0,120) | **echoue** |
| rejeu (temoin) | 0,371 (0,379 / 0,368 / 0,367) | 0,066 (0,067 / 0,067 / 0,063) | **echoue** |

**Aucun bras n'est retenu.** Le plafond lui-meme est a 0,634 de moyenne : le critere est
inatteignable a ce budget, non pas parce que les strategies perdent les competences, mais parce que
trois taches ne sont jamais apprises au-dela de 0,43-0,48 (B rappel, F parite) et 0,66 (C comptage).
Sur la graine 0, le plafond monte a 0,780 : la capacite varie beaucoup d'une graine a l'autre.

## Detail par tache (moyenne des 3 graines)

| tache | gele = plafond | tete par tache | rejeu | rejeu / plafond |
|---|---|---|---|---|
| B rappel | 0,434 (0,38-0,52) | 0,098 | 0,066 | **15 %** |
| C comptage | 0,656 (0,61-0,69) | 0,613 | 0,664 | 101 % |
| D copie | 0,866 (0,75-1,00) | 0,260 | 0,140 | **16 %** |
| E inverse | 0,757 (0,41-1,00) | 0,188 | 0,119 | **16 %** |
| F parite | 0,481 (0,44-0,52) | 0,468 | 0,468 | 97 % |
| G selection | 0,348 (0,11-0,82) | 0,193 | 0,147 | 42 % |
| H majorite | 0,897 (0,85-0,93) | 0,991 | 0,997 | 111 % |

Ce que ce tableau dit vraiment : le rejeu garde **15 a 16 %** de ce que garde une copie gelee sur
les taches sequentielles (B, D, E). Il ne garde 100 % que la ou le modele final est deja bon
(C, F, H), c'est-a-dire la ou il n'y a rien a conserver. Le rejeu ne conserve pas : il finit sur
les taches faciles et perd les autres.

Langue (A, top-1 sur validation, donnee a part) :

| bras | A top1 par graine |
|---|---|
| gele | 0,345 / 0,345 / 0,343 (la copie texte est intacte) |
| tete par tache | 0,051 / 0,243 / 0,238 (le socle derive quand meme) |
| rejeu | 0,328 / 0,314 / 0,333 |

## Prix mesures

| bras | parametres | memoire | secondes par tache | remarque |
|---|---|---|---|---|
| gele | 637 896 (8 copies x 79 737) | **2 551 584 o (2,55 Mo)** | 5,7-5,9 | +8x le modele ; le routage choisit la bonne copie **8 fois sur 8** |
| tete par tache | 92 957 (+31 220, soit +50 %) | 52 880 o | 4,1-4,5 | tete = 48->32->classe, 7 tetes |
| rejeu | 79 737 | 199 680 o (8 taches) | 6,8-8,7 | +18 009 p (croissance), 0,20 Mo |

## Verdicts

1. **Modele gele par competence — echoue au critere, mais c'est le plafond et il tient sa promesse.**
   Retention = capacite : aucune interference, le routage est parfait (8/8 copies choisies
   correctement). Il coute 2,55 Mo, soit 8 fois le modele. Si le critere etait 0,60 de moyenne,
   il passerait sur 2 graines sur 3 ; a 0,90 il ne peut pas, parce que les taches ne sont pas
   apprises a ce niveau en 900 pas.
2. **Tete par tache — echoue, et fait pire que le plafond partout sauf H.** 0,402 de moyenne
   (+0,031 contre le rejeu, dans le bruit des graines), mais +31 220 parametres et la langue
   s'effondre (top-1 0,05 sur la graine 0) : le socle a lr 0,04 derive encore. Les tetes
   protegent la sortie, pas la representation.
3. **Rejeu — temoin confirme.** 0,371 de moyenne, le minimum le plus bas des trois bras
   (0,066), et la seule chose qu'il protege bien est la langue (0,31-0,33, proche du plafond 0,345).
   Il reste le moins cher en parametres, mais il ne conserve pas les taches sequentielles.

## Ce que je n'ai pas mesure

- La retention **routee** des bras tete et rejeu (seulement le plafond gele, ou le routage est
  parfait 8/8). Pour la tete, le routeur choisirait parmi 7 tetes : non mesure, faute de temps.
- Aucun bras au-dela de 900 pas par tache. Le plafond a 0,634 vient peut-etre du budget, pas du
  socle : c'est la prochaine mesure a faire, avant de conclure sur les strategies.
- Le cout du gele en temps de decision (8 copies en memoire, 1 seule evaluee par le routeur) :
  seul le cout memoire est mesure.
- Le melange gele + tete (copie gelee par tache avec une tete, donc pas 8 modeles complets).
- Aucun test ou le routeur se trompe volontairement, pour separer erreur de routage et perte de
  competence sur le bras gele.

## Ce que ca change pour la fusion

Le diagnostic de la piece precedente se precise : sur mes 8 taches, le rejeu ne perd pas 60 % de la
retention, il en garde 15 a 16 % sur les taches qui se disputent le socle. Le plafond gele montre
que le probleme n'est pas seulement la strategie de conservation : trois taches plafonnent a
0,43-0,66 meme sans aucune interference. Conservation et capacite sont deux problemes distincts,
et je ne peux pas attribuer l'echec du critere a la seule strategie.
