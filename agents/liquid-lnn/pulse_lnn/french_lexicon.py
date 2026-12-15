"""Lexiques français minimalistes pour générer un corpus synthétique et la tâche de décision.

Aucune dépendance externe : les mots sont écrits ici. Le corpus est explicitement
SYNTHÉTIQUE (voir docs/DESIGN.md) ; ce n'est pas un corpus français naturel.
"""

# Thèmes : chaque thème a des noms, verbes, adjectifs et lieux. Un document reste
# dans un thème (dépendance à longue portée), donc l'état récurrent doit retenir
# le thème pour être optimal.
TOPICS = {
    "cuisine": {
        "nouns": ["soupe", "pain", "four", "farine", "beurre", "poêle", "sel", "poivre",
                  "oignon", "carotte", "bouillon", "casserole", "cuillère", "plat",
                  "recette", "fourchette", "assiette", "crème", "gousse", "épice",
                  "cuisinier", "pâtissier", "marché", "légume", "viande", "sauce",
                  "dessert", "gâteau", "levure", "eau"],
        "verbs": ["mijote", "mélange", "goûte", "coupe", "dore", "bat", "verse",
                  "assaisonne", "pétrit", "enfourne", "épluche", "remue"],
        "adjs": ["chaud", "sucré", "salé", "moelleux", "croustillant", "fondant",
                 "épais", "frais", "doré", "parfumé"],
        "places": ["la cuisine", "le four", "la table", "le marché"],
    },
    "meteo": {
        "nouns": ["pluie", "vent", "nuage", "orage", "soleil", "tempête", "neige",
                  "brouillard", "ciel", "température", "goutte", "éclair", "grêle",
                  "brise", "humidité", "pression", "averse", "tonnerre", "gel",
                  "canicule", "front", "masse", "altitude", "station", "bulletin",
                  "cumulus", "rosée", "chaleur", "froid", "cycle"],
        "verbs": ["tombe", "souffle", "monte", "frappe", "couvre", "annonce", "refroidit",
                  "se lève", "s'éloigne", "mouille", "gèle", "réchauffe"],
        "adjs": ["humide", "glacial", "lourd", "sec", "violent", "doux", "couvert",
                 "ensoleillé", "brumeux", "instable"],
        "places": ["le ciel", "la côte", "la montagne", "la plaine"],
    },
    "sport": {
        "nouns": ["équipe", "ballon", "match", "terrain", "joueur", "but", "arbitre",
                  "entraîneur", "maillot", "stade", "course", "vélo", "piscine",
                  "nageur", "raquette", "filet", "score", "tribune", "saison",
                  "championnat", "sprint", "marathon", "gardien", "défense", "attaque",
                  "sifflet", "pelouse", "vestiaire", "trophée", "record"],
        "verbs": ["marque", "gagne", "perd", "court", "lance", "siffle", "s'entraîne",
                  "défend", "accélère", "rattrape", "rejoue", "salue"],
        "adjs": ["rapide", "brillant", "fatigué", "solide", "tactique", "musclé",
                 "adroit", "collectif", "serré", "décisif"],
        "places": ["le stade", "le terrain", "le vestiaire", "la piste"],
    },
    "economie": {
        "nouns": ["marché", "prix", "banque", "taux", "client", "entreprise", "budget",
                  "facture", "salaire", "impôt", "bourse", "action", "crédit", "dette",
                  "contrat", "vente", "profit", "coût", "emploi", "usine", "commerce",
                  "investisseur", "monnaie", "épargne", "bilan", "trésorerie", "grève",
                  "syndicat", "directeur", "bureau"],
        "verbs": ["achète", "vend", "emprunte", "rembourse", "investit", "calcule",
                  "négocie", "signe", "licencie", "embauche", "facture", "économise"],
        "adjs": ["cher", "rentable", "stable", "haussier", "fragile", "public",
                 "privé", "annuel", "marginal", "compétitif"],
        "places": ["la banque", "le bureau", "la bourse", "l'usine"],
    },
    "sante": {
        "nouns": ["médecin", "patient", "hôpital", "douleur", "fièvre", "remède",
                  "dossier", "ordonnance", "infirmier", "clinique", "virus", "vaccin",
                  "analyse", "examen", "cœur", "poumon", "peau", "os", "sang",
                  "cabinette", "urgence", "traitement", "symptôme", "diagnostic",
                  "chirurgie", "pharmacie", "germe", "immunité", "repos", "guérison"],
        "verbs": ["soigne", "examine", "prescrit", "guérit", "tousse", "respire",
                  "consulte", "hospitalise", "vaccine", "mesure", "ausculte", "repose"],
        "adjs": ["douloureux", "léger", "aigu", "chronique", "contagieux", "sain",
                 "fébrile", "stable", "grave", "bénin"],
        "places": ["l'hôpital", "la clinique", "la pharmacie", "le cabinet"],
    },
    "technique": {
        "nouns": ["moteur", "câble", "circuit", "machine", "outil", "atelier", "boulon",
                  "vis", "plan", "mesure", "capteur", "réseau", "serveur", "logiciel",
                  "code", "fichier", "batterie", "turbine", "courroie", "engrenage",
                  "soudure", "pièce", "prototype", "essai", "modèle", "signal",
                  "fréquence", "tension", "panne", "réparation"],
        "verbs": ["monte", "démonte", "soude", "mesure", "teste", "répare", "branche",
                  "calibre", "programme", "installe", "vérifie", "redémarre"],
        "adjs": ["solide", "précis", "lourd", "compact", "rapide", "robuste",
                 "électrique", "manuel", "usé", "neuf"],
        "places": ["l'atelier", "l'usine", "le laboratoire", "le garage"],
    },
}

TOPIC_NAMES = list(TOPICS.keys())

# Mots de fonction (thème-indépendants).
SUBJECTS = ["il", "elle", "on", "le technicien", "la personne", "l'équipe", "le voisin",
            "elle-même", "celui-ci", "celle-là"]
DETERMINERS = ["le", "la", "un", "une", "ce", "cette", "chaque", "notre", "leur"]
CONNECTORS = ["ensuite", "alors", "puis", "donc", "pourtant", "enfin", "souvent",
              "parfois", "toujours", "déjà", "encore", "ici", "là"]
TIME = ["le matin", "le soir", "hier", "aujourd'hui", "cette semaine", "plus tard",
        "pendant l'été", "en hiver", "à midi", "la nuit"]
