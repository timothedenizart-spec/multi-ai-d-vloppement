"""Table d'actions (16 one-hot), gravite (24 one-hot), compositions et inverses."""
from __future__ import annotations

ACTIONS = [
    "genre", "nombre", "antonymie", "synonymie", "categorie_semantique",
    "temps_present_futur", "temps_present_imparfait", "negation",
    "ordre_altere_osv", "ordre_altere_vso", "ajout_mot", "suppression_mot",
    "categorie_grammaticale", "inverse", "identite", "composition",
]
ACTION_ID = {name: i for i, name in enumerate(ACTIONS)}
N_ACTIONS = 16

RELATIONS = ["genre", "nombre", "antonymie", "synonymie", "categorie", "temps",
             "negation", "ordre"]
FAMILIES = ["animaux", "humains", "metiers", "objets", "nature", "lieux", "temps",
            "autres"]
REGISTRES = ["courant", "familier", "soutenu", "technique"]
SCHEMAS = ["mot_isole", "svo", "negation", "temporel"]
N_GRAV = len(RELATIONS) + len(FAMILIES) + len(REGISTRES) + len(SCHEMAS)  # 24
D_COND = N_ACTIONS + N_GRAV  # 40

ID_INVERSE = ACTION_ID["inverse"]
ID_IDENTITE = ACTION_ID["identite"]
ID_COMPOSITION = ACTION_ID["composition"]

# Paires de composition (T1, T2) : T2 applique apres T1.
COMPOSITION_PAIRS = [
    (ACTION_ID["genre"], ACTION_ID["nombre"]),
    (ACTION_ID["nombre"], ACTION_ID["genre"]),
    (ACTION_ID["negation"], ACTION_ID["temps_present_futur"]),
    (ACTION_ID["temps_present_futur"], ACTION_ID["negation"]),
]
# Paires non commutatives (la formulation du temps et la negation ne commutent pas).
NONCOMMUTING_PAIRS = [
    (ACTION_ID["negation"], ACTION_ID["temps_present_futur"]),
]
# Actions bijectives et leur inverse (id explicite ou meme action pour l'involution).
INVERSE_MAP = {
    ACTION_ID["genre"]: ID_INVERSE,
    ACTION_ID["nombre"]: ID_INVERSE,
    ACTION_ID["antonymie"]: ID_INVERSE,
    ACTION_ID["synonymie"]: ID_INVERSE,
    ACTION_ID["negation"]: ACTION_ID["negation"],
}


def relation_index(gravite: str) -> int:
    if gravite in ("genre", "nombre", "antonymie", "synonymie"):
        return RELATIONS.index(gravite)
    if gravite in ("categorie", "categorie_grammaticale"):
        return RELATIONS.index("categorie")
    if gravite in ("temps_futur", "temps_imparfait"):
        return RELATIONS.index("temps")
    if gravite == "negation":
        return RELATIONS.index("negation")
    if gravite.startswith("ordre"):
        return RELATIONS.index("ordre")
    return 7


def family_index(famille: str) -> int:
    if famille in FAMILIES:
        return FAMILIES.index(famille)
    # Regroupement documente des familles du banc hors des 8 cases.
    if famille in ("couleurs",):
        return FAMILIES.index("objets")
    if famille in ("verbes", "adjectifs", "action", "emotion", "temps_verbe",
                   "apparence", "corps", "force", "vitesse"):
        return FAMILIES.index("autres")
    return 7


def registre_for_family(famille: str) -> int:
    if famille in ("nature", "temps_verbe"):
        return REGISTRES.index("soutenu")
    if famille in ("schema_0", "schema_1", "schema_2", "schema_3"):
        return REGISTRES.index("technique")
    if famille in ("action", "emotion", "verbes", "adjectifs", "jeu"):
        return REGISTRES.index("familier")
    return REGISTRES.index("courant")


def schema_index(tache: str, gravite: str) -> int:
    if tache == "categorie":
        return SCHEMAS.index("mot_isole")
    if tache == "negation" or gravite == "negation":
        return SCHEMAS.index("negation")
    if tache == "temps" or gravite.startswith("temps"):
        return SCHEMAS.index("temporel")
    return SCHEMAS.index("svo")


def gravity_vector(row: dict) -> list[float]:
    g = [0.0] * N_GRAV
    g[relation_index(row["gravite"])] = 1.0
    g[8 + family_index(row["famille"])] = 1.0
    g[16 + registre_for_family(row["famille"])] = 1.0
    g[20 + schema_index(row["tache"], row["gravite"])] = 1.0
    return g


def action_for_row(row: dict) -> int:
    tache, grav = row["tache"], row["gravite"]
    if grav in ("genre", "nombre", "antonymie", "synonymie"):
        return ACTION_ID[grav]
    if grav == "categorie":
        return ACTION_ID["categorie_semantique"]
    if grav == "categorie_grammaticale":
        return ACTION_ID["categorie_grammaticale"]
    if grav == "temps_futur":
        return ACTION_ID["temps_present_futur"]
    if grav == "temps_imparfait":
        return ACTION_ID["temps_present_imparfait"]
    if grav == "negation":
        return ACTION_ID["negation"]
    if tache == "ordre":
        return ACTION_ID["ordre_altere_vso"] if row["etiquette"] == "altere" else ID_IDENTITE
    return ID_IDENTITE


def condition_vector(action_id: int, grav: list[float]) -> list[float]:
    c = [0.0] * N_ACTIONS
    c[int(action_id)] = 1.0
    return c + list(grav)
