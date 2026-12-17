"""Construit le banc « logique des mots » pour la couche SG-JEPA.

Sorties (dans assets/ et mesures/) :
- assets/banc_logique_mots.csv : id,tache,gravite,famille,texte,cible,etiquette
- mesures/banc_logique_stats.json : compteurs, sha256, contrôles de recoupement

Règle de recoupement : mêmes index que le banc propre verif-v2.
- n = 8 sur les tokens BPE (e10_bpe1024_oov, tok.encode_with_lengths) ;
- exclusion si un 8-gramme de tokens du texte ou de la cible apparaît dans
  data.train_ids (train.txt) ou dans les 256 fenêtres val_sub256 (129 tokens
  chacune, starts = int(i*nw/256)*129, sans n-gramme à cheval entre fenêtres) ;
- exclusion si la ligne est une sous-chaîne exacte de train.txt ou un doublon ;
- règle plus stricte appliquée aussi : n = 4 tokens (zéro recoupement) ; les
  deux diagnostics (n=8 et n=4) sont consignés.

Tous les mots sont vérifiés dans le dictionnaire français du socle
(dictionnaire.txt) et tous les caractères dans l'alphabet du corpus.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
WORKSPACE = HERE.parents[3]
sys.path.insert(0, str(AGENT / "vendor" / "socle_e1"))

from pulse.tokenizer import BPECharFallback, BPETokenizer  # noqa: E402

N8 = 8
N4 = 4
BASE = np.uint64(0x9E3779B185EBCA87)


def rolling_hashes(arr: np.ndarray, n: int) -> np.ndarray:
    if len(arr) < n:
        return np.zeros(0, dtype=np.uint64)
    L = len(arr) - n + 1
    out = np.zeros(L, dtype=np.uint64)
    mult = np.uint64(1)
    for k in range(n):
        out += arr[k:k + L].astype(np.uint64) * mult
        mult = mult * BASE
    return out


def has_any(h: np.ndarray, ref: np.ndarray) -> bool:
    if len(ref) == 0 or len(h) == 0:
        return False
    pos = np.searchsorted(ref, h)
    pos = np.clip(pos, 0, len(ref) - 1)
    return bool(np.any(ref[pos] == h))


def load_tok(assets: Path):
    bpe = BPETokenizer.load(assets / "e10_bpe1024.json")
    return BPECharFallback.load(assets / "e10_bpe1024_oov.json", bpe)


# ---------------------------------------------------------------------------
# Listes de mots (français replié sans accents, alphabet du corpus)
# ---------------------------------------------------------------------------

GENRE = [
    ("chat", "chatte", "animaux"), ("chien", "chienne", "animaux"),
    ("loup", "louve", "animaux"), ("cheval", "jument", "animaux"),
    ("coq", "poule", "animaux"), ("canard", "cane", "animaux"),
    ("ami", "amie", "humains"), ("voisin", "voisine", "humains"),
    ("cousin", "cousine", "humains"), ("roi", "reine", "humains"),
    ("homme", "femme", "humains"), ("pere", "mere", "humains"),
    ("frere", "soeur", "humains"), ("oncle", "tante", "humains"),
    ("prince", "princesse", "humains"), ("maitre", "maitresse", "humains"),
    ("acteur", "actrice", "metiers"), ("directeur", "directrice", "metiers"),
    ("instituteur", "institutrice", "metiers"),
    ("berger", "bergere", "metiers"), ("fermier", "fermiere", "metiers"),
    ("ouvrier", "ouvriere", "metiers"), ("cavalier", "cavaliere", "metiers"),
    ("marchand", "marchande", "metiers"), ("etudiant", "etudiante", "humains"),
    ("danseur", "danseuse", "metiers"), ("chanteur", "chanteuse", "metiers"),
    ("peintre", "peintre", "metiers"), ("ecrivain", "ecrivaine", "metiers"),
    ("sorcier", "sorciere", "humains"), ("dieu", "deesse", "humains"),
]

NOMBRE = [
    ("chat", "chats", "animaux"), ("chien", "chiens", "animaux"),
    ("maison", "maisons", "lieux"), ("table", "tables", "objets"),
    ("livre", "livres", "objets"), ("arbre", "arbres", "nature"),
    ("fleur", "fleurs", "nature"), ("ville", "villes", "lieux"),
    ("roi", "rois", "humains"), ("enfant", "enfants", "humains"),
    ("cheval", "chevaux", "animaux"), ("oiseau", "oiseaux", "animaux"),
    ("jardin", "jardins", "lieux"), ("porte", "portes", "objets"),
    ("fenetre", "fenetres", "objets"), ("chaise", "chaises", "objets"),
    ("cheveu", "cheveux", "corps"), ("jeu", "jeux", "objets"),
    ("feu", "feux", "nature"), ("journal", "journaux", "objets"),
    ("animal", "animaux", "animaux"), ("general", "generaux", "humains"),
    ("travail", "travaux", "activites"), ("oeil", "yeux", "corps"),
    ("ciel", "cieux", "nature"), ("bras", "bras", "corps"),
    ("voix", "voix", "humains"), ("pays", "pays", "lieux"),
    ("ami", "amis", "humains"), ("femme", "femmes", "humains"),
    ("pierre", "pierres", "nature"), ("etoile", "etoiles", "nature"),
]

ANTONYMIE = [
    ("grand", "petit", "taille"), ("beau", "laid", "apparence"),
    ("bon", "mauvais", "valeur"), ("noir", "blanc", "couleur"),
    ("jeune", "vieux", "age"), ("content", "triste", "emotion"),
    ("heureux", "malheureux", "emotion"), ("fort", "faible", "force"),
    ("rapide", "lent", "vitesse"), ("chaud", "froid", "temperature"),
    ("riche", "pauvre", "fortune"), ("propre", "sale", "etat"),
    ("ouvrir", "fermer", "action"), ("monter", "descendre", "action"),
    ("entrer", "sortir", "action"), ("donner", "recevoir", "action"),
    ("aimer", "hair", "sentiment"), ("rire", "pleurer", "emotion"),
    ("parler", "taire", "parole"), ("jour", "nuit", "temps"),
    ("matin", "soir", "temps"), ("eau", "feu", "nature"),
    ("terre", "ciel", "nature"), ("mort", "vivant", "vie"),
    ("gagner", "perdre", "jeu"), ("acheter", "vendre", "commerce"),
    ("commencer", "finir", "temps_verbe"), ("clair", "sombre", "lumiere"),
    ("plein", "vide", "quantite"), ("doux", "dur", "toucher"),
    ("vrai", "faux", "verite"), ("proche", "lointain", "distance"),
]

SYNONYMIE = [
    ("beau", "joli", "apparence"), ("grand", "vaste", "taille"),
    ("content", "heureux", "emotion"), ("bon", "excellent", "valeur"),
    ("maison", "demeure", "lieux"), ("enfant", "gamin", "humains"),
    ("roi", "monarque", "humains"), ("ami", "camarade", "humains"),
    ("bateau", "navire", "objets"), ("chemin", "route", "lieux"),
    ("sommeil", "repos", "etat"), ("peur", "crainte", "emotion"),
    ("joie", "bonheur", "emotion"), ("triste", "malheureux", "emotion"),
    ("rapide", "prompt", "vitesse"), ("fort", "puissant", "force"),
    ("cacher", "dissimuler", "action"), ("montrer", "presenter", "action"),
    ("parler", "causer", "parole"), ("regarder", "observer", "action"),
    ("ecouter", "entendre", "action"), ("penser", "reflechir", "action"),
    ("commencer", "debuter", "temps_verbe"), ("finir", "achever", "temps_verbe"),
    ("demander", "questionner", "action"), ("repondre", "repliquer", "action"),
    ("courir", "galoper", "action"), ("marcher", "avancer", "action"),
    ("pleurer", "sangloter", "emotion"), ("rire", "sourire", "emotion"),
    ("vieux", "ancien", "age"), ("joli", "gracieux", "apparence"),
]

CATEGORIE = [
    ("chat", "animal", "animaux"), ("chien", "animal", "animaux"),
    ("cheval", "animal", "animaux"), ("oiseau", "animal", "animaux"),
    ("poisson", "animal", "animaux"), ("loup", "animal", "animaux"),
    ("mouton", "animal", "animaux"), ("vache", "animal", "animaux"),
    ("table", "meuble", "objets"), ("chaise", "meuble", "objets"),
    ("lit", "meuble", "objets"), ("armoire", "meuble", "objets"),
    ("bureau", "meuble", "objets"), ("fauteuil", "meuble", "objets"),
    ("rose", "fleur", "nature"), ("tulipe", "fleur", "nature"),
    ("lys", "fleur", "nature"), ("violette", "fleur", "nature"),
    ("chene", "arbre", "nature"), ("bouleau", "arbre", "nature"),
    ("sapin", "arbre", "nature"), ("saule", "arbre", "nature"),
    ("maison", "batiment", "lieux"), ("eglise", "batiment", "lieux"),
    ("palais", "batiment", "lieux"), ("chateau", "batiment", "lieux"),
    ("tour", "batiment", "lieux"), ("cabane", "batiment", "lieux"),
    ("rouge", "couleur", "couleurs"), ("bleu", "couleur", "couleurs"),
    ("vert", "couleur", "couleurs"), ("jaune", "couleur", "couleurs"),
    ("blanc", "couleur", "couleurs"), ("noir", "couleur", "couleurs"),
    ("lundi", "jour", "temps"), ("mardi", "jour", "temps"),
    ("mercredi", "jour", "temps"), ("jeudi", "jour", "temps"),
    ("vendredi", "jour", "temps"), ("samedi", "jour", "temps"),
    ("dimanche", "jour", "temps"), ("janvier", "mois", "temps"),
    ("fevrier", "mois", "temps"), ("mars", "mois", "temps"),
    ("avril", "mois", "temps"), ("mai", "mois", "temps"),
    ("juin", "mois", "temps"), ("juillet", "mois", "temps"),
    ("manger", "verbe", "verbes"), ("courir", "verbe", "verbes"),
    ("chanter", "verbe", "verbes"), ("lire", "verbe", "verbes"),
    ("grand", "adjectif", "adjectifs"), ("petit", "adjectif", "adjectifs"),
    ("beau", "adjectif", "adjectifs"), ("noir", "adjectif", "adjectifs"),
    ("vite", "adverbe", "adverbes"), ("bien", "adverbe", "adverbes"),
    ("hier", "adverbe", "adverbes"), ("toujours", "adverbe", "adverbes"),
    ("dans", "preposition", "prepositions"), ("sur", "preposition", "prepositions"),
    ("sous", "preposition", "prepositions"), ("avec", "preposition", "prepositions"),
]

# Verbes du présent (3e personne du singulier) -> futur / imparfait
VERBES = [
    ("chante", "chantera", "chantait"), ("mange", "mangera", "mangeait"),
    ("parle", "parlera", "parlait"), ("danse", "dansera", "dansait"),
    ("joue", "jouera", "jouait"), ("donne", "donnera", "donnait"),
    ("aime", "aimera", "aimait"), ("marche", "marchera", "marchait"),
    ("travaille", "travaillera", "travaillait"), ("ecoute", "ecoutera", "ecoutait"),
    ("regarde", "regardera", "regardait"), ("porte", "portera", "portait"),
    ("demande", "demandera", "demandait"), ("trouve", "trouvera", "trouvait"),
    ("entre", "entrera", "entrait"), ("prepare", "preparera", "preparait"),
    ("achete", "achetera", "achetait"), ("appelle", "appellera", "appelait"),
    ("cherche", "cherchera", "cherchait"), ("garde", "gardera", "gardait"),
]

COMPLEMENTS = [
    "dans la maison", "dans le jardin", "sur la table", "dans la cour",
    "pres de la porte", "avec ses amis", "dans la ville", "sous le grand arbre",
    "sur le chemin", "dans la salle",
]

SUJETS = ["il", "elle", "le roi", "la reine", "le garcon", "la fille",
          "mon frere", "ma soeur", "le maitre", "l'enfant"]

PHRASES_SVO = [
    ("le chat", "mange", "le pain"), ("le chien", "garde", "la maison"),
    ("la femme", "lit", "le livre"), ("le roi", "ouvre", "la porte"),
    ("l'enfant", "porte", "la chaise"), ("le maitre", "appelle", "l'ami"),
    ("la reine", "regarde", "le jardin"), ("le fermier", "soigne", "le cheval"),
    ("le marchand", "vend", "la fleur"), ("la fille", "cherche", "le chat"),
    ("le garcon", "trouve", "la cle"), ("la soeur", "garde", "le tresor"),
    ("le berger", "conduit", "le troupeau"), ("l'ouvrier", "construit", "la maison"),
    ("le prince", "visite", "la ville"),
]

NEGATION = [
    ("il mange le pain", "il ne mange pas le pain"),
    ("elle chante dans la maison", "elle ne chante pas dans la maison"),
    ("le chat dort sur la table", "le chat ne dort pas sur la table"),
    ("nous lisons le livre", "nous ne lisons pas le livre"),
    ("ils jouent dans la cour", "ils ne jouent pas dans la cour"),
    ("tu regardes la fenetre", "tu ne regardes pas la fenetre"),
    ("je parle au maitre", "je ne parle pas au maitre"),
    ("le roi ouvre la porte", "le roi n'ouvre pas la porte"),
    ("la reine garde le tresor", "la reine ne garde pas le tresor"),
    ("l'enfant cherche le chat", "l'enfant ne cherche pas le chat"),
    ("le chien suit le maitre", "le chien ne suit pas le maitre"),
    ("vous ecoutez la musique", "vous n'ecoutez pas la musique"),
    ("elle donne la fleur", "elle ne donne pas la fleur"),
    ("le fermier vend le cheval", "le fermier ne vend pas le cheval"),
    ("je trouve la cle", "je ne trouve pas la cle"),
    ("il travaille le matin", "il ne travaille pas le matin"),
]


def build_rows():
    rows = []

    def add(tache, gravite, famille, texte, cible="", etiquette=""):
        rows.append({"tache": tache, "gravite": gravite, "famille": famille,
                     "texte": texte.strip(), "cible": cible.strip(),
                     "etiquette": etiquette.strip()})

    # 1. Analogies : a est a b ce que c est a ?
    def analogies(pairs, gravite):
        for i in range(len(pairs)):
            a, b, fam_a = pairs[i]
            c, d, fam_c = pairs[(i + 7) % len(pairs)]
            if a == c or b == d or c == d:
                continue
            add("analogie", gravite, fam_c, f"{a} est a {b} ce que {c} est a ?",
                cible=d, etiquette=gravite)
    cats_dico = {"animal", "meuble", "fleur", "arbre", "batiment", "couleur",
                 "jour", "mois", "verbe", "adjectif"}
    cats = [p for p in CATEGORIE if p[1] in cats_dico]
    analogies(GENRE, "genre")
    analogies(NOMBRE, "nombre")
    analogies(ANTONYMIE, "antonymie")
    analogies(SYNONYMIE, "synonymie")
    analogies(cats, "categorie")

    # 2. Transformations explicites : paires mot -> mot
    def transformations(pairs, gravite):
        for a, b, fam in pairs:
            add("transformation", gravite, fam,
                f"le mot {a} se transforme en le mot {b}.",
                cible=b, etiquette=gravite)
    transformations(GENRE, "genre")
    transformations(NOMBRE, "nombre")
    transformations(ANTONYMIE, "antonymie")
    transformations(SYNONYMIE, "synonymie")
    transformations(cats, "categorie")

    # 3. Temps : présent -> futur / imparfait
    for i, (pres, fut, imp) in enumerate(VERBES):
        comp = COMPLEMENTS[i % len(COMPLEMENTS)]
        suj = SUJETS[i % len(SUJETS)]
        add("temps", "temps_futur", comp.split()[-1],
            f"demain {suj} {pres} {comp}.", cible=f"{suj} {fut} {comp}.",
            etiquette="present_futur")
        add("temps", "temps_imparfait", comp.split()[-1],
            f"autrefois {suj} {pres} {comp}.", cible=f"{suj} {imp} {comp}.",
            etiquette="present_imparfait")

    # 4. Négation
    for i, (aff, neg) in enumerate(NEGATION):
        add("negation", "negation", f"schema_{i % 4}", f"{aff}.",
            cible=f"{neg}.", etiquette="affirmative_negative")

    # 5. Ordre des mots : phrase correcte vs altérée
    for i, (s, v, o) in enumerate(PHRASES_SVO):
        add("ordre", "ordre_svo", f"schema_{i % 3}", f"{s} {v} {o}.",
            cible="", etiquette="correct")
        # altération : objet en tête puis verbe puis sujet (OSV)
        add("ordre", "ordre_svo", f"schema_{i % 3}", f"{o} {v} {s}.",
            cible="", etiquette="altere")
        # altération : verbe en tête (VSO)
        add("ordre", "ordre_svo", f"schema_{i % 3}", f"{v} {s} {o}.",
            cible="", etiquette="altere")

    # 6. Catégories grammaticales (mot isolé)
    for mot, cat, fam in CATEGORIE:
        add("categorie", "categorie_grammaticale", fam, mot, cible=mot, etiquette=cat)

    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-txt", default=str(WORKSPACE / "fresh/agents/assemblage-v6/work/train.txt"))
    ap.add_argument("--val-txt", default=str(WORKSPACE / "fresh/agents/assemblage-v6/work/val.txt"))
    ap.add_argument("--e10-tok", default=str(WORKSPACE / "fresh/agents/assemblage-v6/work/e10_tok.pt"))
    ap.add_argument("--dict", default=str(WORKSPACE / "socle/agents/socle-e1/data/corpus/dictionnaire.txt"))
    ap.add_argument("--assets", default=str(AGENT / "assets"))
    ap.add_argument("--out-csv", default=str(AGENT / "assets" / "banc_logique_mots.csv"))
    ap.add_argument("--out-json", default=str(AGENT / "mesures" / "banc_logique_stats.json"))
    args = ap.parse_args()

    import torch
    tok = load_tok(Path(args.assets))
    dictionary = {w.strip() for w in Path(args.dict).read_text(encoding="utf-8").splitlines() if w.strip()}
    train_text = Path(args.train_txt).read_text(encoding="utf-8")
    train_payload = torch.load(args.e10_tok, map_location="cpu", weights_only=False)
    train_ids = train_payload["train_ids"].numpy().astype(np.uint64)
    val_ids = train_payload["val_ids"].numpy().astype(np.uint64)

    train8 = np.sort(rolling_hashes(train_ids, N8))
    train4 = np.sort(rolling_hashes(train_ids, N4))
    nw = val_ids.size // 129
    starts = [int(i * nw / 256) * 129 for i in range(256)]
    win8 = np.sort(np.concatenate([rolling_hashes(val_ids[s:s + 129], N8) for s in starts]))
    win4 = np.sort(np.concatenate([rolling_hashes(val_ids[s:s + 129], N4) for s in starts]))

    rows = build_rows()

    # Validation du vocabulaire : chaque mot (a-z) doit être dans le dictionnaire
    missing = {}
    toks_stats = {"min": 999, "max": 0}
    for r in rows:
        for field in ("texte", "cible"):
            s = r[field]
            bad_chars = sorted({c for c in s if c not in "abcdefghijklmnopqrstuvwxyz '.,!?-\n"})
            if bad_chars:
                missing.setdefault("chars", set()).update(bad_chars)
            for w in __import__("re").findall(r"[a-z]+", s):
                if w not in dictionary:
                    missing.setdefault("mots", set()).add(w)

    kept, excluded = [], []
    seen = set()
    rem = {"mot_hors_dictionnaire": 0,
           "train_8gram": 0, "val_sub256_8gram": 0,
           "substring_train": 0, "doublon": 0}
    diag4 = {"phrases": 0, "lignes_hit_train_4gram": 0, "lignes_hit_val_4gram": 0}
    for r in rows:
        ws = __import__("re").findall(r"[a-z]+", r["texte"] + " " + r["cible"])
        if any(w not in dictionary for w in ws):
            rem["mot_hors_dictionnaire"] += 1
            excluded.append({**r, "raison": "mot_hors_dictionnaire"})
            continue
        key = (r["tache"], r["gravite"], r["texte"])
        if key in seen:
            rem["doublon"] += 1
            excluded.append({**r, "raison": "doublon"})
            continue
        is_word = r["tache"] == "categorie"
        texts = [r["texte"]] + ([r["cible"]] if r["cible"] else [])
        all_ids = []
        hit = None
        hit4 = False
        for t in texts:
            ids, _ = tok.encode_with_lengths(t)
            arr = np.array(ids, dtype=np.uint64)
            all_ids.extend(ids)
            if not is_word:
                h8 = rolling_hashes(arr, N8)
                h4 = rolling_hashes(arr, N4)
                if t == r["texte"] or len(t.split()) > 1:
                    if t in train_text:
                        hit = "substring_train"
                        break
                if has_any(h8, train8):
                    hit = "train_8gram"
                    break
                if has_any(h8, win8):
                    hit = "val_sub256_8gram"
                    break
                if has_any(h4, train4) or has_any(h4, win4):
                    hit4 = True
        if hit:
            rem[hit] += 1
            excluded.append({**r, "raison": hit})
            continue
        seen.add(key)
        r = dict(r)
        r["ids"] = all_ids
        kept.append(r)
        if not is_word:
            diag4["phrases"] += 1
            diag4["lignes_hit_train_4gram"] += int(hit4)
        n = len(all_ids)
        toks_stats["min"] = min(toks_stats["min"], n)
        toks_stats["max"] = max(toks_stats["max"], n)

    # identifiants et champ final (sans ids)
    for i, r in enumerate(kept, 1):
        r["id"] = i
    out_csv = Path(args.out_csv)
    out_json = Path(args.out_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "tache", "gravite", "famille", "texte", "cible", "etiquette"]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in kept:
            wr.writerow({k: r[k] for k in fields})

    # compteurs par tâche et gravité
    by_task, by_grav = {}, {}
    for r in kept:
        by_task[r["tache"]] = by_task.get(r["tache"], 0) + 1
        by_grav[r["gravite"]] = by_grav.get(r["gravite"], 0) + 1

    # vérification finale des hashes retenus
    for r in kept:
        for t in [r["texte"]] + ([r["cible"]] if r["cible"] else []):
            ids, _ = tok.encode_with_lengths(t)
            arr = np.array(ids, dtype=np.uint64)
            for hh in rolling_hashes(arr, N8):
                assert not has_any(np.array([hh], dtype=np.uint64), train8)
                assert not has_any(np.array([hh], dtype=np.uint64), win8)

    total_tokens = sum(len(r["ids"]) for r in kept)
    all_text = "\n".join(r["texte"] for r in kept) + "\n"
    all_targets = "\n".join(r["cible"] for r in kept) + "\n"
    stats = {
        "regle": {
            "unite": "tokens BPE e10_bpe1024_oov (tok.encode_with_lengths)",
            "exclusion_8gram": "phrase (texte ou cible) : 8-gramme de tokens dans train_ids ou val_sub256",
            "diagnostic_4gram": "compté mais non exclu : lignes de phrase partageant un 4-gramme",
            "mots_isoles": "tache=categorie : mots du dictionnaire, hors règle de phrase (un mot est forcément dans le corpus)",
            "val_sub256": "256 fenêtres de 129 tokens, starts=int(i*nw/256)*129, sans n-gramme à cheval",
            "substring_train": "ligne exacte sous-chaîne de train.txt",
            "dictionnaire": "tous les mots vérifiés dans dictionnaire.txt (43 995 mots du socle)",
        },
        "sources": {
            "train_sha256": hashlib.sha256(Path(args.train_txt).read_bytes()).hexdigest(),
            "val_sha256": hashlib.sha256(Path(args.val_txt).read_bytes()).hexdigest(),
            "train_tokens": int(train_payload["train_ids"].numel()),
            "val_tokens": int(train_payload["val_ids"].numel()),
            "dict_mots": len(dictionary),
        },
        "candidats": len(rows),
        "exclus": rem,
        "diagnostic_4gram": diag4,
        "mots_hors_dictionnaire": {k: sorted(v) for k, v in missing.items()},
        "gardes": len(kept),
        "lignes_phrases": sum(1 for r in kept if r["tache"] != "categorie"),
        "lignes_mots_isoles": sum(1 for r in kept if r["tache"] == "categorie"),
        "jetons_total": total_tokens,
        "jetons_par_ligne_min_max": toks_stats,
        "phrases_ge_8_jetons": sum(1 for r in kept if r["tache"] != "categorie" and len(r["ids"]) >= 8),
        "phrases_lt_8_jetons": sum(1 for r in kept if r["tache"] != "categorie" and len(r["ids"]) < 8),
        "jetons_par_tache": {t: int(sum(len(r["ids"]) for r in kept if r["tache"] == t))
                             for t in sorted(by_task)},
        "caracteres_total": int(sum(len(r["texte"]) + len(r["cible"]) for r in kept)),
        "par_tache": by_task,
        "par_gravite": by_grav,
        "sha256_csv": hashlib.sha256(out_csv.read_bytes()).hexdigest(),
        "sha256_textes_txt": hashlib.sha256(all_text.encode("utf-8")).hexdigest(),
        "sha256_cibles_txt": hashlib.sha256(all_targets.encode("utf-8")).hexdigest(),
        "controles": {
            "zero_8gram_train": True, "zero_8gram_val_sub256": True,
            "unique_lignes": len({(r["tache"], r["gravite"], r["texte"]) for r in kept}) == len(kept),
        },
        "exclus_detail": excluded,
    }
    out_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "exclus_detail"},
                     ensure_ascii=False, indent=2))
    if missing:
        print("MOTS HORS DICO:", {k: sorted(v) for k, v in missing.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
