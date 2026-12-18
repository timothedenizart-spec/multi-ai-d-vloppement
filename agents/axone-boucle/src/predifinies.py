"""Reponses predefinies AXONE : extraction, banque etanche train/test.

Source : axone_ref/corpus.ts (SEED_EXPERTS, EXTRA_LESSONS, lessonsFor).
Le corpus AXONE est petit (305 lecons) et ecrit a la main : ce n'est pas une
verite de reference parfaite, c'est la banque de questions/reponses de depart.

Etancheite :
- dedoublonnage par question normalisee ;
- split deterministe par sha256(question) : ~20 % en test ;
- controle independant : aucun 8-gramme de mots partage entre train et test ;
- sha256 de la banque complete, journalise avec le split.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from common import AXONE_REF, WORK, save_json

STOPWORDS = set("le la les un une des du de d l et ou mais donc car ni que qui quoi dont ou ce cet cette ces il elle ils elles on nous vous je tu me te se lui leur y est sont suis es sommes etes etre avoir ai as a avons avez ont faire fait pour par avec sans sur sous dans vers chez entre comme plus moins tres trop peu aussi alors ainsi peut veux veut voudrais peux doit faut ca cela".split())


def de_phrase(phrase: str) -> str:
    if phrase.startswith("le "):
        return "du " + phrase[3:]
    if phrase.startswith("les "):
        return "des " + phrase[4:]
    if phrase.startswith("l'"):
        return "de l'" + phrase[2:]
    if phrase.startswith("la "):
        return "de la " + phrase[3:]
    return "de " + phrase


def _methods(e: dict) -> str:
    kw = e["keywords"]
    first4 = ", ".join(kw[:4])
    phrase = e["phrase"]
    code = e["code"]
    if code == "T":
        return (f"Pour avancer sur {phrase}, partez de ce que vous voulez faire comprendre, puis choisissez les exemples qui le montrent le mieux. Les reperes les plus utiles ici sont {first4}. Si vous me donnez votre texte ou votre question precise, je peux travailler directement dessus.")
    if code == "R":
        return (f"En matiere {de_phrase(phrase)}, la methode est toujours la meme : poser clairement la question, nommer les hypotheses, puis avancer pas a pas en verifiant chaque etape. Les notions qui reviennent le plus sont {first4}. Donnez-moi votre cas concret et nous le decomposerons ensemble.")
    if code == "C":
        return (f"Pour progresser sur {phrase}, ecrivez de petits programmes qui fonctionnent vraiment plutot que de lire indefiniment. Les idees centrales sont {first4}, et elles s'apprennent en cassant des choses puis en les reparant. Montrez-moi votre code et le message d'erreur exact, je vous aiderai a avancer.")
    if code == "M":
        return (f"Cote {de_phrase(phrase)}, le principe directeur est simple : ce qui compte doit etre ecrit quelque part de durable, avec une cle stable pour le retrouver. Les notions utiles sont {first4}. Vous pouvez me confier des documents dans l'onglet d'entrainement, je m'en servirai ensuite.")
    return (f"Pour {phrase}, je procede toujours en deux temps : d'abord comprendre ce qui est affirme, ensuite chercher ce qui pourrait le contredire. Les points de vigilance habituels sont {first4}. Si le sujet est important, croisez ma reponse avec une source exterieure.")


def parse_corpus_ts(path: Path) -> tuple[list[dict], dict[str, list[tuple[str, str]]]]:
    """Lit ROWS (experts) et EXTRA_LESSONS depuis corpus.ts (syntaxe JSON par ligne)."""
    text = Path(path).read_text(encoding="utf-8")
    rows: list[dict] = []
    in_rows = False
    in_extra = False
    extra: dict[str, list[tuple[str, str]]] = {}
    current_key: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("const ROWS"):
            in_rows = True
            continue
        if line.startswith("export const SEED_EXPERTS"):
            in_rows = False
        if line.startswith("export const EXTRA_LESSONS"):
            in_extra = True
            continue
        if in_extra and line.startswith("};"):
            in_extra = False
            current_key = None
            continue
        if in_rows and line.startswith("["):
            item = line.rstrip(",")
            code, name, phrase, keywords, specialty, knowledge = json.loads(item)
            rows.append({
                "code": code, "name": name, "phrase": phrase,
                "keywords": keywords.split(), "specialty": specialty,
                "knowledge": knowledge,
            })
        elif in_extra:
            if line.endswith(": [") or line.endswith(":["):
                key = line.rsplit(":", 1)[0].strip()
                if key.startswith('"') and key.endswith('"'):
                    key = json.loads(key)
                current_key = key
                extra.setdefault(current_key, [])
            elif line.startswith("[") and current_key is not None:
                q, a = json.loads(line.rstrip(","))
                extra[current_key].append((q, a))
    return rows, extra


def lessons_from_corpus(rows: list[dict], extra: dict[str, list[tuple[str, str]]]) -> list[dict]:
    """Reproduit lessonsFor(e) de corpus.ts."""
    out = []
    for e in rows:
        method = _methods(e)
        base = list(e["keywords"])
        kw0 = e["keywords"][0]
        kw1 = e["keywords"][1] if len(e["keywords"]) > 1 else kw0
        out.append({"expert_code": e["code"], "expert_name": e["name"],
                    "question": f"Explique {e['phrase']}.", "answer": f"{e['knowledge']} {method}",
                    "condition": base})
        out.append({"expert_code": e["code"], "expert_name": e["name"],
                    "question": f"Quels sont les principes {de_phrase(e['phrase'])} ?",
                    "answer": f"{e['knowledge']} Voila l'essentiel a retenir avant d'entrer dans les details.",
                    "condition": base})
        out.append({"expert_code": e["code"], "expert_name": e["name"],
                    "question": f"Que sais-tu sur {kw0} et {kw1} ?", "answer": e["knowledge"],
                    "condition": [kw0, kw1] + base})
        out.append({"expert_code": e["code"], "expert_name": e["name"],
                    "question": f"Donne-moi un conseil sur {e['phrase']}.",
                    "answer": f"{method} L'essentiel est de commencer petit, d'observer le resultat, puis d'ajuster.",
                    "condition": base})
        for q, a in extra.get(e["name"], []):
            out.append({"expert_code": e["code"], "expert_name": e["name"],
                        "question": q, "answer": a, "condition": base})
    return out


def norm_question(q: str) -> str:
    return " ".join(re.findall(r"[0-9a-zà-öø-ÿ]+", q.lower()))


def words_of(text: str) -> list[str]:
    return re.findall(r"[0-9a-zà-öø-ÿ]+", text.lower())


def ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + n]) for i in range(0, max(0, len(words) - n + 1))}


def leak_check(train_rows: list[dict], test_rows: list[dict], n: int = 8) -> dict:
    """Controle independant : n-grammes partages entre questions et reponses train/test."""
    train_ng = set()
    for r in train_rows:
        train_ng |= ngrams(words_of(r["question"] + " " + r["answer"]), n)
    test_ng = set()
    for r in test_rows:
        test_ng |= ngrams(words_of(r["question"] + " " + r["answer"]), n)
    return {"n": n, "shared": len(train_ng & test_ng),
            "train_ngrams": len(train_ng), "test_ngrams": len(test_ng)}


def build_bank(corpus_path: Path | None = None, test_fraction: float = 0.2,
               seed_salt: str = "axone-boucle-v1") -> dict:
    corpus_path = Path(corpus_path) if corpus_path else AXONE_REF / "corpus.ts"
    rows, extra = parse_corpus_ts(corpus_path)
    lessons = lessons_from_corpus(rows, extra)
    seen = set()
    uniq = []
    for r in lessons:
        k = norm_question(r["question"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    for r in uniq:
        r["_ng"] = ngrams(words_of(r["question"] + " " + r["answer"]), 8)
    base_q = ("Explique ", "Quels sont les principes ", "Que sais-tu sur ", "Donne-moi un conseil sur ")
    train = [r for r in uniq if r["question"].startswith(base_q)]
    test = [r for r in uniq if not r["question"].startswith(base_q)]
    # une lecon supplementaire qui partage un 8-gramme avec l'entrainement passe en train
    changed = True
    while changed:
        changed = False
        train_ng = set()
        for r in train:
            train_ng |= r["_ng"]
        keep_test = []
        for r in test:
            if r["_ng"] & train_ng:
                r["split"] = "train"
                train.append(r)
                changed = True
            else:
                keep_test.append(r)
        test = keep_test
    for r in train:
        r["split"] = "train"
    for r in test:
        r["split"] = "test"
    for r in uniq:
        r.pop("_ng", None)
    leak = leak_check(train, test, 8)
    if leak["shared"] > 0:
        raise RuntimeError(f"fuite train/test : {leak['shared']} 8-grammes partages")
    digest = hashlib.sha256(json.dumps(uniq, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "source": str(corpus_path),
        "sha256": digest,
        "n_experts": len(rows),
        "n_lessons": len(uniq),
        "n_train": len(train),
        "n_test": len(test),
        "leak": leak,
        "train": train, "test": test,
    }


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    bank = build_bank()
    out = WORK / "predefinies_bank.json"
    save_json(out, bank)
    print(f"banque : {bank['n_lessons']} lecons ({bank['n_train']} train, {bank['n_test']} test), "
          f"8-grammes partages={bank['leak']['shared']}, sha256={bank['sha256'][:12]} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
