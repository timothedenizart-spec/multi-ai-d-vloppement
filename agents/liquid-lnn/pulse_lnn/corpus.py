"""Génération du corpus français synthétique et des jeux de la tâche de décision.

Corpus : documents courts, chacun dans UN thème. Les mots de contenu viennent du
lexique du thème → une dépendance à longue portée existe (retrouver le thème), mais
l'identité exacte des mots reste imprévisible (entropie réelle → BPC non nulle).

Tâche de décision : étant donnée une phrase, dire si un mot de contenu a été remplacé
par un mot d'un AUTRE thème (« mot incohérent injecté »). Label binaire par phrase.

Pour que la tâche soit apprenable en principe, les lexiques de contenu sont rendus
DISJOINTS entre thèmes (`_content_words` filtre les mots partagés) et chaque phrase
contient au moins 4 mots de contenu du thème. Une phrase incohérente a donc ~4 mots
d'un thème et 1 mot d'un autre : le signal est un désaccord de thème, pas un mot-clé.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .french_lexicon import (
    CONNECTORS,
    DETERMINERS,
    SUBJECTS,
    TIME,
    TOPIC_NAMES,
    TOPICS,
)


def _content_words() -> dict[str, list[str]]:
    """Mots de contenu par thème, sans les mots présents dans plusieurs thèmes."""
    counts: dict[str, int] = {}
    for t in TOPIC_NAMES:
        for w in TOPICS[t]["nouns"] + TOPICS[t]["verbs"]:
            counts[w] = counts.get(w, 0) + 1
    return {t: [w for w in TOPICS[t]["nouns"] + TOPICS[t]["verbs"] if counts[w] == 1]
            for t in TOPIC_NAMES}


CONTENT = _content_words()
_CONTENT_SET = {t: set(v) for t, v in CONTENT.items()}


def _nou(topic: str) -> str:
    """Groupe nominal du thème : déterminant + nom (+ adjectif parfois)."""
    head = f"{random.choice(DETERMINERS)} {random.choice(TOPICS[topic]['nouns'])}"
    if random.random() < 0.3:
        head += f" {random.choice(TOPICS[topic]['adjs'])}"
    return head


def _phrase(topic: str) -> str:
    """Phrase à 4-6 mots de contenu, tous du thème `topic`."""
    t = TOPICS[topic]
    subj = random.choice(SUBJECTS)
    verb = random.choice(t["verbs"])
    place = random.choice(t["places"])
    pattern = random.random()
    if pattern < 0.22:
        text = (f"{subj} {verb} {_nou(topic)} avec {_nou(topic)} dans {place}, "
                f"{random.choice(CONNECTORS)} {verb} {_nou(topic)}.")
    elif pattern < 0.42:
        text = (f"{random.choice(TIME)}, {subj} {verb} {_nou(topic)} et {_nou(topic)} "
                f"dans {place}, puis {verb} {_nou(topic)}.")
    elif pattern < 0.60:
        text = (f"quand {_nou(topic)} arrive, {subj} {verb} {_nou(topic)} {random.choice(t['adjs'])} "
                f"avec {_nou(topic)} dans {place}.")
    elif pattern < 0.78:
        text = (f"{_nou(topic)} reste {random.choice(t['adjs'])} : {subj} {verb} "
                f"{_nou(topic)}, {verb} {_nou(topic)} et {verb} {_nou(topic)}.")
    elif pattern < 0.90:
        text = (f"{subj} {verb} {_nou(topic)} parce que {_nou(topic)} semble "
                f"{random.choice(t['adjs'])} et que {_nou(topic)} {verb} dans {place}.")
    else:
        text = (f"dans {place}, {subj} {verb} {_nou(topic)}, {random.choice(CONNECTORS)} "
                f"{_nou(topic)} {verb} {_nou(topic)} {random.choice(t['adjs'])}.")
    return text


def document(topic: str, n_phrases: int) -> str:
    return " ".join(_phrase(topic) for _ in range(n_phrases))


def build_corpus(n_docs: int, seed: int, min_s: int = 2, max_s: int = 6) -> str:
    rng_state = random.getstate()
    random.seed(seed)
    parts = []
    for _ in range(n_docs):
        topic = random.choice(TOPIC_NAMES)
        parts.append(document(topic, random.randint(min_s, max_s)))
    random.setstate(rng_state)
    return "\n".join(parts)


# --------------------------------------------------------------------------------------
# Tâche de décision : détection de mot incohérent
# --------------------------------------------------------------------------------------

@dataclass
class DecisionExample:
    tokens: list[int]  # ids BPE (remplis après tokenisation)
    text: str
    label: int  # 1 = contient un mot injecté incohérent, 0 = cohérent
    injected_pos: int  # index du mot (en mots, pas en tokens), -1 si aucun
    injected_word: str = ""  # forme de surface du mot injecté
    meta: dict = field(default_factory=dict)


def _inject(topic: str) -> tuple[str, int, str]:
    """Phrase du thème `topic` avec un mot de contenu remplacé par un mot d'un autre
    thème. Retourne (texte, index du mot injecté, mot injecté)."""
    other = random.choice([t for t in TOPIC_NAMES if t != topic])
    text = _phrase(topic)
    words = text.split(" ")
    candidates = [i for i, w in enumerate(words)
                  if w.strip(".,:;").lower() in _CONTENT_SET[topic]
                  and i < len(words) - 1]  # jamais le dernier mot (ponctuation)
    if not candidates:
        return text, -1, ""
    pos = random.choice(candidates)
    words[pos] = random.choice(CONTENT[other])
    return " ".join(words), pos, words[pos]


def build_decision(n: int, seed: int, coherent_ratio: float = 0.5) -> list[DecisionExample]:
    """Phrase de contexte (thème T) suivie d'une phrase-sonde qui introduit un mot.

    Label 1 = le mot de la sonde ne vient PAS du thème du contexte (« mot incohérent
    injecté »). Le label est 50/50 et n'est pas décidable depuis le mot seul (chaque
    mot apparaît autant en cohérent qu'en incohérent) : il faut retenir le thème du
    contexte. C'est la version « décision locale en fin de phrase » — la version
    « un mot remplacé au milieu » a été essayée et reste au hasard (voir DESIGN).
    """
    random.seed(seed)
    out: list[DecisionExample] = []
    for i in range(n):
        topic = random.choice(TOPIC_NAMES)
        off_theme = (i % 100) < int(coherent_ratio * 100)
        other = random.choice([t for t in TOPIC_NAMES if t != topic])
        word = random.choice(CONTENT[other if off_theme else topic])
        context = _phrase(topic)
        subj = random.choice(SUBJECTS)
        verb = random.choice(TOPICS[topic]["verbs"])
        probe = f"{subj} {verb} le {word}."
        out.append(DecisionExample(tokens=[], text=f"{context} {probe}",
                                   label=1 if off_theme else 0,
                                   injected_pos=-1, injected_word=word,
                                   meta={"topic": topic, "probe": probe}))
    return out
