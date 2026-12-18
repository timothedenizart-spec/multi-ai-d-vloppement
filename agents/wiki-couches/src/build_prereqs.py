"""Construit les prerequis Wikipedia : questions.csv et le jeu etiquete sait / ne_sait_pas.

1. `wiki-work/questions.csv` : ~20 questions francaises dont la reponse est dans le
   resume Wikipedia francais. Chaque page est recuperee via l'API (cache local avec URL,
   date, sha256) et la reponse attendue est verifiee presente dans le texte.
2. `wiki-work/sait_pas_sait.csv` : chaque question est posee au modele de reference
   v6 (d), graine 0, en generation gloutonne courte (1 thread, calcul leger) ;
   etiquette `sait` si la reponse generee contient la reponse attendue (mot normalise),
   sinon `ne_sait_pas`. Le texte du modele et sa confiance sont journalises.

Usage : python src/build_prereqs.py
"""
from __future__ import annotations

import csv
import datetime
import re
import sys
import time
import unicodedata
from pathlib import Path

import torch

from common import AXONE_WORK, WORK, ensure_dirs, load_tokenizer, load_v6_model, save_json
from wiki_api import WikipediaClient, tokenize_words

# (question, titre de page fr, reponse attendue)
CANDIDATES = [
    ("Quelle est la capitale de la France ?", "Paris", "Paris"),
    ("Qui a construit la tour Eiffel ?", "Tour Eiffel", "Gustave Eiffel"),
    ("Quel fleuve traverse Paris ?", "Seine", "Seine"),
    ("Quelle est la langue officielle du Brésil ?", "Brésil", "portugais"),
    ("Quelle est la monnaie du Japon ?", "Japon", "yen"),
    ("Quelle est la planète la plus proche du Soleil ?", "Mercure (planète)", "Soleil"),
    ("Quel est le plus grand océan du monde ?", "Océan Pacifique", "Pacifique"),
    ("Qui a peint la Joconde ?", "La Joconde", "Léonard de Vinci"),
    ("Quelle est la capitale de l'Espagne ?", "Madrid", "Madrid"),
    ("Quelle est la capitale du Japon ?", "Tokyo", "Tokyo"),
    ("En quelle année a eu lieu la Révolution française ?", "Révolution française", "1789"),
    ("Quel est le symbole chimique de l'or ?", "Or", "Au"),
    ("Combien de côtés a un hexagone ?", "Hexagone", "six"),
    ("Quelle est la plus haute montagne du monde ?", "Everest", "Everest"),
    ("Qui a écrit Les Misérables ?", "Les Misérables", "Victor Hugo"),
    ("Quelle est la capitale de l'Italie ?", "Rome", "Rome"),
    ("Qu'est-ce que la photosynthèse ?", "Photosynthèse", "lumière"),
    ("Qui a découvert la pénicilline ?", "Pénicilline", "Fleming"),
    ("Quelle est la vitesse de la lumière ?", "Vitesse de la lumière", "299"),
    ("Quelle est la capitale du Canada ?", "Canada", "Ottawa"),
    ("Quel est le plus long fleuve de France ?", "Loire", "Loire"),
    ("Qui a inventé l'imprimerie en Europe ?", "Johannes Gutenberg", "Gutenberg"),
    ("Quelle est la capitale de l'Allemagne ?", "Berlin", "Berlin"),
    ("Quelle est la capitale du Royaume-Uni ?", "Londres", "Londres"),
    ("Quelle est la capitale de la Russie ?", "Moscou", "Moscou"),
    ("Quelle est la monnaie des États-Unis ?", "Dollar américain", "dollar"),
    ("Qui a écrit Roméo et Juliette ?", "Roméo et Juliette", "Shakespeare"),
    ("Quelle est la plus grande planète du Système solaire ?", "Jupiter (planète)", "Jupiter"),
    ("En quelle année l'homme a-t-il marché sur la Lune ?", "Apollo 11", "1969"),
    ("Quel océan se trouve entre l'Afrique et l'Australie ?", "Océan Indien", "Indien"),
]


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


@torch.no_grad()
def clean_for_socle(text: str) -> str:
    """Minuscules, sans accents, alphabet du socle (a-z, ponctuation, espaces)."""
    t = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii").lower()
    t = re.sub(r"[^a-z.,!?'\n ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def greedy_answer(model, tok, prompt: str, max_new_tokens: int = 12) -> tuple[str, float]:
    model.eval()
    ids, _ = tok.encode_with_lengths(clean_for_socle(prompt))
    ids = list(ids) or [0]
    out = []
    nlls = []
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-128:]], dtype=torch.long)
        logits = model(x)["logits"][0, -1]
        logp = torch.log_softmax(logits, dim=-1)
        nxt = int(logp.argmax())
        nlls.append(float(-logp[nxt]))
        ids.append(nxt)
        out.append(nxt)
    try:
        text = tok.decode(out)
    except Exception:
        text = " ".join(str(i) for i in out)
    return text.strip(), sum(nlls) / max(1, len(nlls))


def norm(s: str) -> str:
    return " ".join(tokenize_words(s))


def corpus_sait_examples(model, tok, limit: int = 24, max_sentences: int = 700,
                         budget_s: float = 300.0) -> list[dict]:
    """Exemples ou le modele repond juste : debut de phrase du corpus d'entrainement
    (val.txt puis train.txt), mot suivant attendu, verifie dans la generation gloutonne."""
    out = []
    seen_prompts = set()
    scanned = 0
    t_start = time.time()
    for name in ("val.txt", "train.txt"):
        path = AXONE_WORK / "data" / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        sentences = [s.strip() for s in re.split(r"[.!?\n]+", text) if s.strip()]
        for s in sentences:
            if len(out) >= limit or scanned >= max_sentences or (time.time() - t_start) > budget_s:
                break
            s_clean = clean_for_socle(s)
            words = s_clean.split()
            if len(words) < 12:
                continue
            scanned += 1
            hit = None
            for n_prompt in (10, 8):
                prompt = " ".join(words[:n_prompt]) + " "
                if prompt in seen_prompts:
                    continue
                expected = words[n_prompt]
                gen, conf = greedy_answer(model, tok, prompt, max_new_tokens=4)
                if expected in norm(gen).split():
                    hit = {"question": prompt, "expected_answer": expected, "label": "sait",
                           "model_answer": gen, "mean_neg_logprob": round(conf, 4),
                           "source": f"corpus_{name[:-4]}"}
                    break
            if hit is not None:
                seen_prompts.add(hit["question"])
                out.append(hit)
        if len(out) >= limit or scanned >= max_sentences or (time.time() - t_start) > budget_s:
            break
    return out


def build_questions(max_n: int = 24) -> list[dict]:
    client = WikipediaClient(WORK / "cache" / "wikipedia_fr", lang="fr")
    rows = []
    for question, title, expected in CANDIDATES:
        page = client.summary(title)
        present = norm(expected) in norm(page["text"]) if norm(expected) else False
        rows.append({
            "question": question, "expected_answer": expected, "page_title": page["title"],
            "page_url": page["url"], "page_sha256": page["sha256"],
            "fetched_at": page["fetched_at"], "expected_in_page": present,
            "from_cache": page.get("from_cache"), "chars_extract": page["chars"],
        })
    rows = [r for r in rows if r["expected_in_page"]][:max_n]
    return rows


def main() -> int:
    ensure_dirs()
    torch.set_num_threads(1)
    rows = build_questions()
    qpath = WORK / "questions.csv"
    fields = ["question", "expected_answer", "page_title", "page_url", "page_sha256",
              "fetched_at", "expected_in_page", "from_cache", "chars_extract"]
    with qpath.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"questions.csv : {len(rows)} questions verifiees -> {qpath}", flush=True)

    tok = load_tokenizer()
    model = load_v6_model(seed=0, weights="ref_v6")
    labels = []
    for r in rows:
        text, conf = greedy_answer(model, tok, r["question"])
        knew = norm(r["expected_answer"]) in norm(text)
        labels.append({
            "question": r["question"], "expected_answer": r["expected_answer"],
            "label": "sait" if knew else "ne_sait_pas",
            "model_answer": text, "mean_neg_logprob": round(conf, 4),
            "source": "wikipedia_question",
        })
        print(f"[label] {'sait' if knew else 'ne_sait_pas':11s} conf={conf:.2f} | {r['question'][:60]}",
              flush=True)
    extra = corpus_sait_examples(model, tok)
    for x in extra:
        print(f"[label] sait (corpus) conf={x['mean_neg_logprob']:.2f} | {x['question'][:60]}", flush=True)
    labels += extra
    lpath = WORK / "sait_pas_sait.csv"
    lfields = ["question", "expected_answer", "label", "model_answer", "mean_neg_logprob", "source"]
    with lpath.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=lfields)
        w.writeheader()
        w.writerows(labels)
    n_sait = sum(1 for x in labels if x["label"] == "sait")
    save_json(WORK / "labels_summary.json", {
        "updated": now(), "n": len(labels), "n_sait": n_sait, "n_ne_sait_pas": len(labels) - n_sait,
        "labeled_by": "generation gloutonne 12 jetons du modele ref_v6_s0, reponse attendue en mot normalise",
        "questions": str(qpath), "labels": str(lpath),
    })
    print(f"sait_pas_sait.csv : {len(labels)} lignes ({n_sait} sait, {len(labels) - n_sait} ne_sait_pas) -> {lpath}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
