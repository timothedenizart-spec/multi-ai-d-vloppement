"""Couches 2 et 3 : requete Wikipedia (API MediaWiki) et selection de page.

- La requete est construite a partir des mots de la demande (sans mots vides).
- La recherche appelle l'API MediaWiki (action=query&list=search).
- Le texte de la page vient du resume REST (extrait court). Chaque extrait est
  mis en cache localement avec l'URL, la date et le sha256 du texte.
- La selection classe les candidats par recouvrement mots-cles (titre + resume)
  et journalise le score et la raison.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

STOPWORDS = {
    "le", "la", "les", "un", "une", "des", "de", "du", "d", "l", "et", "est", "a",
    "au", "aux", "en", "dans", "sur", "pour", "par", "avec", "sans", "que", "qui",
    "quoi", "quel", "quelle", "quels", "quelles", "comment", "pourquoi", "quand",
    "ou", "ce", "cet", "cette", "ces", "il", "elle", "ils", "elles", "on", "nous",
    "vous", "je", "tu", "ne", "pas", "plus", "se", "sa", "son", "ses", "mon", "ma",
    "mes", "the", "of", "and", "or", "is", "are", "was", "were", "to", "in", "on",
    "for", "with", "what", "who", "how", "why", "when", "where", "which", "an",
}
WORD_RE = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ]+", re.UNICODE)


def tokenize_words(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text or "")]


def build_query(question: str, max_terms: int = 8) -> str:
    terms = [w for w in tokenize_words(question) if w not in STOPWORDS and len(w) > 1]
    seen, out = set(), []
    for w in terms:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return " ".join(out[:max_terms])


def _get_json(url: str, timeout: float = 10.0, retries: int = 4) -> dict:
    import time
    req = urllib.request.Request(url, headers={"User-Agent": "PULSE-wiki-couches/1.0 (local research)"})
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except urllib.error.URLError as exc:
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
        except json.JSONDecodeError as exc:
            # reponse vide ou page HTML (limite de debit) : on reessaie
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


class WikipediaClient:
    """Client avec cache local : cache d'abord, reseau si absent."""

    def __init__(self, cache_dir: Path, lang: str = "fr", timeout: float = 10.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lang = lang
        self.timeout = timeout
        self.network_calls = 0

    # ---- cache ----
    def _cache_path(self, kind: str, key: str) -> Path:
        h = hashlib.sha256(f"{self.lang}|{kind}|{key}".encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{kind}_{h}.json"

    def _cache_get(self, kind: str, key: str) -> dict | None:
        p = self._cache_path(kind, key)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def _cache_put(self, kind: str, key: str, obj: dict) -> None:
        p = self._cache_path(kind, key)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)

    # ---- recherche ----
    def _search_once(self, query: str, limit: int) -> dict:
        qs = urllib.parse.urlencode({
            "action": "query", "list": "search", "srsearch": query,
            "srlimit": str(limit), "format": "json", "utf8": "1",
        })
        url = f"https://{self.lang}.wikipedia.org/w/api.php?{qs}"
        data = _get_json(url, timeout=self.timeout)
        self.network_calls += 1
        hits = data.get("query", {}).get("search", [])
        return {
            "url": url,
            "fetched_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "lang": self.lang,
            "query": query,
            "results": [
                {"title": h.get("title", ""), "pageid": h.get("pageid"),
                 "snippet": re.sub(r"<[^>]+>", "", h.get("snippet", ""))}
                for h in hits
            ],
        }

    def search(self, query: str, limit: int = 5) -> dict:
        key = f"{query}|{limit}"
        cached = self._cache_get("search", key)
        if cached is not None and cached.get("results"):
            cached = dict(cached)
            cached["from_cache"] = True
            return cached
        # requete complete, puis repli sur des requetes plus courtes si 0 resultat
        terms = [w for w in query.split() if w]
        candidates = [query]
        if len(terms) > 2:
            candidates += [" ".join(terms[:2]), terms[0], terms[-1]]
        obj = {"url": "", "results": [], "query": query}
        for q_try in candidates:
            obj = self._search_once(q_try, limit)
            if obj["results"]:
                break
        if obj["results"]:
            self._cache_put("search", key, obj)
        out = dict(obj)
        out["from_cache"] = False
        return out

    # ---- resume de page ----
    def summary(self, title: str) -> dict:
        cached = self._cache_get("page", title)
        if cached is not None:
            out = dict(cached)
            out["from_cache"] = True
            return out
        encoded = urllib.parse.quote(title.replace(" ", "_"), safe="")
        url = f"https://{self.lang}.wikipedia.org/api/rest_v1/page/summary/{encoded}"
        data = _get_json(url, timeout=self.timeout)
        self.network_calls += 1
        text = data.get("extract") or ""
        obj = {
            "url": url,
            "fetched_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "lang": self.lang,
            "title": data.get("title", title),
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "chars": len(text),
        }
        self._cache_put("page", title, obj)
        out = dict(obj)
        out["from_cache"] = False
        return out


def score_page(question_terms: list[str], title: str, text: str) -> dict:
    q = set(question_terms)
    t_terms = set(tokenize_words(title))
    b_terms = set(tokenize_words(text))
    title_hits = len(q & t_terms)
    body_hits = len(q & b_terms)
    denom = max(1, len(q))
    score = 0.6 * (title_hits / denom) + 0.4 * min(1.0, body_hits / denom)
    return {
        "score": round(score, 6),
        "title_hits": sorted(q & t_terms),
        "body_hits": sorted(q & b_terms),
        "reason": f"{title_hits}/{denom} mots dans le titre, {body_hits}/{denom} dans le resume",
    }


def rank_and_select(question: str, search_results: list[dict],
                    summary_fn, exclude_titles: set[str] | None = None) -> dict:
    """Classe les candidats (titre + resume) et choisit le meilleur non deja vu."""
    exclude = {t.lower() for t in (exclude_titles or set())}
    terms = tokenize_words(question)
    ranking = []
    for hit in search_results:
        title = hit.get("title", "")
        if not title:
            continue
        if title.lower() in exclude:
            ranking.append({"title": title, "skipped": "deja_vue"})
            continue
        page = summary_fn(title)
        sc = score_page(terms, page.get("title", title), page.get("text", ""))
        ranking.append({"title": title, "page_sha256": page.get("sha256"), **sc})
    usable = [r for r in ranking if "score" in r and (r.get("title", "").lower() not in exclude)]
    usable.sort(key=lambda r: (-r["score"], r["title"]))
    best = usable[0]["title"] if usable else None
    return {"question": question, "ranking": ranking, "selected": best}
