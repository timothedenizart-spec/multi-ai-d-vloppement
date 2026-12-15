"""Download French public-domain books from Project Gutenberg into data/corpus/."""

import os
import re
import sys
import urllib.request

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "corpus")
UA = {"User-Agent": "pulse-research/0.1 (local experiment)"}
FALLBACK_IDS = [17489, 4650, 14155, 13733, 17989, 16384, 23800, 19647]


def get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def french_ids(limit=60):
    try:
        html = get("https://www.gutenberg.org/browse/languages/fr")
    except Exception as e:  # network hiccup -> fallback list
        print("browse failed:", e)
        return FALLBACK_IDS
    ids = [int(x) for x in re.findall(r'/ebooks/(\d+)', html)]
    seen, out = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    print(f"catalog: {len(out)} french ebook ids")
    return out[:limit] + FALLBACK_IDS


def main(target_chars=4_500_000, max_books=14):
    os.makedirs(OUT, exist_ok=True)
    total, kept = 0, 0
    for book_id in french_ids():
        if total >= target_chars or kept >= max_books:
            break
        path = os.path.join(OUT, f"pg{book_id}.txt")
        if os.path.exists(path):
            n = os.path.getsize(path)
            total += n
            kept += 1
            print(f"keep {book_id} cached {n/1e3:.0f} kB")
            continue
        url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
        try:
            text = get(url)
        except Exception as e:
            print(f"skip {book_id}: {e}")
            continue
        head = text[:4000]
        m = re.search(r"Language:\s*(\S+)", head)
        if not m or not m.group(1).lower().startswith("fr"):
            print(f"skip {book_id}: language {m.group(1) if m else '?'}")
            continue
        if len(text) < 60_000:
            print(f"skip {book_id}: too short")
            continue
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        total += len(text)
        kept += 1
        print(f"keep {book_id} {len(text)/1e3:.0f} kB (total {total/1e6:.2f} M chars)")
    print(f"done: {kept} books, {total/1e6:.2f} M chars in {OUT}")
    return 0 if kept >= 3 else 1


if __name__ == "__main__":
    sys.exit(main(*[int(a) for a in sys.argv[1:]]))
