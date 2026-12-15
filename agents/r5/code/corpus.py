#!/usr/bin/env python3
"""Construit les decoupages du corpus (Project Gutenberg FR) + empreintes SHA-256.

Decoupage par LIVRE : aucun caractere de validation n'appartient a un livre
utilise pour l'entrainement.
  TRAIN  1 000 000 car. : Les Miserables T1 (Hugo) + debut des Trois Mousquetaires
  TUNE      20 000 car. : suite des Trois Mousquetaires (reglage de lambda)
  LEAK     100 000 car. : encore la suite des Trois Mousquetaires (meme livre,
                          position tenue a l'ecart : temoin de memorisation)
  VAL      100 000 car. : Le rouge et le noir (Stendhal), livre jamais vu
  SHIFT    100 000 car. : Vingt mille lieues sous les mers (Verne), registre eloigne
  UNSEEN   100 000 car. : Madame Bovary (Flaubert), livre jamais vu, non regarde
"""
import hashlib
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"
SPLITS = ROOT / "splits"

BOOKS = {
    "mis": ("pg17489.txt", "Les Miserables T1 (Fantine), Hugo, 1862"),
    "dumas": ("pg13951.txt", "Les trois mousquetaires, Dumas, 1844"),
    "stendhal": ("pg798.txt", "Le rouge et le noir, Stendhal, 1830"),
    "verne": ("pg5097.txt", "Vingt mille lieues sous les mers, Verne, 1870"),
    "flaubert": ("pg14155.txt", "Madame Bovary, Flaubert, 1857"),
}


def strip_gutenberg(raw: bytes) -> bytes:
    start = re.search(rb"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", raw)
    end = re.search(rb"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", raw)
    body = raw[start.end() if start else 0:(end.start() if end else len(raw))]
    body = body.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    body = b"\n".join(line.rstrip() for line in body.split(b"\n"))
    body = re.sub(rb"\n{3,}", b"\n\n", body)
    return body.strip() + b"\n"


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    SPLITS.mkdir(parents=True, exist_ok=True)
    texts, raw_hashes = {}, {}
    for key, (fname, desc) in BOOKS.items():
        p = CORPUS / fname
        texts[key] = strip_gutenberg(p.read_bytes())
        raw_hashes[fname] = sha256(p)
        print(f"{fname:14s} {desc:45s} {len(texts[key]):>9,d} octets utiles")

    n_train = 1_000_000
    mis = texts["mis"]
    dumas = texts["dumas"]
    take_mis = min(len(mis), n_train)
    out = {}

    def cut(name, blob):
        p = SPLITS / f"{name}.txt"
        p.write_bytes(blob)
        return {"file": f"splits/{name}.txt", "chars": len(blob), "sha256": sha256(p)}

    train = mis[:take_mis] + dumas[: n_train - take_mis]
    out["train"] = cut("train", train)

    off = len(train)
    out["tune"] = cut("tune", dumas[off:off + 20_000])
    off += 20_000
    out["leak"] = cut("leak", dumas[off:off + 100_000])

    for name, key in (("val", "stendhal"), ("shift", "verne"), ("unseen", "flaubert")):
        out[name] = cut(name, texts[key][20_000:120_000])

    manifest = {
        "note": "decoupage par livre ; train = Hugo + Dumas, tests = livres entiers jamais vus",
        "raw_sha256": raw_hashes,
        "books": {k: {"file": f"corpus/{v[0]}", "desc": v[1]} for k, v in BOOKS.items()},
        "splits": out,
    }
    (ROOT / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    for k, v in out.items():
        print(f"{k:7s} {v['chars']:>9,d} car. sha256={v['sha256'][:16]}...")
    print("val/stendhal overlap train?", _overlap(out, ROOT))


def _overlap(out, root):
    tr = (root / "splits/train.txt").read_bytes()
    worst = 0
    for name in ("val", "shift", "unseen", "tune", "leak"):
        blob = (root / f"splits/{name}.txt").read_bytes()
        # plus long prefixe commun (approx : 200 premiers caracteres)
        worst = max(worst, int(blob[:200] in tr))
    return bool(worst)


if __name__ == "__main__":
    main()
