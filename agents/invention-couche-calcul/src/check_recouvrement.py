"""Controle de recouvrement independant du banc Wikipedia.

Verifie, avec un code propre a ce dossier, contre train.txt + val.txt du worktree
sprint-ponts :
  - 0 phrase exacte (brute et espaces normalises) ;
  - 0 8-gramme de jetons BPE partage ;
  - 0 8-gramme de mots partage.
Verifie aussi les empreintes SHA-256 et les compteurs du banc, le recouvrement
croise wiki_ext / wiki_large, et le recouvrement des anciens bancs clean_* (qui
sont dans val.txt). Aucun chiffre de temps machine n'est ecrit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import torch

from common import (
    AGENT_DIR, ROOT, WIKI_PHRASES, load_clean_rows, load_tokenizer,
    resolve_work_root, save_json,
)

MASK = (1 << 64) - 1
BASE_A = 1_000_003
BASE_B = 1_000_033
POW_A7 = pow(BASE_A, 7, 1 << 64)
POW_B7 = pow(BASE_B, 7, 1 << 64)
WORD_RE = re.compile(r"[a-z0-9']+")


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def rolling_hashes(seq) -> set[int]:
    """Hachages 128 bits (deux bases 64 bits) des 8-grammes d'une sequence."""
    n = len(seq)
    if n < 8:
        return set()
    h1 = h2 = 0
    for x in seq[:8]:
        v = int(x) + 1
        h1 = (h1 * BASE_A + v) & MASK
        h2 = (h2 * BASE_B + v) & MASK
    out = {(h1 << 64) | h2}
    for i in range(8, n):
        v_out = int(seq[i - 8]) + 1
        v_in = int(seq[i]) + 1
        h1 = ((h1 - v_out * POW_A7) * BASE_A + v_in) & MASK
        h2 = ((h2 - v_out * POW_B7) * BASE_B + v_in) & MASK
        out.add((h1 << 64) | h2)
    return out


def words_to_ids(text: str, vocab: dict[str, int]) -> list[int]:
    ids = []
    for w in WORD_RE.findall(text.lower()):
        v = vocab.get(w)
        if v is None:
            v = len(vocab) + 1
            vocab[w] = v
        ids.append(v)
    return ids


def bench_stats(rows, tok, ref_sets, exact_ref, word_vocab, val_only=None):
    tok8_train, tok8_val, tok8_ref = ref_sets["tok8_train"], ref_sets["tok8_val"], ref_sets["tok8_union"]
    word8_train, word8_val, word8_ref = ref_sets["word8_train"], ref_sets["word8_val"], ref_sets["word8_union"]
    out = {
        "phrases": len(rows),
        "chars": 0, "tokens_total": 0, "tokens_eval": 0,
        "exact_raw_in_ref": 0, "exact_norm_in_ref": 0,
        "exact_raw_in_train": 0, "exact_raw_in_val": 0,
        "token8_grams_total": 0, "token8_grams_overlap_train_val": 0,
        "token8_phrases_overlap_train_val": 0,
        "word8_grams_total": 0, "word8_grams_overlap_train_val": 0,
        "word8_phrases_overlap_train_val": 0,
    }
    if val_only is not None:
        out.update({
            "token8_grams_overlap_val_only": 0,
            "token8_phrases_overlap_val_only": 0,
            "word8_grams_overlap_val_only": 0,
            "word8_phrases_overlap_val_only": 0,
        })
    tok8_union = set()
    word8_union = set()
    texts = []
    for r in rows:
        text = r["text"]
        texts.append(text)
        out["chars"] += len(text)
        if text in exact_ref["raw"]:
            out["exact_raw_in_ref"] += 1
        if normalize_ws(text) in exact_ref["norm"]:
            out["exact_norm_in_ref"] += 1
        if text.strip() in exact_ref["train"]:
            out["exact_raw_in_train"] += 1
        if text.strip() in exact_ref["val"]:
            out["exact_raw_in_val"] += 1

        ids, _ = tok.encode_with_lengths(text)
        out["tokens_total"] += len(ids)
        out["tokens_eval"] += max(len(ids) - 1, 0)
        h = rolling_hashes(ids)
        out["token8_grams_total"] += len(h)
        inter = h & tok8_ref
        if inter:
            out["token8_phrases_overlap_train_val"] += 1
            out["token8_grams_overlap_train_val"] += len(inter)
        if val_only is not None:
            inter_v = h & tok8_val
            if inter_v:
                out["token8_phrases_overlap_val_only"] += 1
                out["token8_grams_overlap_val_only"] += len(inter_v)
        tok8_union |= h

        wids = words_to_ids(text, word_vocab)
        hw = rolling_hashes(wids)
        out["word8_grams_total"] += len(hw)
        interw = hw & word8_ref
        if interw:
            out["word8_phrases_overlap_train_val"] += 1
            out["word8_grams_overlap_train_val"] += len(interw)
        if val_only is not None:
            interw_v = hw & word8_val
            if interw_v:
                out["word8_phrases_overlap_val_only"] += 1
                out["word8_grams_overlap_val_only"] += len(interw_v)
        word8_union |= hw
    return out, tok8_union, word8_union, texts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out", default=str(AGENT_DIR / "mesures" / "recouvrement.json"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    work_root = resolve_work_root(args.work_root)
    train_path = work_root / "train.txt"
    val_path = work_root / "val.txt"
    train_text = train_path.read_text(encoding="utf-8")
    val_text = val_path.read_text(encoding="utf-8")
    tok = load_tokenizer()

    print("tokenisation train.txt ...", flush=True)
    tr_ids, _ = tok.encode_with_lengths(train_text)
    print("tokenisation val.txt ...", flush=True)
    va_ids, _ = tok.encode_with_lengths(val_text)
    print(f"jetons train {len(tr_ids)} val {len(va_ids)} ; hachage 8-grammes ...", flush=True)
    tok8_train = rolling_hashes(tr_ids)
    tok8_val = rolling_hashes(va_ids)
    tok8_union = tok8_train | tok8_val

    # Vocabulaire de mots partage : train, puis val, puis bancs.
    word_vocab: dict[str, int] = {}
    w_tr = words_to_ids(train_text, word_vocab)
    w_va = words_to_ids(val_text, word_vocab)
    print(f"mots train {len(w_tr)} val {len(w_va)} ; hachage 8-grammes mots ...", flush=True)
    word8_train = rolling_hashes(w_tr)
    word8_val = rolling_hashes(w_va)
    word8_union = word8_train | word8_val
    ref_sets = {
        "tok8_train": tok8_train, "tok8_val": tok8_val, "tok8_union": tok8_union,
        "word8_train": word8_train, "word8_val": word8_val, "word8_union": word8_union,
    }
    exact_ref = {
        "raw": train_text + "\n" + val_text,
        "norm": normalize_ws(train_text) + " " + normalize_ws(val_text),
        "train": set(), "val": set(),
    }
    # Sous-chaines exactes : test direct dans le texte brut (pas un ensemble de lignes).
    class _Sub:
        def __init__(self, s): self.s = s
        def __contains__(self, x): return x in self.s
    exact_ref["train"] = _Sub(train_text)
    exact_ref["val"] = _Sub(val_text)

    def load_wiki(name: str):
        path = ROOT / "assets" / "bench" / name
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        return path, rows

    out = {
        "reference": {
            "train_txt": size_sha(train_path),
            "val_txt": size_sha(val_path),
            "train_tokens": len(tr_ids), "val_tokens": len(va_ids),
            "train_token8_unique": len(tok8_train), "val_token8_unique": len(tok8_val),
            "train_word8_unique": len(word8_train), "val_word8_unique": len(word8_val),
        },
        "benchmarks": {},
        "meta_consistency": {},
    }
    meta = json.loads((ROOT / "assets" / "bench" / "meta.json").read_text(encoding="utf-8"))
    wiki_unions = {}
    for name, fname in (("wiki_ext", "wiki_ext.csv"), ("wiki_large", "wiki_large.csv")):
        path, rows = load_wiki(fname)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        stats, t8, w8, texts = bench_stats(rows, tok, ref_sets, exact_ref, word_vocab)
        stats["sha256"] = sha
        out["benchmarks"][name] = stats
        wiki_unions[name] = {"tok8": t8, "word8": w8, "texts": set(texts)}
        m = meta["benchmarks"][name]
        out["meta_consistency"][name] = {
            "phrases_match": stats["phrases"] == m["phrases"] == WIKI_PHRASES[fname],
            "tokens_eval_match": stats["tokens_eval"] == m["tokens_eval"],
            "tokens_total_match": stats["tokens_total"] == m["tokens_total"],
            "chars_match": stats["chars"] == m["chars"],
            "sha256_match": sha == m["sha256"],
            "meta_exact_zero": m["exact_in_train_or_val"] == 0 and stats["exact_raw_in_ref"] == 0,
            "meta_token8_zero": m["token8_overlap_train_val"] == 0
                                and stats["token8_grams_overlap_train_val"] == 0,
            "meta_word8_zero": m["word8_overlap_train_val"] == 0
                               and stats["word8_grams_overlap_train_val"] == 0,
        }

    ext, large = wiki_unions["wiki_ext"], wiki_unions["wiki_large"]
    cross = {
        "exact_phrases": len(ext["texts"] & large["texts"]),
        "token8_grams": len(ext["tok8"] & large["tok8"]),
        "word8_grams": len(ext["word8"] & large["word8"]),
    }
    out["cross_overlap"] = cross
    out["meta_consistency"]["cross"] = {
        "exact_match": cross["exact_phrases"] == meta["cross_overlap_exact"],
        "token8_match": cross["token8_grams"] == meta["cross_overlap_token8"],
    }

    # Anciens bancs "clean" : demonstration du recouvrement avec val.txt.
    for name, fname in (("old_clean_ext", "test_ext_v6_clean.csv"),
                        ("old_clean_large", "test_large_v3_clean.csv")):
        rows = load_clean_rows(fname)
        stats, _, _, _ = bench_stats(rows, tok, ref_sets, exact_ref, word_vocab, val_only=True)
        out["benchmarks"][name] = stats

    save_json(Path(args.out), out)
    print("=== RESULTATS ===")
    for name in ("wiki_ext", "wiki_large", "old_clean_ext", "old_clean_large"):
        s = out["benchmarks"][name]
        print(f"{name}: phrases {s['phrases']} tokens_eval {s['tokens_eval']} "
              f"exact_ref {s['exact_raw_in_ref']} exact_val {s['exact_raw_in_val']} "
              f"exact_train {s['exact_raw_in_train']} "
              f"token8_grams {s['token8_grams_overlap_train_val']} "
              f"token8_phrases {s['token8_phrases_overlap_train_val']} "
              f"word8_grams {s['word8_grams_overlap_train_val']} "
              f"word8_phrases {s['word8_phrases_overlap_train_val']}")
        if name.startswith("old_"):
            print(f"  (val seul) token8_phrases {s['token8_phrases_overlap_val_only']} "
                  f"token8_grams {s['token8_grams_overlap_val_only']} "
                  f"word8_phrases {s['word8_phrases_overlap_val_only']} "
                  f"word8_grams {s['word8_grams_overlap_val_only']}")
    print("croise wiki_ext/wiki_large:", cross)
    print("meta coherent:", out["meta_consistency"])
    return 0


def size_sha(path: Path) -> dict:
    b = path.read_bytes()
    return {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}


if __name__ == "__main__":
    raise SystemExit(main())
