"""Construit un banc de test independant depuis le split val Wikipedia du projet.

Source : work/shards/frwiki_livres_100m/shards/val/shard_000000
(1 000 000 jetons, pages Wikipedia distinctes du train Wikipedia ; licence
GFDL + CC BY-SA 4.0, Wikimedia Foundation).

Filtre strict contre train.txt et val.txt du sprint-ponts (livres, corpus2) :
- phrase exacte absente (controle final) ;
- aucun 8-gramme de tokens BPE partage ;
- aucun 8-gramme de mots partage.

Deux bancs de tailles comparables a clean_ext (232 phrases) et clean_large
(116 phrases), en reprenant la distribution des longueurs des bancs d'origine.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
WORKSPACE = HERE.parents[3]
SPRINT = WORKSPACE / "sprint-ponts" / "agents" / "sprint-ponts"
VAL_SHARD = (WORKSPACE / "systeme-deux-phases" / "agents" / "systeme-deux-phases"
             / "work" / "shards" / "frwiki_livres_100m" / "shards" / "val" / "shard_000000")
VENDOR = SPRINT / "vendor" / "socle_e1"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
from pulse.tokenizer import BPETokenizer, BPECharFallback  # noqa: E402

MASK = (1 << 64) - 1
BASE = 1_000_003


def rolling_8gram_hashes(seq):
    """Hashes 64 bits des 8-grammes d'une sequence d'entiers."""
    out = set()
    if len(seq) < 8:
        return out
    b7 = pow(BASE, 7, 1 << 64)
    h = 0
    for x in seq[:8]:
        h = (h * BASE + int(x) + 1) & MASK
    out.add(h)
    for i in range(8, len(seq)):
        h = ((h - (int(seq[i - 8]) + 1) * b7) * BASE + int(seq[i]) + 1) & MASK
        out.add(h)
    return out


def word8_hashes(words, vocab):
    ids = []
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab) + 1
        ids.append(vocab[w])
    return rolling_8gram_hashes(ids)


def normalize_sentence(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_sentences(text: str):
    text = text.replace("\n", " \n ")
    # coupe sur les fins de phrase, sans perdre la ponctuation
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    out = []
    for p in parts:
        p = normalize_sentence(p)
        if len(p) >= 25 and p[-1] in ".!?":
            out.append(p)
    return out


def main() -> int:
    bpe = BPETokenizer.load(SPRINT / "assets" / "e10_bpe1024.json")
    tok = BPECharFallback.load(SPRINT / "assets" / "e10_bpe1024_oov.json", bpe)

    train_text = (SPRINT / "work" / "train.txt").read_text(encoding="utf-8")
    val_text = (SPRINT / "work" / "val.txt").read_text(encoding="utf-8")
    ref_text = train_text + "\n" + val_text

    # 8-grammes de tokens BPE de train+val
    print("tokenisation train/val et hachage des 8-grammes...", flush=True)
    tr_ids, _ = tok.encode_with_lengths(train_text)
    va_ids, _ = tok.encode_with_lengths(val_text)
    tok8_ref = rolling_8gram_hashes(tr_ids) | rolling_8gram_hashes(va_ids)
    print("  tokens train", len(tr_ids), "val", len(va_ids), "8-grammes uniques", len(tok8_ref), flush=True)

    # 8-grammes de mots de train+val
    word_vocab = {}
    w_tr = re.findall(r"[a-z0-9']+", train_text.lower())
    w_va = re.findall(r"[a-z0-9']+", val_text.lower())
    w8_ref = word8_hashes(w_tr, word_vocab) | word8_hashes(w_va, word_vocab)
    print("  mots train", len(w_tr), "val", len(w_va), "8-grammes mots uniques", len(w8_ref), flush=True)

    # Decodage du split Wikipedia val (1 M jetons)
    toks = np.memmap(VAL_SHARD / "tokens.u32", dtype="<u4", mode="r")
    wiki_text = bpe.decode(toks)
    print("caracteres Wikipedia val", len(wiki_text), flush=True)

    # Candidats filtres et tokenises
    cands = []
    seen_exact = set()
    bad_markers = ("fichier ", "vignette", ".jpg", ".png", ".svg", "wikimedia",
                   "televers", "modifier le code", "article principal", "voir aussi",
                   "portail ", "categorie :")
    for sent in split_sentences(wiki_text):
        if any(m in sent for m in bad_markers):
            continue
        toks_s, _ = tok.encode_with_lengths(sent)
        n = len(toks_s)
        if n < 5 or n > 200 or len(sent) < 25 or len(sent) > 1100:
            continue
        if not (11 <= sum(1 for _ in re.finditer(r"[a-z]+", sent))):
            continue
        if sent in seen_exact:
            continue
        seen_exact.add(sent)
        # filtre 8-grammes tokens
        h_tok = rolling_8gram_hashes(toks_s)
        if h_tok & tok8_ref:
            continue
        # filtre 8-grammes mots
        words = re.findall(r"[a-z0-9']+", sent.lower())
        # mots inconnus -> ajout au vocabulaire partage pour un hachage coherent
        w_ids = []
        for w in words:
            if w not in word_vocab:
                word_vocab[w] = len(word_vocab) + 1
            w_ids.append(word_vocab[w])
        if rolling_8gram_hashes(w_ids) & w8_ref:
            continue
        cands.append({"text": sent, "ids": toks_s, "n": n, "h_tok": h_tok,
                      "w_ids": w_ids})
    print("candidats apres filtre", len(cands), flush=True)

    rng = random.Random(20261221)
    rng.shuffle(cands)

    # Distribution des longueurs des bancs d'origine
    def lengths_of(path: Path):
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        return [len(tok.encode_with_lengths(r["text"])[0]) for r in rows]

    ext_lens = lengths_of(SPRINT / "work" / "clean" / "test_ext_v6_clean.csv")
    large_lens = lengths_of(SPRINT / "work" / "clean" / "test_large_v3_clean.csv")

    used = set()
    used_tok8 = set()
    used_word8 = set()

    def pick(target_len: int):
        # choisir un candidat libre proche de la longueur cible
        best = None
        best_d = 10**9
        for i, c in enumerate(cands):
            if i in used:
                continue
            d = abs(c["n"] - target_len)
            if d >= best_d:
                continue
            if c["h_tok"] & used_tok8:
                continue
            if rolling_8gram_hashes(c["w_ids"]) & used_word8:
                continue
            best, best_d = i, d
            if d == 0:
                break
        if best is None:
            return None
        c = cands[best]
        used.add(best)
        used_tok8.update(c["h_tok"])
        used_word8.update(rolling_8gram_hashes(c["w_ids"]))
        return c

    def build(target_lens):
        rows = []
        for L in sorted(target_lens):
            c = pick(L)
            if c is None:
                raise RuntimeError(f"plus de candidat pour longueur {L}")
            rows.append(c)
        # remettre dans un ordre deterministe
        rng.shuffle(rows)
        return rows

    ext_rows = build(ext_lens)
    large_rows = build(large_lens)

    bench_dir = AGENT / "bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    meta = {"source": str(VAL_SHARD.relative_to(WORKSPACE)).replace("\\", "/"),
            "licence": "GFDL + CC BY-SA 4.0 (Wikimedia Foundation)",
            "selection_seed": 20261221,
            "filtre": "absent de train.txt et val.txt ; 0 8-gramme token BPE et 0 8-gramme mot partage",
            "benchmarks": {}}
    for name, rows in (("wiki_ext", ext_rows), ("wiki_large", large_rows)):
        p = bench_dir / f"{name}.csv"
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "text"])
            for i, c in enumerate(rows, 1):
                w.writerow([i, c["text"]])
        # controles finaux
        exact_in_ref = sum(1 for c in rows if c["text"] in ref_text)
        tok_overlap = sum(1 for c in rows if c["h_tok"] & tok8_ref)
        w_overlap = sum(1 for c in rows if rolling_8gram_hashes(c["w_ids"]) & w8_ref)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        ev_tokens = sum(c["n"] - 1 for c in rows)
        meta["benchmarks"][name] = {
            "phrases": len(rows), "tokens_eval": ev_tokens,
            "tokens_total": sum(c["n"] for c in rows),
            "chars": sum(len(c["text"]) for c in rows),
            "sha256": sha,
            "exact_in_train_or_val": exact_in_ref,
            "token8_overlap_train_val": tok_overlap,
            "word8_overlap_train_val": w_overlap,
            "n_min": min(c["n"] for c in rows), "n_max": max(c["n"] for c in rows),
            "n_mean": sum(c["n"] for c in rows) / len(rows),
        }
        print(name, meta["benchmarks"][name], flush=True)
    # controle croise entre les deux nouveaux bancs
    ext_txt = {c["text"] for c in ext_rows}
    large_txt = {c["text"] for c in large_rows}
    meta["cross_overlap_exact"] = len(ext_txt & large_txt)
    ext_tok8 = set().union(*(c["h_tok"] for c in ext_rows))
    large_tok8 = set().union(*(c["h_tok"] for c in large_rows))
    meta["cross_overlap_token8"] = len(ext_tok8 & large_tok8)
    (bench_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print("meta", meta["cross_overlap_exact"], meta["cross_overlap_token8"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
