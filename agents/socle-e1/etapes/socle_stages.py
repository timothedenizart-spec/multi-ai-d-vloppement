"""Etapes du socle E1 : normalisation, BPE 1024, signaux, modele 605 538 params.

Chaque fonction recoit un ctx {args, inputs, out_dir, run_dir} et renvoie
{outputs, metrics}. Les entrees/sorties sont des fichiers sur disque ; aucune
donnee n'est gardee en RAM entre deux etapes.
"""
from __future__ import annotations

import csv
import hashlib
import math
import pickle
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pulse.corpus import (Corpus, Source, clean_text, corpus_trigrams, load_manifest,
                          split_text, tokenize_words)
from pulse.langue import LN2, LangueConfig, build_model
from pulse.tokenizer import (BPETokenizer, BPECharFallback, TokenizedCorpus,
                             token_batch, token_val_windows)
from pulse_essaim import ckpt

VOCAB = 1024
D_MODEL = 48
ADAPTER_HIDDEN = 4842
EXPECTED_PARAMS = 605_538


# --------------------------------------------------------------------------- #
# Aides communes (aussi utilisees par reference_normale.py et verifier.py)
# --------------------------------------------------------------------------- #
def tensor_digest(t: torch.Tensor) -> str:
    arr = t.detach().to("cpu").contiguous().numpy()
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode())
    h.update(b"|")
    h.update(str(tuple(arr.shape)).encode())
    h.update(b"|")
    h.update(arr.tobytes())
    return h.hexdigest()


def triples_digest(triples) -> str:
    h = hashlib.sha256()
    for triple in triples:
        for t in triple:
            h.update(tensor_digest(t).encode())
    return h.hexdigest()


def arrays_digest(named_arrays) -> str:
    h = hashlib.sha256()
    for name, arr in named_arrays:
        a = np.ascontiguousarray(arr)
        h.update(name.encode())
        h.update(b"|")
        h.update(str(a.dtype).encode())
        h.update(b"|")
        h.update(str(tuple(a.shape)).encode())
        h.update(b"|")
        h.update(a.tobytes())
    return h.hexdigest()


def state_dict_digest(state_dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state_dict):
        t = state_dict[key]
        h.update(key.encode())
        h.update(b"|")
        h.update(tensor_digest(t).encode())
    return h.hexdigest()


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def packet_bounds(text: str, n_packets: int) -> list[tuple[int, int]]:
    """Coupe le texte en gros paquets aux frontieres de paragraphe (newline)."""
    if n_packets <= 1:
        return [(0, len(text))]
    cuts = [0]
    for i in range(1, n_packets):
        target = len(text) * i // n_packets
        pos = text.find("\n", target)
        if pos < 0:
            pos = len(text)
        cut = pos + 1 if pos < len(text) else len(text)
        if cut <= cuts[-1]:
            cut = min(len(text), cuts[-1] + 1)
        cuts.append(cut)
    cuts.append(len(text))
    cuts = sorted(set(cuts))
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def _load_bpe(path: str) -> BPETokenizer:
    return BPETokenizer.load(path)


def _load_fallback(path: str, bpe: BPETokenizer) -> BPECharFallback:
    return BPECharFallback.load(path, bpe)


def _source_from_dict(d: dict) -> Source:
    return Source(
        key=d["key"], title=d["title"], author=d["author"], year=int(d["year"]),
        url=d["url"], filename=d["filename"], licence=d["licence"],
    )


# --------------------------------------------------------------------------- #
# 1. Normalisation du corpus (33 livres bruts -> train/val/corpus)
# --------------------------------------------------------------------------- #
def norm_packet(ctx):
    a = ctx["args"]
    out_dir = Path(ctx["out_dir"])
    sources = load_manifest(a["manifest_path"])[int(a["start"]):int(a["end"])]
    raw_dir = Path(a["raw_dir"])
    ratio = float(a.get("ratio", 0.9))
    min_chars = int(a.get("min_chars", 1000))
    books = []
    for source in sources:
        path = raw_dir / source.filename
        if not path.exists():
            raise FileNotFoundError(f"missing corpus file: {path}")
        raw_bytes = path.read_bytes()
        raw = raw_bytes.decode("utf-8", errors="replace")
        cleaned = clean_text(raw)
        raw_sha = bytes_sha256(raw_bytes)
        clean_sha = bytes_sha256(cleaned.encode("ascii"))
        clean_words = len(re.findall(r"[a-z]+", cleaned))
        if len(cleaned) >= min_chars:
            train, val = split_text(cleaned, ratio)
        else:
            train, val = "", ""
        books.append({
            "source": {
                "key": source.key, "title": source.title, "author": source.author,
                "year": source.year, "url": source.url, "filename": source.filename,
                "licence": source.licence,
            },
            "raw_sha256": raw_sha,
            "clean_sha256": clean_sha,
            "raw_bytes": len(raw_bytes),
            "clean_characters": len(cleaned),
            "clean_words": clean_words,
            "train": train,
            "val": val,
        })
    payload = {"books": books, "start": int(a["start"]), "end": int(a["end"])}
    blob = pickle.dumps(payload, protocol=4)
    ckpt.save_bytes(str(out_dir / "packet.pkl"), blob, estimate_bytes=len(blob) + 65536)
    metrics = {
        "books": len(books),
        "start": int(a["start"]),
        "end": int(a["end"]),
        "raw_bytes": sum(b["raw_bytes"] for b in books),
        "clean_chars": sum(b["clean_characters"] for b in books),
        "train_chars": sum(len(b["train"]) for b in books),
        "val_chars": sum(len(b["val"]) for b in books),
    }
    return {"outputs": ["packet.pkl"], "metrics": metrics}


def norm_assemble(ctx):
    a = ctx["args"]
    out_dir = Path(ctx["out_dir"])
    ratio = float(a.get("ratio", 0.9))
    min_chars = int(a.get("min_chars", 1000))
    dedupe = bool(a.get("dedupe", True))
    books = []
    for k in sorted(ctx["inputs"]):
        obj = pickle.loads(Path(ctx["inputs"][k]).read_bytes())
        books.extend(obj["books"])
    train_parts, val_parts, details, skipped = [], [], [], []
    seen_raw, seen_clean = {}, {}
    sources = []
    for book in books:
        src = _source_from_dict(book["source"])
        sources.append(src)
        raw_sha = book["raw_sha256"]
        clean_sha = book["clean_sha256"]
        included = True
        duplicate_of = None
        reason = ""
        if dedupe and raw_sha in seen_raw:
            included = False
            duplicate_of = seen_raw[raw_sha]
            reason = "raw_sha256"
        elif dedupe and clean_sha in seen_clean:
            included = False
            duplicate_of = seen_clean[clean_sha]
            reason = "clean_sha256"
        elif int(book["clean_characters"]) < min_chars:
            included = False
            reason = "too_short"
        if included:
            seen_raw[raw_sha] = src.key
            seen_clean[clean_sha] = src.key
            train, val = book["train"], book["val"]
            train_parts.append(train)
            val_parts.append(val)
        else:
            train, val = "", ""
            skipped.append({"key": src.key, "reason": reason, "duplicate_of": duplicate_of})
        details.append({
            "key": src.key, "title": src.title, "author": src.author, "year": src.year,
            "url": src.url, "licence": src.licence, "filename": src.filename,
            "raw_sha256": raw_sha, "clean_sha256": clean_sha,
            "raw_bytes": int(book["raw_bytes"]),
            "clean_characters": int(book["clean_characters"]),
            "clean_words": int(book["clean_words"]),
            "train_characters": len(train), "val_characters": len(val),
            "included": included, "duplicate_of": duplicate_of,
        })
    if not train_parts:
        raise ValueError("no source survived deduplication and the minimum size")
    train_text = "\n".join(train_parts)
    val_text = "\n".join(val_parts)
    text = train_text + "\n" + val_text
    corpus = Corpus(
        text=text, train=train_text, val=val_text, sources=tuple(sources),
        meta={"ratio": ratio, "books": details, "duplicates": skipped,
              "dedupe": dedupe, "min_chars": min_chars},
    )
    corpus.meta["clean_sha256"] = bytes_sha256(text.encode("ascii"))
    corpus.meta["train_sha256"] = bytes_sha256(train_text.encode("ascii"))
    corpus.meta["val_sha256"] = bytes_sha256(val_text.encode("ascii"))
    corpus.meta.update(corpus.summary())
    ckpt.save_bytes(str(out_dir / "train.txt"), train_text.encode("ascii"),
                    estimate_bytes=len(train_text))
    ckpt.save_bytes(str(out_dir / "val.txt"), val_text.encode("ascii"),
                    estimate_bytes=len(val_text))
    ckpt.save_bytes(str(out_dir / "corpus.txt"), text.encode("ascii"),
                    estimate_bytes=len(text))
    ckpt.save_json(str(out_dir / "corpus_meta.json"), corpus.meta)
    metrics = {
        "books_total": len(books), "books_included": len(train_parts),
        "books_skipped": len(skipped),
        "chars": len(text), "train_chars": len(train_text), "val_chars": len(val_text),
        "clean_sha256": corpus.meta["clean_sha256"],
        "train_sha256": corpus.meta["train_sha256"],
        "val_sha256": corpus.meta["val_sha256"],
    }
    return {"outputs": ["train.txt", "val.txt", "corpus.txt", "corpus_meta.json"], "metrics": metrics}


# --------------------------------------------------------------------------- #
# 2. BPE 1024 + repli caractere
# --------------------------------------------------------------------------- #
def bpe_prepare(ctx):
    out_dir = Path(ctx["out_dir"])
    source = _load_bpe(ctx["inputs"]["bpe_source"])
    bpe = BPETokenizer(VOCAB)
    bpe.tokens = source.tokens[:VOCAB]
    bpe.merges = source.merges[: VOCAB - 33]
    assert len(bpe.merges) == VOCAB - 33
    assert all(row[2] < VOCAB for row in bpe.merges)
    bpe.ranks = {(a, b): i for i, (a, b, _) in enumerate(bpe.merges)}
    bpe._cache.clear()
    ckpt.ensure_disk_space(str(out_dir), 1_000_000)
    bpe.save(out_dir / "bpe1024.json")
    ckpt.fsync_dir(str(out_dir))
    metrics = {"vocab": bpe.vocab_size, "merges": len(bpe.merges),
               "sha256": ckpt.sha256_file(str(out_dir / "bpe1024.json"))}
    return {"outputs": ["bpe1024.json"], "metrics": metrics}


def bpe_known(ctx):
    out_dir = Path(ctx["out_dir"])
    bpe = _load_bpe(ctx["inputs"]["bpe_json"])
    train = Path(ctx["inputs"]["train_txt"]).read_text(encoding="ascii")
    known = sorted(set(re.findall(r"[a-z]+", train)))
    fallback = BPECharFallback(bpe, known)
    ckpt.ensure_disk_space(str(out_dir), 2_000_000)
    fallback.save(out_dir / "fallback.json")
    ckpt.fsync_dir(str(out_dir))
    metrics = {"known_words": len(known),
               "sha256": ckpt.sha256_file(str(out_dir / "fallback.json"))}
    return {"outputs": ["fallback.json"], "metrics": metrics}


def bpe_encode_packet(ctx):
    a = ctx["args"]
    out_dir = Path(ctx["out_dir"])
    bpe = _load_bpe(ctx["inputs"]["bpe_json"])
    fallback = _load_fallback(ctx["inputs"]["fallback_json"], bpe)
    text = Path(ctx["inputs"]["text"]).read_text(encoding="ascii")
    if a.get("split", "train") == "train":
        bounds = packet_bounds(text, int(a["n_packets"]))
        start, end = bounds[int(a["packet_index"])]
        chunk = text[start:end]
    else:
        start, end = 0, len(text)
        chunk = text
    ids, lens = fallback.encode_with_lengths(chunk)
    ids_arr = np.asarray(ids, dtype=np.int32)
    lens_arr = np.asarray(lens, dtype=np.int32)
    ckpt.save_npy(str(out_dir / "ids.npy"), ids_arr)
    ckpt.save_npy(str(out_dir / "lens.npy"), lens_arr)
    metrics = {
        "split": a.get("split", "train"),
        "packet_index": int(a.get("packet_index", 0)),
        "n_packets": int(a.get("n_packets", 1)),
        "start": start, "end": end, "chars": len(chunk),
        "tokens": len(ids), "id_min": int(ids_arr.min()) if len(ids) else 0,
        "id_max": int(ids_arr.max()) if len(ids) else 0,
        "ids_sha256": ckpt.sha256_file(str(out_dir / "ids.npy")),
        "lens_sha256": ckpt.sha256_file(str(out_dir / "lens.npy")),
        "lens_bytes_sha256": bytes_sha256(lens_arr.tobytes()),
    }
    return {"outputs": ["ids.npy", "lens.npy"], "metrics": metrics}


def bpe_encode_test(ctx):
    out_dir = Path(ctx["out_dir"])
    bpe = _load_bpe(ctx["inputs"]["bpe_json"])
    fallback = _load_fallback(ctx["inputs"]["fallback_json"], bpe)
    rows = list(csv.DictReader(Path(ctx["inputs"]["test_csv"]).open(encoding="utf-8")))
    test_text = "\n".join(row["text"] for row in rows)
    ids, lens = fallback.encode_with_lengths(test_text)
    ids_arr = np.asarray(ids, dtype=np.int32)
    lens_arr = np.asarray(lens, dtype=np.int32)
    ckpt.save_npy(str(out_dir / "test_ids.npy"), ids_arr)
    ckpt.save_npy(str(out_dir / "test_lens.npy"), lens_arr)
    phrases = []
    for row in rows:
        r_ids, r_lens = fallback.encode_with_lengths(row["text"])
        if len(r_ids) < 2:
            raise ValueError("short test phrase")
        phrases.append({
            "id": row["id"],
            "x": torch.tensor([r_ids[:-1]], dtype=torch.long),
            "y": torch.tensor([r_ids[1:]], dtype=torch.long),
            "yl": torch.tensor([r_lens[1:]], dtype=torch.long),
        })
    ckpt.save_torch(str(out_dir / "test_phrases.pt"), phrases, estimate_bytes=2_000_000)
    metrics = {
        "rows": len(rows), "chars": len(test_text), "tokens": len(ids),
        "phrases_chars": sum(int(p["yl"].sum()) for p in phrases),
        "phrases_tokens": sum(int(p["y"].numel()) for p in phrases),
        "sha256_test_csv": ckpt.sha256_file(ctx["inputs"]["test_csv"]),
    }
    return {"outputs": ["test_ids.npy", "test_lens.npy", "test_phrases.pt"], "metrics": metrics}


def bpe_assemble(ctx):
    a = ctx["args"]
    out_dir = Path(ctx["out_dir"])
    n = int(a["n_packets"])
    train_ids_parts, train_lens_parts = [], []
    for i in range(n):
        train_ids_parts.append(ckpt.load_npy(ctx["inputs"][f"train_{i:02d}_ids"]))
        train_lens_parts.append(ckpt.load_npy(ctx["inputs"][f"train_{i:02d}_lens"]))
    val_ids = np.asarray(ckpt.load_npy(ctx["inputs"]["val_ids"]), dtype=np.int64)
    val_lens = np.asarray(ckpt.load_npy(ctx["inputs"]["val_lens"]), dtype=np.int64)
    test_ids = np.asarray(ckpt.load_npy(ctx["inputs"]["test_ids"]), dtype=np.int64)
    test_lens = np.asarray(ckpt.load_npy(ctx["inputs"]["test_lens"]), dtype=np.int64)
    train_ids = np.concatenate(train_ids_parts).astype(np.int64)
    train_lens = np.concatenate(train_lens_parts).astype(np.int64)
    tokenized_sha = arrays_digest([
        ("train_ids", train_ids), ("train_lens", train_lens),
        ("val_ids", val_ids), ("val_lens", val_lens),
    ])
    obj = {
        "name": "bpe1024_oov",
        "train_ids": torch.from_numpy(train_ids),
        "val_ids": torch.from_numpy(val_ids),
        "train_lens": torch.from_numpy(train_lens),
        "val_lens": torch.from_numpy(val_lens),
        "vocab_size": VOCAB,
    }
    estimate = int(train_ids.nbytes + train_lens.nbytes + val_ids.nbytes + val_lens.nbytes) + 10_000_000
    ckpt.save_torch(str(out_dir / "e10_tok.pt"), obj, estimate_bytes=estimate)
    counts = {
        "vocab_size": VOCAB, "train_tokens": int(train_ids.size),
        "val_tokens": int(val_ids.size), "train_chars": int(train_lens.sum()),
        "val_chars": int(val_lens.sum()), "test_tokens": int(test_ids.size),
        "test_chars": int(test_lens.sum()), "tokenized_sha256": tokenized_sha,
    }
    ckpt.save_json(str(out_dir / "token_counts.json"), counts)
    metrics = dict(counts)
    metrics["size_bytes"] = (out_dir / "e10_tok.pt").stat().st_size
    return {"outputs": ["e10_tok.pt", "token_counts.json"], "metrics": metrics}


def bpe_payload(ctx):
    out_dir = Path(ctx["out_dir"])
    train_txt = Path(ctx["inputs"]["train_txt"]).read_text(encoding="ascii")
    val_txt = Path(ctx["inputs"]["val_txt"]).read_text(encoding="ascii")
    bpe = _load_bpe(ctx["inputs"]["bpe_json"])
    fallback = _load_fallback(ctx["inputs"]["fallback_json"], bpe)
    test_csv = ctx["inputs"]["test_csv"]
    rows = list(csv.DictReader(Path(test_csv).open(encoding="utf-8")))
    test_text = "\n".join(row["text"] for row in rows)
    test_ids = ckpt.load_npy(ctx["inputs"]["test_ids"])
    test_stats = fallback.oov_stats(test_text)
    val_stats = fallback.oov_stats(val_txt)
    counts = ckpt.load_json(ctx["inputs"]["token_counts"])
    train_trigrams = corpus_trigrams(train_txt)
    hits = total = 0
    for row in rows:
        words = tokenize_words(row["text"])
        for gram in zip(words, words[1:], words[2:]):
            total += 1
            hits += int(gram in train_trigrams)
    payload = {
        "vocab": VOCAB,
        "known_words": len(fallback.known_words),
        "train_chars": len(train_txt),
        "val_chars": len(val_txt),
        "train_tokens": int(counts["train_tokens"]),
        "val_tokens": int(counts["val_tokens"]),
        "train_token_per_char": counts["train_tokens"] / len(train_txt),
        "val_token_per_char": counts["val_tokens"] / len(val_txt),
        "val_oov_words": val_stats["oov_words"],
        "val_oov_chars": val_stats["oov_chars"],
        "val_oov_rate": val_stats["oov_word_rate"],
        "test_chars": len(test_text),
        "test_tokens": int(len(test_ids)),
        "test_oov_words": test_stats["oov_words"],
        "test_oov_chars": test_stats["oov_chars"],
        "test_oov_rate": test_stats["oov_word_rate"],
        "test_trigram_hits": hits,
        "test_trigrams": total,
        "test_trigram_rate": hits / total if total else 0.0,
        "test_sha256": ckpt.sha256_file(test_csv),
    }
    ckpt.save_json(str(out_dir / "e10_data.json"), payload)
    return {"outputs": ["e10_data.json"], "metrics": payload}


# --------------------------------------------------------------------------- #
# 3. Preparation des signaux (entrainement + validation + phrases test)
# --------------------------------------------------------------------------- #
def prep_signals(ctx):
    a = ctx["args"]
    out_dir = Path(ctx["out_dir"])
    steps = int(a["steps"])
    blocks = int(a["blocks"])
    batch_size = int(a["batch_size"])
    seq_len = int(a["seq_len"])
    seed = int(a["seed"])
    val_seq_len = int(a.get("val_seq_len", 128))
    val_batches = int(a.get("val_batches", 64))
    if steps % blocks != 0 or blocks < 1:
        raise ValueError("steps must be divisible by blocks")
    block_steps = steps // blocks
    data = TokenizedCorpus(**ckpt.load_torch(ctx["inputs"]["tok"]))
    all_triples = []
    for step in range(1, steps + 1):
        all_triples.append(token_batch(data, batch_size, seq_len, step, seed=seed))
    block_digests = []
    outputs = []
    for b in range(blocks):
        triples = all_triples[b * block_steps:(b + 1) * block_steps]
        fn = f"signals_train_{b:02d}.pt"
        ckpt.save_torch(str(out_dir / fn), triples, estimate_bytes=3_000_000)
        outputs.append(fn)
        block_digests.append(triples_digest(triples))
    val_triples = token_val_windows(data, val_seq_len, max_batches=val_batches)
    ckpt.save_torch(str(out_dir / "signals_val.pt"), val_triples, estimate_bytes=2_000_000)
    outputs.append("signals_val.pt")
    val_digest = triples_digest(val_triples)
    test_phrases = ckpt.load_torch(ctx["inputs"]["test_phrases"])
    test_triples = [(p["x"], p["y"], p["yl"]) for p in test_phrases]
    ckpt.save_torch(str(out_dir / "signals_test.pt"), test_triples, estimate_bytes=1_000_000)
    outputs.append("signals_test.pt")
    test_digest = triples_digest(test_triples)
    combined = hashlib.sha256("".join(block_digests).encode()).hexdigest()
    meta = {
        "steps": steps, "blocks": blocks, "block_steps": block_steps,
        "batch_size": batch_size, "seq_len": seq_len, "seed": seed,
        "val_seq_len": val_seq_len, "val_batches": val_batches,
        "train_blocks_sha256": block_digests,
        "train_sha256_combined": combined,
        "val_sha256": val_digest,
        "test_sha256": test_digest,
        "test_phrases": len(test_triples),
        "train_tokens_seen": sum(int(y.numel()) for _x, y, _yl in all_triples),
    }
    ckpt.save_json(str(out_dir / "signals_meta.json"), meta)
    outputs.append("signals_meta.json")
    return {"outputs": outputs, "metrics": meta}


# --------------------------------------------------------------------------- #
# 4. Modele PULSE 605 538 parametres : init, blocs d'entrainement, eval, export
# --------------------------------------------------------------------------- #
def _make_cfg(a):
    from experiments.e11_ablation import make_cfg
    cfg = make_cfg("bpe1024", "adamw", int(a["seed"]), float(a.get("minutes", 15.0)),
                   d_model=int(a.get("d_model", D_MODEL)),
                   adapter_hidden=int(a.get("adapter_hidden", ADAPTER_HIDDEN)))
    cfg.max_steps = int(a.get("steps", 100))
    cfg.seq_len = int(a.get("seq_len", 128))
    cfg.batch_size = int(a.get("batch_size", 8))
    return cfg


def init_model(ctx):
    a = ctx["args"]
    out_dir = Path(ctx["out_dir"])
    torch.set_num_threads(1)
    torch.manual_seed(int(a["seed"]))
    cfg = _make_cfg(a)
    model = build_model(cfg)
    params = int(sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    initial_sha = state_dict_digest(model.state_dict())
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cfg": cfg.to_dict(),
        "step": 0,
        "initial_model_sha256": initial_sha,
    }
    ckpt.save_torch(str(out_dir / "state.pt"), state, estimate_bytes=20_000_000)
    metrics = {"params": params, "expected_params": EXPECTED_PARAMS,
               "initial_model_sha256": initial_sha, "step": 0,
               "d_model": cfg.d_model, "adapter_hidden": cfg.adapter_hidden,
               "vocab_size": cfg.vocab_size}
    if params != EXPECTED_PARAMS:
        raise ValueError(f"parameter count {params} != {EXPECTED_PARAMS}")
    return {"outputs": ["state.pt"], "metrics": metrics}


def train_block(ctx):
    a = ctx["args"]
    out_dir = Path(ctx["out_dir"])
    torch.set_num_threads(1)
    state = ckpt.load_torch(ctx["inputs"]["state"])
    cfg = LangueConfig.from_dict(state["cfg"])
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    optimizer.load_state_dict(state["optimizer"])
    signals = ckpt.load_torch(ctx["inputs"]["signals"])
    if len(signals) != int(a["block_steps"]):
        raise ValueError(f"signal block has {len(signals)} steps, expected {a['block_steps']}")
    model.train()
    step = int(state["step"])
    step_start = step
    last_loss = 0.0
    grad_norm = 0.0
    for x, y, yl in signals:
        step += 1
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        last_loss = float(loss.detach())
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cfg": cfg.to_dict(),
        "step": step,
        "last_loss": last_loss,
        "grad_norm": grad_norm,
        "initial_model_sha256": state.get("initial_model_sha256"),
    }
    ckpt.save_torch(str(out_dir / "state.pt"), state, estimate_bytes=25_000_000)
    metrics = {"block_index": int(a["block_index"]), "step_start": step_start,
               "step_end": step, "last_loss": last_loss, "grad_norm": grad_norm}
    return {"outputs": ["state.pt"], "metrics": metrics}


def eval_val(ctx):
    out_dir = Path(ctx["out_dir"])
    torch.set_num_threads(1)
    state = ckpt.load_torch(ctx["inputs"]["state"])
    cfg = LangueConfig.from_dict(state["cfg"])
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    model.eval()
    val_triples = ckpt.load_torch(ctx["inputs"]["signals_val"])
    test_triples = ckpt.load_torch(ctx["inputs"]["signals_test"])
    total_nll = 0.0
    total_tokens = 0
    total_chars = 0
    with torch.no_grad():
        for x, y, yl in val_triples:
            logits = model(x)["logits"]
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                  y.reshape(-1), reduction="sum")
            total_nll += float(nll)
            total_tokens += int(y.numel())
            total_chars += int(yl.sum())
        val_loss = total_nll / total_tokens
        val_bpc = total_nll / (total_chars * LN2)
        test_nll = 0.0
        test_chars = 0
        test_tokens = 0
        for x, y, yl in test_triples:
            logits = model(x)["logits"]
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                  y.reshape(-1), reduction="sum")
            test_nll += float(nll)
            test_chars += int(yl.sum())
            test_tokens += int(y.numel())
    results = {
        "val_loss": val_loss, "val_bpc": val_bpc,
        "val_tokens": total_tokens, "val_chars": total_chars,
        "val_nll_nats": total_nll,
        "test_nll_nats": test_nll, "test_chars": test_chars,
        "test_tokens": test_tokens,
        "test_bpc": test_nll / (test_chars * LN2),
        "test_ppl_char": math.exp(test_nll / test_chars),
        "test_ppl_token": math.exp(test_nll / test_tokens),
        "test_phrases": len(test_triples),
        "step": int(state["step"]),
    }
    ckpt.save_json(str(out_dir / "eval_val.json"), results)
    return {"outputs": ["eval_val.json"], "metrics": results}


def export_model(ctx):
    out_dir = Path(ctx["out_dir"])
    state = ckpt.load_torch(ctx["inputs"]["state"])
    cfg = LangueConfig.from_dict(state["cfg"])
    weights = state["model"]
    model = build_model(cfg)
    model.load_state_dict(weights)
    ckpt.save_torch(str(out_dir / "model.pt"), weights, estimate_bytes=5_000_000)
    meta = {
        "params": int(sum(p.numel() for p in model.parameters())),
        "step": int(state["step"]),
        "model_sha256": state_dict_digest(weights),
        "cfg": cfg.to_dict(),
    }
    ckpt.save_json(str(out_dir / "model_meta.json"), meta)
    return {"outputs": ["model.pt", "model_meta.json"], "metrics": meta}
