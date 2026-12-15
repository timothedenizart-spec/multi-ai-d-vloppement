"""Tests for the E8 tokenizers, manifest, exact dedup and equal-budget models."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import torch

from pulse.corpus import Source, build_corpus, load_manifest
from pulse.model import PULSE
from pulse.tokenizer import BPETokenizer, TokenizedCorpus, WordTokenizer, token_batch


def _book(fill: str = "le chat dort sur le tapis. ") -> str:
    return "chapitre i\n" + fill * 80 + "\nchapitre ii\n" + fill * 80


def test_manifest_roundtrip(tmp_path: Path):
    path = tmp_path / "sources.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "title", "author", "year", "url", "filename", "licence"])
        w.writeheader()
        w.writerow({"key": "a", "title": "A", "author": "X", "year": 1900,
                    "url": "https://example.invalid/a", "filename": "a.txt", "licence": "public"})
    sources = load_manifest(path)
    assert len(sources) == 1
    assert sources[0].key == "a" and sources[0].year == 1900


def test_build_corpus_dedupes_exact_copy(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    text = _book()
    (raw / "a.txt").write_text(text, encoding="utf-8")
    (raw / "b.txt").write_text(text, encoding="utf-8")
    sources = (
        Source("a", "A", "X", 1900, "u", "a.txt"),
        Source("b", "B", "Y", 1901, "u", "b.txt"),
    )
    corpus = build_corpus(tmp_path, sources=sources)
    assert len(corpus.meta["books"]) == 2
    assert corpus.meta["books"][0]["included"] is True
    assert corpus.meta["books"][1]["included"] is False
    assert corpus.meta["books"][1]["duplicate_of"] == "a"
    for detail in corpus.meta["books"]:
        assert len(detail["raw_sha256"]) == 64
        assert len(detail["clean_sha256"]) == 64
    assert (tmp_path / "checksums.sha256").exists()
    assert corpus.meta["books"][0]["train_characters"] > 0
    assert corpus.meta["books"][0]["val_characters"] > 0


def test_bpe_roundtrip_and_save_load(tmp_path: Path):
    text = ("le chat est dans la maison. il aime le poisson. " * 300)
    bpe = BPETokenizer(36).fit(text)
    assert len(bpe.tokens) == 36
    ids, lens = bpe.encode_with_lengths(text)
    assert bpe.decode(ids) == text
    assert sum(lens) == len(text)
    path = tmp_path / "bpe.json"
    bpe.save(path)
    again = BPETokenizer.load(path)
    assert again.encode(text) == ids
    assert again.decode(ids) == text


def test_word_exact_lengths_and_unknown():
    text = "le chat aime le poisson. le chien aussi."
    word = WordTokenizer(14).fit(text)
    ids, lens = word.encode_with_lengths(text)
    assert sum(lens) == len(text)
    assert word.decode(ids) == text
    oov = "le chat zzzz"
    ids2, lens2 = word.encode_with_lengths(oov)
    assert sum(lens2) == len(oov)
    assert 0 in ids2
    assert "?" in word.decode(ids2)


def test_tokenized_corpus_and_batch_shapes():
    data = TokenizedCorpus(
        "t", list(range(1000)), list(range(200)),
        [1] * 1000, [1] * 200, 4000,
    )
    x, y, yl = token_batch(data, batch_size=4, seq_len=16, step=3, seed=7)
    assert x.shape == (4, 16) and y.shape == (4, 16) and yl.shape == (4, 16)
    assert int(yl.sum()) == 64


def test_equal_parameter_budget_with_adapter_and_tied_output():
    cases = [
        (256, 68, 4, 4, 128),
        (4000, 10, 2, 2, 1866),
        (8000, 5, 1, 1, 3320),
    ]
    for vocab, d, heads, subspaces, adapter in cases:
        model = PULSE(
            vocab_size=vocab, d_model=d, n_heads=heads, n_ticks=1, n_steps=1,
            n_subspaces=subspaces, use_byte_encoder=False,
            tie_output=True, adapter_hidden=adapter,
        )
        assert abs(model.num_parameters() - 125_100) <= 0.02 * 125_100
        sd = model.state_dict()
        model.load_state_dict(sd)


def test_train_tokens_stops_on_time(tmp_path: Path):
    from pulse.langue import LangueConfig, train_tokens

    data = TokenizedCorpus(
        "t", list(range(4000)), list(range(500)),
        [1] * 4000, [1] * 500, 4000,
    )
    cfg = LangueConfig(
        d_model=10, n_heads=2, n_subspaces=2, tie_output=True,
        adapter_hidden=1866, vocab_size=4000, seq_len=16, batch_size=2,
        max_steps=100_000, max_seconds=1.0, eval_every=10,
        checkpoint_every=10, val_seq_len=16, val_batches=2,
        patience_fraction=0.0,
    )
    out = train_tokens(data, cfg, tmp_path, verbose=False)
    assert out["stop_reason"] == "time"
    assert out["elapsed"] < 10
    with (tmp_path / "steps.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert rows and len(rows) > 1
    assert rows[-1]["step"] == str(out["step"])
