"""Tests for the language corpus, the training loop and the text metrics."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
import torch

from pulse import corpus as corpus_mod
from pulse import langue
from pulse.corpus import ALPHABET, Source


def _source(tmp_path: Path, name: str = "a.txt") -> Source:
    return Source(
        key="a", title="Test", author="Test", year=2000,
        url="https://example.invalid", filename=name,
    )


def _raw_book() -> str:
    body = (
        "CHAPITRE I.\n"
        "il etait une fois un chat qui mangeait une souris. " * 12
        + "\n\n"
        + "CHAPITRE II.\n"
        + "le chat dormait sur le tapis. " * 12
        + "\n\n"
        + "CHAPITRE III.\n"
        + "la souris revint le soir. " * 12
        + "\n"
    )
    return (
        "The Project Gutenberg eBook of Test\n\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        + body
        + "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        "footer to remove\n"
    )


def _tiny_corpus(tmp_path: Path, ratio: float = 0.5) -> corpus_mod.Corpus:
    raw = tmp_path / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "a.txt").write_text(_raw_book(), encoding="utf-8")
    return corpus_mod.build_corpus(tmp_path, ratio=ratio, sources=(_source(tmp_path),))


def test_clean_text_removes_boilerplate_and_accents(tmp_path: Path):
    raw = _raw_book().replace("etait", "était").replace("mangeait", "mangeait…")
    out = corpus_mod.clean_text(raw)
    assert out.startswith("chapitre i.")
    assert "footer" not in out and "gutenberg" not in out
    assert "é" not in out and "…" not in out
    assert out.isascii()
    assert set(out) <= set(ALPHABET)
    # Gutenberg line wraps are reflowed; paragraph breaks stay single newlines
    assert "\n\n" not in out


def test_build_corpus_split_stats_and_files(tmp_path: Path):
    corpus = _tiny_corpus(tmp_path, ratio=0.5)
    assert corpus.stats["characters"] == len(corpus.text)
    assert corpus.stats["words"] > 50
    assert corpus.stats["sentences"] >= 3
    assert corpus.stats["char_vocab"] == len(set(corpus.text))
    assert corpus.stats["word_vocab"] >= 10
    assert corpus.train and corpus.val
    assert abs(len(corpus.val) / len(corpus.text) - 0.5) < 0.05
    # no byte is invented by the split
    assert set(corpus.train_bytes) <= set(ALPHABET.encode("ascii"))
    assert set(corpus.val_bytes) <= set(ALPHABET.encode("ascii"))
    assert (tmp_path / "corpus.txt").exists()
    assert (tmp_path / "train.txt").exists()
    assert (tmp_path / "val.txt").exists()
    assert (tmp_path / "meta.json").exists()
    loaded = corpus_mod.load_corpus(tmp_path)
    assert loaded.train == corpus.train and loaded.val == corpus.val


def test_split_is_clean_at_paragraph_boundary():
    text = "\n".join(f"paragraphe {i} " + "a" * 80 for i in range(20))
    train, val = corpus_mod.split_text(text, 0.5)
    assert train and val
    assert train == train.strip() and val == val.strip()
    assert train + "\n" + val == text
    assert abs(len(val) / len(text) - 0.5) < 0.1


def test_batch_shape_determinism_and_shift(tmp_path: Path):
    corpus = _tiny_corpus(tmp_path)
    x, y = corpus_mod.batch(corpus.train_bytes, 3, 12, 7, seed=4)
    assert x.shape == (3, 12) and y.shape == (3, 12)
    assert x.dtype == torch.long and y.dtype == torch.long
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert int(x.min()) >= 0 and int(x.max()) < 256
    again = corpus_mod.batch(corpus.train_bytes, 3, 12, 7, seed=4)
    assert torch.equal(x, again[0]) and torch.equal(y, again[1])
    other = corpus_mod.batch(corpus.train_bytes, 3, 12, 8, seed=4)
    assert not torch.equal(x, other[0])


def test_batch_rejects_short_data(tmp_path: Path):
    corpus = _tiny_corpus(tmp_path)
    with pytest.raises(ValueError):
        corpus_mod.batch(corpus.train_bytes, 2, len(corpus.train) + 10, 1)


def test_val_batches_are_fixed_non_overlapping():
    data = bytes(range(32)) * 20
    windows = corpus_mod.val_batches(data, 16, max_batches=4)
    assert 1 <= len(windows) <= 4
    for x, y in windows:
        assert x.shape == (1, 16) and y.shape == (1, 16)
        assert torch.equal(y[:, :-1], x[:, 1:])
    starts = [int(x[0, 0]) for x, _ in windows]
    assert len(set(starts)) == len(starts)


def test_uniform_and_ngram_on_known_cases():
    assert math.isclose(langue.bpc_from_loss(math.log(4.0)), 2.0)
    uniform = langue.UniformByte(b"ab")
    assert math.isclose(uniform.evaluate(b"abba"), 1.0)
    with pytest.raises(ValueError):
        uniform.evaluate(b"abc")
    ngram = langue.CharNgram(order=3, alpha=0.01).fit(b"ab" * 200)
    bpc = ngram.bits_per_char(b"ab" * 100)
    assert 0.0 <= bpc < 0.1, bpc


def test_text_metrics_on_known_samples():
    dictionary = frozenset({"le", "chat", "mange", "il", "un", "tapis"})
    samples = ["le chat mange", "il mange un chat", "le chat xyz mange"]
    validity = langue.word_validity(samples, dictionary)
    assert validity["words"] == 11
    assert validity["valid_words"] == 10
    assert validity["word_validity"] == pytest.approx(10 / 11)
    trigrams = corpus_mod.corpus_trigrams("le chat mange sur le tapis")
    hits = langue.trigram_hit_rate(["le chat mange"], trigrams)
    assert hits["trigrams"] == 1 and hits["trigram_hit_rate"] == 1.0
    faults = langue.first_fault(samples, dictionary)
    assert faults["faulty_samples"] == 1
    assert faults["no_fault"] == 2
    assert faults["mean_chars"] == 8  # "le chat " -> xyz starts at index 8
    assert faults["max_chars"] == 8
    marked = langue.first_fault(["il ? a"], frozenset({"il", "a"}), unknown_marker="?")
    assert marked["mean_chars"] == 3
    assert marked["no_fault"] == 0
    assert langue.sentence_rate(["le chat mange bien."])["sentence_rate"] == 1.0
    assert langue.sentence_rate(["le chat"])["sentence_rate"] == 0.0


def test_sample_metrics_combines_everything():
    dictionary = frozenset({"il", "etait", "une", "fois"})
    trigrams = {("il", "etait", "une"), ("etait", "une", "fois")}
    metrics = langue.sample_metrics(["il etait une fois"], dictionary, trigrams)
    assert metrics["word_validity"] == 1.0
    assert metrics["trigram_hit_rate"] == 1.0
    assert metrics["no_fault"] == 1
    assert metrics["mean_words"] == 4


def _tiny_cfg(**kw) -> langue.LangueConfig:
    values = dict(
        d_model=8, n_heads=2, seq_len=8, batch_size=2, max_steps=4,
        max_seconds=60.0, eval_every=1, checkpoint_every=2, val_seq_len=8,
        val_batches=2, sample_every=10**9, seed=0,
    )
    values.update(kw)
    return langue.LangueConfig(**values)


def test_resume_matches_continuous_run(tmp_path: Path):
    corpus = _tiny_corpus(tmp_path)
    continuous = langue.train(corpus, _tiny_cfg(), tmp_path / "continuous", verbose=False)

    split_dir = tmp_path / "split"
    first = langue.train(corpus, _tiny_cfg(max_steps=2), split_dir, verbose=False)
    assert first["step"] == 2
    assert (split_dir / "checkpoint.pt").exists()
    second = langue.train(corpus, _tiny_cfg(max_steps=4), split_dir, resume=True, verbose=False)
    assert second["step"] == 4

    a = continuous["model"].state_dict()
    b = second["model"].state_dict()
    assert set(a) == set(b)
    for key in a:
        assert torch.allclose(a[key], b[key], atol=1e-7, rtol=1e-6), key
    assert continuous["step"] == second["step"] == 4


def test_steps_csv_has_one_row_per_step(tmp_path: Path):
    corpus = _tiny_corpus(tmp_path)
    run = langue.train(corpus, _tiny_cfg(max_steps=3), tmp_path / "run", verbose=False)
    with Path(run["steps_log"]).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == langue.STEPS_FIELDS
        rows = list(reader)
    assert len(rows) == 4  # step 0 + three training steps
    assert [r["step"] for r in rows] == ["0", "1", "2", "3"]
    assert rows[-1]["evaluated"] == "1"
    assert float(rows[-1]["val_bpc"]) > 0


def test_resume_after_time_stop(tmp_path: Path):
    corpus = _tiny_corpus(tmp_path)
    run_dir = tmp_path / "time"
    first = langue.train(
        corpus, _tiny_cfg(max_steps=4, max_seconds=1e-4), run_dir, verbose=False
    )
    assert first["stop_reason"] == "time"
    assert first["step"] == 0
    second = langue.train(
        corpus, _tiny_cfg(max_steps=4, max_seconds=60.0), run_dir,
        resume=True, verbose=False,
    )
    assert second["stop_reason"] == "steps"
    assert second["step"] == 4


def test_ngram_windows_use_the_same_sequences(tmp_path: Path):
    corpus = _tiny_corpus(tmp_path)
    cfg = _tiny_cfg()
    sequences = langue.validation_sequences(corpus, cfg)
    assert sequences
    assert all(len(row) == cfg.val_seq_len + 1 for row in sequences)
    x, y = corpus_mod.val_batches(corpus.val_bytes, cfg.val_seq_len,
                                  max_batches=cfg.val_batches)[0]
    assert sequences[0] == [int(x[0, 0])] + [int(v) for v in y[0].tolist()]
    ngram = langue.CharNgram(order=2, alpha=0.01).fit(corpus.train_bytes)
    bpc = ngram.bits_per_char_windows(sequences)
    assert 0.0 <= bpc < 10.0


def test_checkpoint_contains_resume_state(tmp_path: Path):
    corpus = _tiny_corpus(tmp_path)
    run = langue.train(corpus, _tiny_cfg(max_steps=2), tmp_path / "run", verbose=False)
    payload = langue.load_checkpoint(run["checkpoint"])
    assert payload["step"] == 2
    assert payload["params"] == run["params"]
    assert "optimizer" in payload and "torch_rng" in payload
    assert payload["cfg"]["d_model"] == 8
    with pytest.raises(ValueError):
        langue.train(corpus, _tiny_cfg(d_model=12, n_heads=2), tmp_path / "run",
                     resume=True, verbose=False)


def test_sample_texts_are_deterministic_and_in_alphabet(tmp_path: Path):
    corpus = _tiny_corpus(tmp_path)
    model = langue.build_model(_tiny_cfg(max_steps=1))
    model.eval()
    allowed = corpus_mod.ALPHABET
    a = langue.sample_texts(model, "il ", 12, temperature=0.7, seed=5,
                            allowed_bytes=allowed)
    b = langue.sample_texts(model, "il ", 12, temperature=0.7, seed=5,
                            allowed_bytes=allowed)
    assert a == b
    assert a[0].startswith("il ")
    assert len(a[0]) == 3 + 12
    assert set(a[0]) <= set(allowed)


def test_fit_power_law_and_projection():
    # bpc = 1000 / sqrt(params): a clean power law with alpha = 0.5
    rows = [
        {"params": "10000", "val_bpc": "10.0", "tokens_per_s": "1000"},
        {"params": "1000000", "val_bpc": "1.0", "tokens_per_s": "100"},
        {"params": "100000000", "val_bpc": "0.1", "tokens_per_s": "10"},
    ]
    fit = langue_fit(rows)
    assert fit["ok"] is True
    assert fit["alpha"] == pytest.approx(0.5, abs=0.02)
    assert fit["r2"] == pytest.approx(1.0, abs=0.01)
    projection = langue_project(fit, rows, 1.0)
    assert projection["params"] == pytest.approx(1_000_000, rel=0.2)
    assert projection["hours_cpu"] > 0


def langue_fit(rows):
    import experiments.e7_langue as e7
    return e7.fit_power_law(rows)


def langue_project(fit, rows, target):
    import experiments.e7_langue as e7
    return e7.project(fit, rows, target)
