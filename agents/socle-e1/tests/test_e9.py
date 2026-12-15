import csv
import hashlib
from pathlib import Path

from pulse.corpus import load_corpus
from pulse.tokenizer import BPETokenizer, BPECharFallback


def test_bpe_char_fallback_is_exact_and_marks_oov(tmp_path):
    text = "le chat aime le poisson. le chien aussi. " * 20
    bpe = BPETokenizer(40).fit(text)
    tok = BPECharFallback(bpe, {"le", "chat", "aime", "poisson", "chien", "aussi"})
    ids, lens = tok.encode_with_lengths("le chat zzz")
    assert sum(lens) == len("le chat zzz")
    assert tok.decode(ids) == "le chat zzz"
    stats = tok.oov_stats("le chat zzz")
    assert stats["words"] == 3
    assert stats["oov_words"] == 1
    assert stats["oov_chars"] == 3
    path = tmp_path / "bpe_oov.json"
    tok.save(path)
    loaded = BPECharFallback.load(path, bpe)
    assert loaded.decode(loaded.encode("le chat zzz")) == "le chat zzz"


def test_held_out_test_phrases_sha256_is_frozen():
    path = Path("data/corpus2/test_phrases.csv")
    expected = "9100704ce0a4e213ef0e4d431935ecf5499203e4fa22bb698c39e9b71fdaf694"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected


def test_held_out_test_phrases_are_short_and_not_in_train():
    path = Path("data/corpus2/test_phrases.csv")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 24
    corpus = load_corpus("data/corpus2")
    for row in rows:
        assert 6 <= int(row["words"]) <= 12
        assert 30 <= int(row["chars"]) <= 100
        assert row["text"] not in corpus.train
