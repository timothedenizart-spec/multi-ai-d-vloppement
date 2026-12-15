import csv
import hashlib
from pathlib import Path

from pulse.corpus import load_corpus, tokenize_words

SHA256 = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"


def test_e10_test_phrases_sha256_is_frozen():
    path = Path("data/corpus2/e10_test_phrases.csv")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA256


def test_e10_test_phrases_have_no_five_gram_in_train():
    path = Path("data/corpus2/e10_test_phrases.csv")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 40
    corpus = load_corpus("data/corpus2")
    words = tokenize_words(corpus.train)
    train5 = set(zip(words, words[1:], words[2:], words[3:], words[4:]))
    for row in rows:
        text_words = tokenize_words(row["text"])
        assert 5 <= len(text_words) <= 12
        grams = zip(text_words, text_words[1:], text_words[2:], text_words[3:], text_words[4:])
        assert not any(g in train5 for g in grams), row["text"]
        assert row["text"] not in corpus.train
