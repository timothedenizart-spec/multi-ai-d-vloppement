import csv
import hashlib
import re
from pathlib import Path

import pytest
import torch

from pulse.corpus import load_corpus
from pulse.langue import LangueConfig, build_model, sample_token_texts
from pulse.tokenizer import BPETokenizer, BPECharFallback

SHA = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"
ROOT = Path("data/corpus2")


def _tok(kind):
    if kind == "bpe4000":
        bpe = BPETokenizer.load(ROOT / "bpe.json")
        return BPECharFallback.load(ROOT / "bpe_oov.json", bpe)
    bpe = BPETokenizer.load(ROOT / "e10_bpe1024.json")
    return BPECharFallback.load(ROOT / "e10_bpe1024_oov.json", bpe)


def test_e15_test_set_is_frozen():
    assert hashlib.sha256((ROOT / "e10_test_phrases.csv").read_bytes()).hexdigest() == SHA


def test_e15_tokenizer_roundtrip():
    corpus = load_corpus(ROOT)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", corpus.val)
                 if len(s.strip()) >= 20][:20]
    assert len(sentences) == 20
    for kind in ("bpe4000", "bpe1024"):
        tok = _tok(kind)
        for sentence in sentences:
            assert tok.decode(tok.encode(sentence)) == sentence


def test_e15_metrics_match_the_audit():
    rows = list(csv.DictReader(Path("results/e15_metrics.csv").open(encoding="utf-8")))
    assert len(rows) == 2
    values = {r["run"]: r for r in rows}
    assert float(values["d24_s0"]["measured_bpc"]) == pytest.approx(1.949530, abs=1e-6)
    assert float(values["e13_s0_120"]["measured_bpc"]) == pytest.approx(2.170150, abs=1e-6)
    assert float(values["d24_s0"]["top1"]) >= 0.15
    assert float(values["e13_s0_120"]["top1"]) >= 0.15
    assert int(values["d24_s0"]["roundtrip_exact"]) == 100
    assert int(values["e13_s0_120"]["roundtrip_exact"]) == 100


def test_e15_forced_targets_align():
    import re
    from pulse.corpus import tokenize_words
    corpus = load_corpus(ROOT)
    tok = _tok("bpe1024")
    count = 0
    for sentence in re.split(r"(?<=[.!?])\s+", corpus.val):
        words = tokenize_words(sentence)
        if len(words) < 8:
            continue
        prompt = " ".join(words[:4])
        prompt_ids = tok.encode(prompt)
        all_ids = tok.encode(prompt + " " + " ".join(words[4:8]))
        assert all_ids[:len(prompt_ids)] == prompt_ids
        count += 1
        if count == 30:
            break
    assert count == 30


def test_e15_trailing_space_prompt_is_stripped():
    saved = torch.load("results/e13_runs/s0/current_120.pt", map_location="cpu",
                       weights_only=False)
    cfg = LangueConfig.from_dict(saved["cfg"])
    model = build_model(cfg)
    model.load_state_dict(saved["model"])
    tok = _tok("bpe1024")
    with torch.no_grad():
        a = sample_token_texts(model, tok, ["il "], n_chars=10, seed=7,
                               max_new_tokens=40)
        b = sample_token_texts(model, tok, ["il"], n_chars=10, seed=7,
                               max_new_tokens=40)
    assert a == b
