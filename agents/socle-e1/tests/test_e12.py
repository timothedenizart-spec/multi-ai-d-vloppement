import csv
import math
from pathlib import Path

import pytest

RESULT = Path("results/e12_runs.csv")


def test_e12_formula_is_bits_per_source_character():
    nll = 100.0
    chars = 50
    assert nll / (chars * math.log(2.0)) == pytest.approx(2.8853900817779268)


def test_e12_solo_replay_has_two_seeds_per_cell():
    if not RESULT.exists():
        pytest.skip("E12 replay not materialised yet")
    rows = list(csv.DictReader(RESULT.open(encoding="utf-8")))
    cells = {(r["tokenizer"], r["optimizer"]) for r in rows}
    assert cells == {("bpe4000", "adamw"), ("bpe1024", "sgd")}
    for tok, opt in cells:
        assert sum(1 for r in rows if r["tokenizer"] == tok and r["optimizer"] == opt) == 2
        for r in rows:
            if r["tokenizer"] == tok and r["optimizer"] == opt:
                assert r["minutes"] == "15.0"
                assert r["batch_size"] == "8"
                assert r["warmup"] == "False"
                assert r["cosine"] == "False"
                assert r["ema"] == "False"
