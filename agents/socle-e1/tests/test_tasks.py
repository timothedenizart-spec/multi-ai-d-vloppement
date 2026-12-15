"""Tests for the deterministic toy task generator (task T1)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch

from pulse import tasks


def test_vocabulary_is_consistent():
    assert tasks.VOCAB_SIZE == 32
    assert 4 + tasks.N_SYMBOLS == tasks.VOCAB_SIZE


@pytest.mark.parametrize("name", sorted(tasks.TASKS))
def test_shapes_and_ranges(name):
    batch = tasks.make(name, seed=0, batch_size=6)
    b, length = batch.x.shape
    assert b == 6 and length == batch.y.shape[0] * 0 + batch.y.shape[1]
    assert batch.x.dtype == torch.int64 and batch.y.dtype == torch.int64
    assert batch.mask.dtype == torch.bool and batch.mask.shape == batch.x.shape
    assert int(batch.x.min()) >= 0 and int(batch.x.max()) < tasks.VOCAB_SIZE
    assert int(batch.y.min()) >= 0 and int(batch.y.max()) < tasks.VOCAB_SIZE
    assert batch.mask.any(), "a task must score at least one position"


@pytest.mark.parametrize("name", sorted(tasks.TASKS))
def test_determinism(name):
    a = tasks.make(name, seed=7, batch_size=4)
    b = tasks.make(name, seed=7, batch_size=4)
    assert torch.equal(a.x, b.x) and torch.equal(a.y, b.y) and torch.equal(a.mask, b.mask)


@pytest.mark.parametrize("name", sorted(tasks.TASKS))
def test_seed_changes_data(name):
    a = tasks.make(name, seed=7, batch_size=4)
    b = tasks.make(name, seed=8, batch_size=4)
    assert not torch.equal(a.x, b.x)


def test_copy_target_is_the_prompt():
    batch = tasks.make("copy", seed=3, batch_size=5)
    # full token sequence = first input symbol + all targets
    tokens = torch.cat([batch.x[:, :1], batch.y], dim=1)
    length = batch.x.shape[1]
    half = (length - 1) // 2
    assert tokens.shape == (5, length + 1)
    assert (tokens[:, 0] == tasks.BOS).all()
    assert (tokens[:, half + 1] == tasks.SEP).all()
    prompt = tokens[:, 1 : 1 + half]
    repeated = tokens[:, half + 2 : half + 2 + half]
    assert torch.equal(prompt, repeated)
    # only the repeated part is scored: x[half] is SEP, x[half+1] predicts s[0]
    assert not batch.mask[:, : half + 1].any()
    assert batch.mask[:, half + 1 :].all()


def test_periodic_is_periodic():
    batch = tasks.make("periodic", seed=11, batch_size=3)
    seq = batch.y  # positions 0..L-1 of the continuation
    period = next(
        p for p in range(2, 6) if torch.equal(seq[:, p:], seq[:, :-p])
    )
    assert 2 <= period <= 5


def test_parity_matches_running_xor():
    batch = tasks.make("parity", seed=5, batch_size=4)
    bits = batch.x - 4
    expected = torch.cumsum(bits, dim=1) % 2
    assert torch.equal(batch.y - 4, expected)
    assert batch.mask.all()


def test_custom_length():
    batch = tasks.make("copy", seed=0, batch_size=2, length=17)
    assert batch.x.shape == (2, 17)
    with pytest.raises(ValueError):
        tasks.make("copy", seed=0, batch_size=2, length=18)


def test_smaller_alphabet():
    batch = tasks.make("copy", seed=0, batch_size=4, n_symbols=6)
    assert int(batch.x.max()) < 10 and int(batch.y.max()) < 10
    periodic = tasks.make("periodic", seed=0, batch_size=4, n_symbols=5)
    assert int(periodic.x.max()) < 9
    with pytest.raises(ValueError):
        tasks.make("copy", seed=0, n_symbols=99)
    assert tasks.make("parity", seed=0, n_symbols=4).x.max() <= 5


def test_unknown_task():
    with pytest.raises(KeyError):
        tasks.make("nope", seed=0)


def test_split_is_disjoint_and_deterministic():
    train, evals = tasks.split("copy", seed=1, n_train=3, n_eval=2, batch_size=2)
    assert len(train) == 3 and len(evals) == 2
    assert not torch.equal(train[0].x, evals[0].x)
    train2, evals2 = tasks.split("copy", seed=1, n_train=3, n_eval=2, batch_size=2)
    assert torch.equal(train[0].x, train2[0].x)
    assert torch.equal(evals[1].y, evals2[1].y)


def test_accuracy_helper():
    batch = tasks.make("parity", seed=0, batch_size=2)
    perfect = torch.nn.functional.one_hot(batch.y, tasks.VOCAB_SIZE).float()
    wrong = torch.zeros_like(perfect)
    wrong[..., 0] = 1.0
    assert batch.accuracy(perfect) == pytest.approx(1.0)
    assert batch.accuracy(4 * wrong) < 1.0


def test_dump_csv(tmp_path: Path):
    batches = [tasks.make("parity", seed=0, batch_size=2)]
    path = tasks.dump_csv(batches, tmp_path / "out" / "parity.csv")
    assert path.exists()
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["batch", "t", "x", "y", "mask"]
    assert len(rows) == 1 + batches[0].x.shape[1]


def test_cli_writes_csv(tmp_path: Path):
    assert tasks.main(["--out", str(tmp_path / "data"), "--seed", "0", "--batch", "2"]) == 0
    produced = sorted(p.name for p in (tmp_path / "data").glob("*.csv"))
    assert produced == [f"{name}_seed0.csv" for name in sorted(tasks.TASKS)]
