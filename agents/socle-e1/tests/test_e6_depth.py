"""Tests for the depth experiments E6 / E6b."""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from experiments import e6_depth
from pulse import tasks
from pulse.model import PULSE


def test_compose_contract():
    batch = tasks.make("compose", seed=0, batch_size=8, depth=2)
    assert batch.x.shape == (8, 5)  # BOS, c1, c2, SEP, q
    assert batch.mask[:, -1].all()
    assert not batch.mask[:, :-1].any()
    chain = batch.x[:, 1:3] - 4
    query = batch.x[:, 4] - 4  # BOS, c1, c2, SEP, q -> q sits at index 4
    answer = batch.y[:, 4] - 4
    rows = torch.arange(8)
    value = query.clone()
    for step in range(2):
        value = tasks.CHAIN_PERMUTATIONS[chain[:, step]][rows, value]
    assert torch.equal(value, answer)


def test_compose_depth_and_determinism():
    a = tasks.make("compose", seed=0, batch_size=4, depth=1)
    b = tasks.make("compose", seed=0, batch_size=4, depth=3)
    assert a.x.shape == (4, 4) and b.x.shape == (4, 6)
    again = tasks.make("compose", seed=0, batch_size=4, depth=3)
    assert torch.equal(b.x, again.x) and torch.equal(b.y, again.y)


def test_compose_seq_scores_every_running_value():
    batch = tasks.make("compose_seq", seed=0, batch_size=8, depth=4)
    assert batch.x.shape == (8, 6)  # BOS, q, c1..c4
    assert batch.mask[:, 2:].all() and not batch.mask[:, :2].any()
    chain = batch.x[:, 2:] - 4
    query = batch.x[:, 1] - 4
    rows = torch.arange(8)
    value = query.clone()
    for step in range(4):
        value = tasks.CHAIN_PERMUTATIONS[chain[:, step]][rows, value]
        assert torch.equal(value, batch.y[:, 2 + step] - 4)


def test_compose_seq_keeps_intermediates_out_of_the_input():
    batch = tasks.make("compose_seq", seed=1, batch_size=16, depth=4)
    # the input holds only BOS, the query and the chain symbol ids (4..7)
    assert bool((batch.x[:, 1] >= 4).all())
    assert bool((batch.x[:, 2:] < 8).all())


def test_compose_rejects_bad_depth():
    import pytest

    with pytest.raises(ValueError):
        tasks.make("compose", seed=0, depth=0)
    with pytest.raises(ValueError):
        tasks.make("compose_seq", seed=0, depth=9)


def test_e6_main_writes_csv(tmp_path: Path):
    code = e6_depth.main(
        ["--seeds", "0", "--tasks", "compose", "compose_seq",
         "--steps", "2", "--short-steps", "1", "--out", str(tmp_path)]
    )
    assert code == 0
    with (tmp_path / "e6_depth.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == e6_depth.FIELDS
        rows = list(reader)
    assert {r["task"] for r in rows} == {"compose", "compose_seq"}
    configs = {r["config"] for r in rows}
    assert {"train_depth1", "train_depth8", "untrained_depth8", "bptt_full"} <= configs
    with (tmp_path / "e6_trajectory.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == e6_depth.TRAJ_FIELDS
        traj = list(reader)
    assert len(traj) == 14  # two tasks, 8 refinement steps -> 7 gaps each


def test_trajectory_values_are_bounded():
    torch.manual_seed(0)
    model = PULSE(vocab_size=tasks.VOCAB_SIZE, d_model=32, n_heads=4,
                  n_ticks=2, n_steps=4)
    batch = tasks.make("compose_seq", seed=1, batch_size=4, depth=2)
    cosines, rel = e6_depth.trajectory(model, batch)
    assert len(cosines) == 3
    assert all(-1.0 - 1e-5 <= c <= 1.0 + 1e-5 for c in cosines)
    assert all(r >= 0.0 for r in rel)
