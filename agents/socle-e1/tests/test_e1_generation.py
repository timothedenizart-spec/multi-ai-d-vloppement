"""Smoke test for experiment E1 (short run, tiny model)."""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from experiments.e1_generation import (
    FIELDS,
    build_model,
    corrupt_inputs,
    free_accuracy,
    free_generate,
    main,
    run_seed,
    training_batch,
)
from pulse import tasks


def tiny_cfg():
    return {
        "steps": 2, "d_model": 16, "n_heads": 4, "n_ticks": 1, "n_steps": 1,
        "key_shift": 1, "batch": 2, "length": 17, "n_eval": 1, "lr": 3e-3,
    }


def test_training_batches_are_fresh():
    cfg = tiny_cfg()
    a = training_batch(0, 1, cfg)
    b = training_batch(0, 2, cfg)
    c = training_batch(0, 1, cfg)
    assert not torch.equal(a.x, b.x)
    assert torch.equal(a.x, c.x)  # still deterministic


def test_free_generation_length():
    cfg = tiny_cfg()
    model = build_model(0, cfg).eval()
    batch = tasks.make("copy", seed=0, batch_size=2, length=17)
    half = (cfg["length"] - 1) // 2
    prefix = batch.x[:, : half + 2]
    out = free_generate(model, prefix, n_new=half)
    assert out.shape == (2, half)
    acc = free_accuracy(model, [batch], half)
    assert 0.0 <= acc <= 1.0


def test_corrupt_inputs_only_touches_the_answer_region():
    batch = tasks.make("copy", seed=0, batch_size=4, length=17)
    prompt_len = (17 - 1) // 2 + 2
    out = corrupt_inputs(batch, 1.0, seed=3, prompt_len=prompt_len)
    assert torch.equal(out.x[:, :prompt_len], batch.x[:, :prompt_len])
    changed = int((out.x[:, prompt_len:] != batch.x[:, prompt_len:]).sum())
    assert changed >= 20, "most answer tokens must be replaced at probability 1"
    assert torch.equal(out.y, batch.y) and torch.equal(out.mask, batch.mask)
    assert torch.equal(out.x, corrupt_inputs(batch, 1.0, seed=3, prompt_len=prompt_len).x)
    assert torch.equal(corrupt_inputs(batch, 0.0, seed=3, prompt_len=prompt_len).x, batch.x)


def test_run_seed_records_progress():
    rows = run_seed(0, tiny_cfg(), eval_every=1)
    assert [r["step"] for r in rows] == [0, 1, 2]
    for row in rows:
        assert set(row) == {"seed", "step", "teacher_acc", "free_acc", "gap", "loss"}
        assert 0.0 <= row["free_acc"] <= 1.0
        assert row["gap"] == row["teacher_acc"] - row["free_acc"]


def test_main_writes_csv(tmp_path: Path):
    code = main(
        [
            "--seeds", "0", "--steps", "1", "--eval-every", "1",
            "--d-model", "16", "--n-ticks", "1", "--n-steps", "1",
            "--batch", "2", "--length", "17", "--n-eval", "1",
            "--out", str(tmp_path),
        ]
    )
    assert code == 0
    path = tmp_path / "e1_generation.csv"
    assert path.exists()
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == FIELDS
        rows = list(reader)
    assert len(rows) == 2  # step 0 (ablation) and step 1
    assert all(row["seed"] == "0" for row in rows)
