"""Tests for experiments E2 (continual, 6 tasks) and E4 (bounded self-improvement)."""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from experiments import e2_continual, e5_self_improve
from experiments.e2_continual import METHODS, SUMMARY_FIELDS


def test_e2_runs_and_writes_contract(tmp_path: Path):
    code = e2_continual.main(
        ["--seeds", "0", "--steps", "5", "--d-model", "32", "--n-tasks", "2", "--out", str(tmp_path)]
    )
    assert code == 0
    with (tmp_path / "e2_continual.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == e2_continual.FIELDS
        rows = list(reader)
    assert {r["method"] for r in rows} == set(METHODS)
    assert {r["after_task"] for r in rows} == {"1", "2"}
    assert {r["eval_task"] for r in rows} == {"1", "2"}
    with (tmp_path / "e2_summary.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == SUMMARY_FIELDS
        summary = list(reader)
    assert len(summary) == len(METHODS)


def test_e2_block_slicing_is_disjoint():
    cfg = {"d_model": 12, "n_tasks": 3}
    slices = [e2_continual.block_slice(t, cfg) for t in range(3)]
    assert [s.start for s in slices] == [0, 4, 8]
    assert all(s.stop - s.start == 4 for s in slices)


def test_e2_ortho_keeps_old_blocks_intact():
    """The ortho method must never write outside its own block."""
    cfg = dict(e2_continual.DEFAULT_CFG)
    cfg.update({"d_model": 32, "n_tasks": 2, "steps": 3, "batch": 8})
    features, head, perms = e2_continual.build(0, cfg)
    del head  # rebuild below with the same seed
    torch.manual_seed(11)
    head = torch.nn.Linear(cfg["d_model"], e2_continual.VOCAB, bias=False)
    before = head.weight.detach().clone()
    e2_continual.train_task(head, features, perms[0], 0, "ortho", cfg, None, 0)
    after = head.weight.detach()
    sl = e2_continual.block_slice(0, cfg)
    other = torch.ones(cfg["d_model"], dtype=torch.bool)
    other[sl] = False
    assert torch.allclose(before[:, other], after[:, other], atol=1e-7)
    assert not torch.allclose(before[:, sl], after[:, sl])


def tiny_e4() -> dict:
    cfg = dict(e5_self_improve.DEFAULT_CFG)
    cfg.update({"d_model": 16, "n_steps": 2, "steps": 2, "grow_steps": 1,
                "batch": 2, "length": 17, "n_eval": 1})
    return cfg


def test_e4_stages_and_zero_growth():
    rows = e5_self_improve.run_seed(0, tiny_e4())
    stages = {r["stage"] for r in rows}
    assert stages == {"trained", "grown", "grown_trained"}
    grown = [r for r in rows if r["stage"] == "grown"]
    assert len(grown) == 1
    assert float(grown[0]["logit_diff"]) < 1e-6
    depths = sorted(r["n_steps"] for r in rows if r["stage"] == "trained")
    assert depths == sorted(e5_self_improve.THINK_DEPTHS)


def test_e4_main_writes_csv(tmp_path: Path):
    code = e5_self_improve.main(
        ["--seeds", "0", "--steps", "1", "--grow-steps", "1", "--d-model", "16",
         "--n-steps", "2", "--batch", "2", "--length", "17", "--n-eval", "1",
         "--out", str(tmp_path)]
    )
    assert code == 0
    with (tmp_path / "e5_self_improve.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == e5_self_improve.FIELDS
        assert len(list(reader)) > 0
