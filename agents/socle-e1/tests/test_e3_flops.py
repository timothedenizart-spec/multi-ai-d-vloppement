"""Tests for E3 (FLOPs), the E5 ablation gate, and run_all."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from experiments import e3_flops, run_all


def test_flops_per_position_is_positive_and_grows_with_depth():
    base = dict(e3_flops.DEFAULT_CFG)
    one = e3_flops.flops_per_position(dict(base, n_ticks=1, n_steps=1))
    more = e3_flops.flops_per_position(dict(base, n_ticks=4, n_steps=8))
    assert one > 0
    assert more > one


def test_flops_report_is_deterministic_and_saves_flops():
    cfg = dict(e3_flops.DEFAULT_CFG)
    a = e3_flops.flops_report(0, cfg)
    b = e3_flops.flops_report(0, cfg)
    assert a == b
    assert a["n_patches"] <= a["n_bytes"]
    assert a["ratio"] <= 1.0, "patch mode must never cost more than byte mode"
    assert a["flops_per_byte"] > 0


@pytest.mark.parametrize("threshold,compresses", [(0.0, False), (0.5, True), (1.0, True)])
def test_ratio_follows_the_patch_count(threshold, compresses):
    """Patch mode wins only when patches actually merge."""
    cfg = dict(e3_flops.DEFAULT_CFG, threshold=threshold)
    report = e3_flops.flops_report(1, cfg)
    if compresses:
        assert report["n_patches"] < report["n_bytes"]
        assert report["ratio"] <= 1.0
    else:
        # no compression: one patch per byte, plus the encoder overhead
        assert report["n_patches"] == report["n_bytes"]
        assert 1.0 <= report["ratio"] < 1.1


def test_csv_columns(tmp_path: Path):
    rows = [e3_flops.flops_report(0, dict(e3_flops.DEFAULT_CFG))]
    path = e3_flops.write_csv(rows, e3_flops.FLOP_FIELDS, tmp_path / "e3_flops.csv")
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == e3_flops.FLOP_FIELDS
        assert len(list(reader)) == 1


def test_dry_run_writes_nothing(tmp_path: Path):
    assert e3_flops.main(["--dry-run", "--out", str(tmp_path)]) == 0
    assert not (tmp_path / "e3_flops.csv").exists()


def test_run_all_dry_run_lists_four_experiments(capsys):
    assert run_all.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    for name in ("E1", "E2", "E3", "E4"):
        assert f"{name}:" in out
    assert "4 experiments" in out


def test_run_all_summarise_reads_real_csvs(tmp_path: Path):
    with (tmp_path / "e1_generation.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["seed", "step", "teacher_acc", "free_acc", "gap", "loss"])
        writer.writeheader()
        writer.writerow({"seed": 0, "step": 0, "teacher_acc": "0.03", "free_acc": "0.03",
                         "gap": "0.00", "loss": "3.6"})
        writer.writerow({"seed": 0, "step": 600, "teacher_acc": "0.94", "free_acc": "0.65",
                         "gap": "0.29", "loss": "0.16"})
    triples = run_all.summarise("E1", tmp_path)
    values = {(metric, round(value, 2)) for _, metric, value in triples}
    assert ("free_acc", 0.65) in values
    assert ("teacher_acc", 0.94) in values
    assert len(triples) == 3  # only the last step is summarised
