import csv
import hashlib
from pathlib import Path

import pytest

ROOT = Path("data/corpus2")
SHA = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"


def test_e16_test_set_is_frozen():
    assert hashlib.sha256((ROOT / "e10_test_phrases.csv").read_bytes()).hexdigest() == SHA


def test_e16_data_runs_are_inside_the_band():
    for seed, expected in ((0, 2.197889), (1, 2.204303)):
        path = Path(f"results/e16_runs/data_lr005_s{seed}/summary.json")
        if not path.exists():
            pytest.skip("E16 data run not materialised yet")
        import json
        row = json.loads(path.read_text(encoding="utf-8"))
        assert row["stop_reason"] == "time"
        assert row["val_bpc"] == pytest.approx(expected, abs=1e-6)
        assert 2.12 <= row["val_bpc"] <= 2.22


def test_e16_capacity_curve_is_recorded():
    rows = list(csv.DictReader(Path("results/e16_continuous.csv").open(encoding="utf-8")))
    by = {r["run"]: r for r in rows}
    assert int(by["d48_s0"]["params"]) == 605538
    assert int(by["d64_s0"]["params"]) == 820786
    assert float(by["d48_s0"]["val_bpc"]) == pytest.approx(1.879502, abs=1e-6)
    assert float(by["d64_s0"]["val_bpc"]) == pytest.approx(1.857339, abs=1e-6)
    assert float(by["d64_s0"]["top1"]) > float(by["d48_s0"]["top1"])
