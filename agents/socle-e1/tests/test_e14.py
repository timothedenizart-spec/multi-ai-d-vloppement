import csv
import hashlib
from pathlib import Path

import pytest

SHA = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"
CAP = Path("results/e14_capacity.csv")
DEC = Path("results/e14_decode_b.csv")


def test_e14_test_set_is_frozen():
    assert hashlib.sha256(Path("data/corpus2/e10_test_phrases.csv").read_bytes()).hexdigest() == SHA


def test_e14_capacity_is_clean_and_b_flat():
    rows = list(csv.DictReader(CAP.open(encoding="utf-8")))
    assert len(rows) == 4
    for size, n in (("d16", 2), ("d24", 2)):
        group = [r for r in rows if size in r["run"]]
        assert len(group) == n
        assert [int(r["b_correct"]) for r in group] == [1, 0]
        assert sum(float(r["val_bpc"]) for r in group) / n == pytest.approx(
            {"d16": 2.023656, "d24": 1.952455}[size], abs=1e-5)


def test_e14_decoding_is_zero_in_all_four_modes():
    rows = list(csv.DictReader(DEC.open(encoding="utf-8")))
    assert len(rows) == 4
    assert {(r["kind"], r["mode"]) for r in rows} == {
        ("prefix", "greedy"), ("prefix", "sample"),
        ("cold", "greedy"), ("cold", "sample"),
    }
    assert all(int(r["b_correct"]) == 0 for r in rows)
    samples = list(csv.DictReader(Path("results/e14_decode_samples.csv").open(encoding="utf-8")))
    assert len(samples) == 120


def test_e14_annexes_have_thirty_samples():
    import re
    for name in ("prefix_greedy", "prefix_sample", "cold_greedy", "cold_sample"):
        text = Path(f"results/e14_decode/{name}.txt").read_text(encoding="utf-8")
        assert len(re.findall(r"^\d{2}\. ", text, flags=re.M)) == 30
    data = Path("results/e14_runs/data_filtered_s0/samples.txt")
    if data.exists():
        text = data.read_text(encoding="utf-8")
        assert len(re.findall(r"^\d{2}\. ", text, flags=re.M)) == 30


def test_e14_filtered_data_run_is_recorded():
    path = Path("results/e14_runs/data_filtered_s0/summary.json")
    if not path.exists():
        pytest.skip("E14 data run not materialised yet")
    import json
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["val_bpc"] == pytest.approx(2.460082, abs=1e-6)
    assert row["test_bpc"] == pytest.approx(2.427238, abs=1e-6)
    assert row["sentences_kept"] == 9402
