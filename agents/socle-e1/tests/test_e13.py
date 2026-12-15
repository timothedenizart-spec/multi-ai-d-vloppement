import csv
import hashlib
from pathlib import Path

import pytest

SHA = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"
MO = Path("results/e13_milestones.csv")


def test_e13_test_set_is_frozen():
    assert hashlib.sha256(Path("data/corpus2/e10_test_phrases.csv").read_bytes()).hexdigest() == SHA


def test_e13_has_both_weights_at_four_milestones():
    if not MO.exists():
        pytest.skip("E13 long run not materialised yet")
    rows = list(csv.DictReader(MO.open(encoding="utf-8")))
    assert len(rows) == 8
    assert {(r["minutes"], r["weights"]) for r in rows} == {
        (str(m), w) for m in (15, 30, 60, 120) for w in ("current", "ema")
    }
    expected = {
        ("15", "current"): 2.320988, ("30", "current"): 2.292614,
        ("60", "current"): 2.251324, ("120", "current"): 2.170150,
        ("15", "ema"): 3.620658, ("30", "ema"): 3.618233,
        ("60", "ema"): 3.619453, ("120", "ema"): 3.647082,
    }
    for r in rows:
        assert float(r["val_bpc"]) == pytest.approx(expected[(r["minutes"], r["weights"])], abs=1e-6)
        assert float(r["test_bpc"]) < 10.0
        assert Path(r["samples_txt"]).exists()


def test_e13_capacity_has_two_d24_seeds_with_b_counts():
    cap = Path("results/e13_capacity.csv")
    if not cap.exists():
        pytest.skip("E13 capacity table not materialised yet")
    rows = list(csv.DictReader(cap.open(encoding="utf-8")))
    d24 = [r for r in rows if r["run"].startswith(("e12_arch_d24", "e13_arch_d24"))]
    assert len(d24) == 2
    assert {r["seed"] for r in d24} == {"0", "1"}
    assert [int(r["b_correct"]) for r in d24] == [1, 0]
