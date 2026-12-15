import csv
from pathlib import Path

from experiments.e18_train import MILESTONES


def test_e18_milestones_are_fixed():
    assert MILESTONES == (15, 30, 45, 60)


def test_e18_measurement_schema_when_present():
    path = Path("results/e18_continuous.csv")
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert rows
    for row in rows:
        assert int(row["minutes"]) in MILESTONES
        assert 0.0 <= float(row["top1"]) <= 1.0
        assert int(row["exact4_words_total"]) == 30
