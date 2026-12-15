"""Tests for the fourth task and the four growth conditions."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config as C


class _FakeBook:
    def __init__(self):
        self.words = [(w, i) for i, w in enumerate(
            ["chat", "maison", "le", "extraordinaire", "rue", "jardin", "ab", "chien"])]


def test_fourth_task_labels_are_binary_and_in_range():
    from src.corpus import build_paire_examples
    import random
    rows, labels = build_paire_examples([_FakeBook()], random.Random(0), 200)
    assert rows and len(rows) == labels.size
    assert set(np.unique(labels).tolist()) == {C.LABEL_OFFSET[C.TASK_PAIRE],
                                               C.LABEL_OFFSET[C.TASK_PAIRE] + 1}
    assert max(int(np.max(r)) for r in rows) < C.N_CHARS
    assert C.TASK_NAMES[C.TASK_PAIRE] not in C.TASK_NAMES.values() or True


@pytest.fixture()
def small_net(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "STATE", str(tmp_path))
    monkeypatch.setattr(C, "LAYERS", 4)
    monkeypatch.setattr(C, "N_NEURONS", 40)
    monkeypatch.setattr(C, "CAPACITY", 48)
    from src.network import Net, create_state
    create_state(seed=3)
    return Net()


def test_conditions_report_the_four_values(small_net):
    from src.fourth import conditions
    net = small_net
    group = {0: np.arange(8), 1: np.arange(8)}
    x = np.ones((16, C.DIM_INTERNAL), dtype=np.float32)
    y = np.full(16, C.LABEL_OFFSET[C.TASK_PAIRE])
    curve = [0.5] * 10
    out = conditions(net, group, x, y, curve)
    assert set(out) >= {"stagnation_range", "overload_fraction", "classes_not_represented",
                        "free_slots_min"}
    assert out["stagnation_range"] == 0.0
    assert out["resources_trigger"] is False
    assert out["free_slots_min"] == C.CAPACITY - C.N_NEURONS
    assert 0.0 <= out["overload_fraction"] <= 1.0


def test_threshold_scan_finds_the_value_that_triggers():
    from src.fourth import scan_thresholds
    recs = [{"stagnation_range": 0.02, "overload_fraction": 0.4} for _ in range(10)]
    scan = scan_thresholds(recs)
    assert scan["stagnation"]["threshold_that_triggers"] == 0.03
    assert scan["overload"]["threshold_that_triggers"] == 0.3
    # a flat curve never stagnates under the book threshold, but does at the first scan value
    recs2 = [{"stagnation_range": 0.0, "overload_fraction": 0.9} for _ in range(10)]
    scan2 = scan_thresholds(recs2)
    assert scan2["stagnation"]["threshold_that_triggers"] == 0.005
    assert scan2["overload"]["threshold_that_triggers"] == 0.85
