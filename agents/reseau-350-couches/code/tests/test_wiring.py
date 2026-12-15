"""Tests for growth wired into the selective phase, and for the identity floor."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config as C


@pytest.fixture()
def small_net(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "STATE", str(tmp_path))
    monkeypatch.setattr(C, "LAYERS", 3)
    monkeypatch.setattr(C, "N_NEURONS", 24)
    monkeypatch.setattr(C, "CAPACITY", 32)
    from src.network import Net, create_state
    create_state(seed=3)
    return Net()


def _data(n=300, task=C.TASK_LANGUE, n_classes=3):
    name = C.TASK_NAMES[task]
    rng = np.random.default_rng(0)
    return {f"{name}_train_x": rng.standard_normal((n, C.DIM_INTERNAL)).astype(np.float32),
            f"{name}_train_y": rng.integers(0, n_classes, size=n).astype(np.int32)}


def test_growth_is_wired_into_the_selective_training(small_net):
    from src.selection import train_group
    net = small_net
    group = {l: np.arange(4) for l in range(C.LAYERS)}
    data = _data()
    before = int(net.active.sum())
    res = train_group(net, group, data, C.TASK_LANGUE, cycles=6, evolve=False, growth=True)
    assert res["events"]["grown"] > 0
    assert int(net.active.sum()) > before
    assert res["growth_log"]
    assert net.meta["created_neurons"] == res["events"]["grown"]
    # the new neurons are part of the group that keeps training
    assert sum(len(v) for v in group.values()) > 4 * C.LAYERS


def test_growth_off_by_default(small_net):
    from src.selection import train_group
    net = small_net
    group = {l: np.arange(4) for l in range(C.LAYERS)}
    res = train_group(net, group, _data(), C.TASK_LANGUE, cycles=6, evolve=False)
    assert res["events"]["grown"] == 0
    assert net.meta.get("created_neurons", 0) == 0


def test_identity_floor_blocks_a_group_that_cannot_do_the_task(small_net):
    from src.network import group_forward, softmax
    net = small_net
    group = {0: np.arange(4)}
    rng = np.random.default_rng(1)
    x = rng.standard_normal((16, C.DIM_INTERNAL)).astype(np.float32)
    y = np.full(16, C.LABEL_OFFSET[C.TASK_PAIRE], dtype=np.int32)
    # force the group to always predict class 0
    for l in group:
        net.outw[l][group[l]] = 0.0
        net.outw[l][group[l], 0] = 5.0
    logits, _, _ = group_forward(net, group, x)
    assert float((softmax(logits).argmax(1) == y).mean()) == 0.0
    acc = {}
    mem = net.assign_identities({C.TASK_PAIRE: (x, y)}, top_k=2, restrict=group, task_acc=acc)
    assert mem == {}
    assert acc["group_accuracy"][C.TASK_PAIRE] < C.IDENTITY_MIN_ACCURACY
