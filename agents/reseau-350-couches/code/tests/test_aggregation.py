"""Tests for the three aggregation arms."""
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
    monkeypatch.setattr(C, "N_NEURONS", 20)
    monkeypatch.setattr(C, "CAPACITY", 28)
    from src.network import Net, create_state
    create_state(seed=3)
    return Net()


def _group():
    return {0: np.arange(4), 1: np.arange(4), 2: np.arange(4)}


def test_unit_arm_divides_by_the_number_of_neurons(small_net):
    from src.aggregate import Agg
    net = small_net
    g = _group()
    a = Agg(net, g, "unit")
    assert a.n_neurons == 12
    w = a.weights()
    assert np.allclose(w, 1.0 / 12)
    assert a.n_params() == 0


def test_gate_arm_has_one_learnable_weight_per_layer(small_net):
    from src.aggregate import Agg
    net = small_net
    g = _group()
    a = Agg(net, g, "gate")
    assert a.n_params() == len(g)
    assert np.allclose(a.weights(), 1.0 / len(g))
    x = np.ones((5, C.DIM_INTERNAL), dtype=np.float32)
    y = np.zeros(5, dtype=np.int64)
    before = a.gate.copy()
    a.step(g, x, y, lr=0.05)
    assert not np.allclose(before, a.gate)


def test_bias_arm_starts_at_zero_and_is_separate(small_net):
    from src.aggregate import Agg
    net = small_net
    g = _group()
    a = Agg(net, g, "bias")
    assert np.allclose(a.bias, 0.0)
    assert a.n_params() == C.K_JOINT
    gbias_before = net.gbias.copy()
    x = np.ones((4, C.DIM_INTERNAL), dtype=np.float32)
    y = np.full(4, 3, dtype=np.int64)
    a.step(g, x, y, lr=0.05)
    assert np.allclose(gbias_before, net.gbias)      # the global bias is untouched
    assert not np.allclose(a.bias, 0.0)
