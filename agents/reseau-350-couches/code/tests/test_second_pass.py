"""Tests for the second pass: vote power, router calibration, LSTM coverage and guard."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config as C


@pytest.fixture()
def small_net(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "STATE", str(tmp_path))
    monkeypatch.setattr(C, "LAYERS", 4)
    monkeypatch.setattr(C, "N_NEURONS", 40)
    monkeypatch.setattr(C, "CAPACITY", 48)
    from src.network import Net, create_state
    create_state(seed=3)
    return Net()


def _group(slots):
    return {0: np.asarray(slots, dtype=np.int64)}


def test_one_neuron_one_vote(small_net):
    from src.votes import vote_neuron_mean
    net = small_net
    net.reps[0, 0] = 1.0
    net.reps[0, 1] = 1.0
    net.outw[0, 0] = 0.0
    net.outw[0, 0, 3] = 1.0
    net.outw[0, 1] = 0.0
    net.outw[0, 1, 5] = 1.0
    X = np.ones((4, C.DIM_INTERNAL), dtype=np.float32)
    vote = vote_neuron_mean(net, _group([0, 1]), X)
    # each neuron sends the same activation to its own class: the mean splits the vote evenly
    assert np.allclose(vote[:, 3], vote[:, 5])
    assert np.allclose(vote[:, 3], vote[:, 3][0])


def test_agreement_weight_tracks_the_identity_vote(small_net):
    from src.votes import agreement, vote_neuron_mean
    net = small_net
    X = np.ones((6, C.DIM_INTERNAL), dtype=np.float32)
    net.reps[0, 0] = net.reps[0, 1] = net.reps[0, 2] = 1.0
    net.outw[0, 0] = 0.0
    net.outw[0, 0, 1] = 1.0
    net.outw[0, 1] = net.outw[0, 0]          # same vote as the identity neuron
    net.outw[0, 2] = -net.outw[0, 0]         # opposite vote
    y = np.full(6, 1)
    base = _group([0])
    added = _group([1, 2])
    base_vote = vote_neuron_mean(net, base, X)
    keys, solo, cos = agreement(net, added, X, y, base_vote)
    by_slot = {k[1]: c for k, c in zip(keys, cos)}
    assert by_slot[1] > 0.99
    assert by_slot[2] < -0.99
    assert max(0.0, by_slot[2]) == 0.0


def test_gate_admits_improvement_and_keeps_out_harm(small_net):
    from src.votes import gate_prefix
    net = small_net
    X = np.ones((20, C.DIM_INTERNAL), dtype=np.float32)
    y = np.full(20, 2)
    net.reps[0, 0] = net.reps[0, 1] = 1.0
    # base neuron is wrong, the added one is right: the gate admits it
    net.outw[0, 0] = 0.0
    net.outw[0, 0, 7] = 1.0
    net.outw[0, 1] = 0.0
    net.outw[0, 1, 2] = 1.0
    gate = gate_prefix(net, _group([0]), [(0, 1)], X, y, step=1)
    assert gate["n_voting"] == 1
    assert gate["val_acc_of_gate"] == 1.0
    # reverse: base is right, the added neuron is wrong, so it stays out of the vote
    net.outw[0, 0] = 0.0
    net.outw[0, 0, 2] = 1.0
    net.outw[0, 1] = 0.0
    net.outw[0, 1, 7] = 1.0
    harmful = gate_prefix(net, _group([0]), [(0, 1)], X, y, step=1)
    assert harmful["n_voting"] == 0
    assert harmful["val_acc_of_gate"] == 1.0
    # a redundant correct neuron does not improve the validation, so it does not vote
    net.outw[0, 1] = net.outw[0, 0].copy()
    tie = gate_prefix(net, _group([0]), [(0, 1)], X, y, step=1)
    assert tie["n_voting"] == 0


def test_subgroups_assign_every_added_neuron(small_net):
    from src.votes import subgroups
    net = small_net
    rng = np.random.default_rng(0)
    for l in range(C.LAYERS):
        net.outw[l] = rng.standard_normal((C.CAPACITY, C.K_JOINT)).astype(np.float32)
    added = {l: np.arange(5) for l in range(C.LAYERS)}
    sg, sizes = subgroups(net, added, k=3, iters=3)
    assert len(sg) == 5 * C.LAYERS
    assert set(sg.values()) <= {0, 1, 2}
    assert sum(sizes) == 5 * C.LAYERS


def test_sequences_cover_every_example_once():
    from src.lstm import make_sequences
    rng = np.random.default_rng(0)
    p = rng.random((300, C.K_JOINT)).astype(np.float32)
    p /= p.sum(1, keepdims=True)
    y = rng.integers(0, C.K_JOINT, size=300)
    logits = np.log(p + 1e-9).astype(np.float32)
    X, Y, L = make_sequences(p, y, logits, 0)
    assert X.shape == (C.LSTM_SEQ_LEN, 300 // C.LSTM_SEQ_LEN, C.LSTM_INPUT)
    for b in (0, 7, 24):
        for t in (0, 5, 11):
            assert np.allclose(X[t, b, :C.K_JOINT], p[b * C.LSTM_SEQ_LEN + t], atol=1e-6)
            assert Y[t, b] == y[b * C.LSTM_SEQ_LEN + t]


def test_normaliser_centres_the_input():
    from src.lstm import LSTMCorrector
    rng = np.random.default_rng(1)
    model = LSTMCorrector(input_dim=5, hidden=3, out_dim=4)
    X = (rng.random((4, 6, 5)) * 0.1 + 0.5).astype(np.float32)
    info = model.set_normalizer(X)
    Z = model._prep(X)
    assert abs(float(Z.mean())) < 1e-5
    assert abs(float(Z.std()) - 1.0) < 1e-3
    assert info["input_mean"] > 0.4


def test_guard_rejects_a_correction_that_hurts():
    from src.lstm import LSTMCorrector
    rng = np.random.default_rng(2)
    model = LSTMCorrector(input_dim=6, hidden=4, out_dim=5, seed=3)
    model.wo = (rng.standard_normal(model.wo.shape) * 3.0).astype(np.float32)
    X = rng.standard_normal((3, 40, 6)).astype(np.float32)
    central = np.zeros((3, 40, 5), dtype=np.float32)
    y = np.zeros(40, dtype=np.int64)          # the central output is already perfect
    guard = model.calibrate(X, central[-1], y)
    assert guard["before"] == 1.0
    assert model.alpha == 0.0
    assert guard["applied"] is False
    assert np.allclose(model.correct(X, central), central)


def test_router_threshold_is_read_on_the_calibration_split():
    from src.router import Router, fingerprint
    rng = np.random.default_rng(4)
    xs, ys, cal = [], [], []
    for cls in range(len(C.TASKS)):
        base = np.zeros(C.DIM_INTERNAL, dtype=np.float32)
        base[cls * 10:(cls + 1) * 10] = 3.0
        for i in range(60):
            x = base + rng.standard_normal((8, C.DIM_INTERNAL)).astype(np.float32) * 0.1
            xs.append(fingerprint(x))
            ys.append(cls)
        for i in range(30):
            x = base + rng.standard_normal((8, C.DIM_INTERNAL)).astype(np.float32) * 0.1
            cal.append(fingerprint(x))
    router = Router()
    info = router.fit(np.stack(xs), np.asarray(ys), epochs=120, calib_x=np.stack(cal))
    d = np.linalg.norm(np.stack(cal)[:, None, :] - router.centroids[None, :, :], axis=2).min(1)
    assert abs(router.dist_threshold - float(np.percentile(d, C.ROUTER_REJECT_PERCENTILE))) < 1e-4
    assert info["calibration"]["source"] == "validation"
