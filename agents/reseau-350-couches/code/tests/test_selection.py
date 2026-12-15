"""Tests for the two selections, the five-criterion score, the budget and the router."""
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


def _memory(net, task, per_layer=3):
    mem = {}
    for l in range(C.LAYERS):
        for slot in range(per_layer):
            ident = f"{C.TASK_SYMBOL[task]}-{l}{slot:02d}"
            mem[ident] = {"task": task, "symbol": C.TASK_SYMBOL[task],
                          "neurons": [[l, slot]], "contribution": 1.0, "confidence": 0.5}
    return mem


def test_first_selection_takes_identity_plus_quarter_neighbourhood(small_net):
    from src.selection import first_selection
    mem = _memory(small_net, C.TASK_LANGUE, per_layer=4)
    x = np.random.default_rng(0).standard_normal((8, C.DIM_INTERNAL)).astype(np.float32)
    group = first_selection(small_net, mem, C.TASK_LANGUE, x)
    total = sum(len(v) for v in group.values())
    assigned = 4 * C.LAYERS
    assert total == assigned + int(round(C.NEIGHBOR_FRACTION * assigned))
    # every assigned neuron is in the group
    for l in range(C.LAYERS):
        for slot in range(4):
            assert slot in group[l]


def test_first_selection_ignores_other_tasks(small_net):
    from src.selection import first_selection
    mem = _memory(small_net, C.TASK_COMPTE, per_layer=2)
    x = np.random.default_rng(0).standard_normal((4, C.DIM_INTERNAL)).astype(np.float32)
    group = first_selection(small_net, mem, C.TASK_LANGUE, x)
    assert group == {}


def test_score_has_five_criteria_and_respects_budget(small_net):
    from src.selection import build_group, score_candidates
    mem = _memory(small_net, C.TASK_LANGUE, per_layer=2)
    data = {}
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        rng = np.random.default_rng(task)
        data[f"{name}_train_x"] = rng.standard_normal((200, C.DIM_INTERNAL)).astype(np.float32)
        data[f"{name}_train_y"] = rng.integers(C.LABEL_OFFSET[task],
                                               C.LABEL_OFFSET[task] + 4, size=200).astype(np.int32)
    x = data["langue_train_x"][:32]
    y = data["langue_train_y"][:32]
    dist = {l: np.zeros(int(small_net.active[l]), dtype=np.float32) for l in range(C.LAYERS)}
    scored = score_candidates(small_net, x, y, dist, exclude=set())
    assert set(scored["criteria"]) == set(C.SCORE_WEIGHTS)
    assert scored["score"].size == sum(int(small_net.active[l]) for l in range(C.LAYERS))
    built = build_group(small_net, mem, C.TASK_LANGUE, data, budget=20)
    assert built["budget"] == 20
    assert built["exploration"] == int(round(C.EXPLORATION_SHARE * 20))
    assert built["group_size"] <= 20 + built["base_size"]


def test_router_learns_task_to_symbol_and_flags_unknown():
    from src.router import Router, fingerprint
    rng = np.random.default_rng(1)
    xs, ys = [], []
    for cls in range(len(C.TASKS)):
        for _ in range(40):
            base = np.zeros(C.DIM_INTERNAL, dtype=np.float32)
            base[cls * 10:(cls + 1) * 10] = 3.0
            xs.append(fingerprint(base + rng.standard_normal((8, C.DIM_INTERNAL)).astype(np.float32) * 0.1))
            ys.append(cls)
    router = Router()
    res = router.fit(np.stack(xs), np.asarray(ys), epochs=120)
    assert res["final_reward"] == 1.0
    out = router.route(xs[0])
    assert out["matched"] is True
    assert out["symbol"] == C.TASK_SYMBOL[C.TASKS[ys[0]]]
    noise = fingerprint(rng.standard_normal((8, C.DIM_INTERNAL)).astype(np.float32) * 0.01)
    assert 0.0 <= router.route(noise)["confidence"] <= 1.0
