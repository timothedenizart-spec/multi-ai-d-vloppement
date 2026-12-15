"""Tests for encoding, corpus tasks, rewards, growth and softmax."""
import json
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config as C
from src import corpus
from src.encoding import RepEncoder, char_ids, decode_ids, normalize, word_ids
from src.network import softmax


def test_char_ids_are_unique_and_stable():
    assert len(set(C.CHARS)) == len(C.CHARS)
    ids = char_ids("abc")
    assert ids.tolist() == [C.CHAR_ID["a"], C.CHAR_ID["b"], C.CHAR_ID["c"]]
    assert decode_ids(ids) == "abc"


def test_word_is_ordered_sequence_of_char_ids():
    ids = word_ids("chat")
    assert ids.tolist() == [C.CHAR_ID[c] for c in "chat"]
    assert len(ids) == 4


def test_accents_fold_and_unknown_chars_map_to_unk():
    assert normalize("Été") == "ete"
    assert char_ids("€")[0] == C.UNK_ID


def test_representation_dimension_is_350():
    enc = RepEncoder()
    x = enc.encode_matrix(np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int16))
    assert x.shape == (2, C.DIM_INTERNAL) == (2, 350)
    assert x.dtype == np.float32
    assert np.isfinite(x).all()


def test_representation_separates_different_sequences():
    enc = RepEncoder()
    a = enc.encode_matrix(np.array([[1, 2, 3, 4]], dtype=np.int16))[0]
    b = enc.encode_matrix(np.array([[5, 6, 7, 8]], dtype=np.int16))[0]
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos < 0.9


def test_vowel_bucket_labels():
    assert corpus.vowel_bucket("chat") == C.LABEL_OFFSET[C.TASK_COMPTE] + 1
    assert corpus.vowel_bucket("oui") == C.LABEL_OFFSET[C.TASK_COMPTE] + 3
    assert corpus.vowel_bucket("rythme") == C.LABEL_OFFSET[C.TASK_COMPTE] + 1
    assert corpus.vowel_bucket("aa") == C.LABEL_OFFSET[C.TASK_COMPTE] + 2
    assert corpus.vowel_bucket("a" * 10) == C.LABEL_OFFSET[C.TASK_COMPTE] + 5


def test_manifest_split_is_by_book_and_disjoint():
    with open(os.path.join(C.ROOT, "corpus", "manifest.json")) as fh:
        manifest = json.load(fh)
    seen = {}
    for book in manifest["books"]:
        assert book["split"] in ("train", "val", "test")
        assert book["gid"] not in seen
        seen[book["gid"]] = book["split"]
        assert len(book["raw_sha256"]) == 64
        assert book["url"].startswith("https://www.gutenberg.org/")
    assert len(manifest["books"]) >= 6
    assert len({b["genre"] for b in manifest["books"]}) >= 3


def test_three_tasks_have_disjoint_label_ranges():
    ranges = []
    for task in C.TASKS:
        off = C.LABEL_OFFSET[task]
        n = {C.TASK_LANGUE: C.N_CHARS, C.TASK_COMPTE: C.N_VOWEL_BUCKETS,
             C.TASK_ASSOC: len(C.GENRES)}[task]
        ranges.append(set(range(off, off + n)))
    assert max(max(r) for r in ranges) < C.K_JOINT
    for i in range(len(ranges)):
        for j in range(i + 1, len(ranges)):
            assert not (ranges[i] & ranges[j])


def test_reward_formula_is_two_thirds_global():
    r_global, r_indiv = 0.8, 0.2
    r = (C.REWARD_WEIGHTS[0] * r_global + C.REWARD_WEIGHTS[1] * r_indiv) / 3.0
    assert abs(r - (2 * 0.8 + 0.2) / 3) < 1e-12


def test_softmax_normalizes():
    p = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float32))
    assert np.allclose(p.sum(1), 1.0)
    assert p[0, 2] > p[0, 1] > p[0, 0]


def test_growth_creates_neurons_and_keeps_capacity(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "STATE", str(tmp_path))
    monkeypatch.setattr(C, "LAYERS", 2)
    monkeypatch.setattr(C, "N_NEURONS", 16)
    monkeypatch.setattr(C, "CAPACITY", 24)
    from src.network import Net, create_state
    create_state(seed=1)
    net = Net()
    assert net.active.tolist() == [16, 16]
    created = net.grow(0, [3, 4], "test")
    assert created == 8
    assert net.active[0] == 24
    assert net.meta["created_neurons"] == 8
    assert net.grow(0, [1], "test") == 0        # capacity reached, no overflow
    assert net.active[0] == 24
    # a created neuron is a real neuron: it produces logits
    x = np.random.default_rng(0).standard_normal((3, C.DIM_INTERNAL)).astype(np.float32)
    z, a, O, W, logits, p = net.forward(0, x)
    assert logits.shape == (3, C.K_JOINT)
    assert np.allclose(p.sum(1), 1.0)


def test_cycle_updates_parameters_and_returns_rewards(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "STATE", str(tmp_path))
    monkeypatch.setattr(C, "LAYERS", 2)
    monkeypatch.setattr(C, "N_NEURONS", 32)
    monkeypatch.setattr(C, "CAPACITY", 40)
    from src.network import Net, create_state
    create_state(seed=2)
    net = Net()
    rng = np.random.default_rng(0)
    X = rng.standard_normal((8, C.DIM_INTERNAL)).astype(np.float32)
    Y = rng.integers(0, C.K_JOINT, size=8).astype(np.int32)
    before = np.array(net.reps[0, :32], copy=True)
    m = net.cycle(0, X, Y, lr=0.05)
    assert set(m) >= {"acc", "loss", "r_global", "r_indiv_mean", "transmissions"}
    assert 0.0 <= m["r_global"] <= 1.0
    assert 0.0 <= m["r_indiv_mean"] <= 1.0
    assert m["transmissions"] > 0
    assert not np.allclose(before, net.reps[0, :32])
