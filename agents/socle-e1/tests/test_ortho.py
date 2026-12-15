"""Tests for orthogonal subspaces and replay (task T1-05)."""

from __future__ import annotations

import pytest
import torch

from pulse.ortho import OrthoSubspaces, ReplayBuffer, gram_schmidt


def test_gram_schmidt_is_orthonormal():
    torch.manual_seed(0)
    q = gram_schmidt(torch.randn(8, 8))
    gram = q @ q.transpose(0, 1)
    assert torch.allclose(gram, torch.eye(8), atol=1e-5)


def test_gram_schmidt_survives_duplicate_rows():
    v = torch.randn(4, 6)
    stacked = torch.cat([v, v[:1]], dim=0)  # last row is colinear with row 0
    q = gram_schmidt(stacked)
    assert torch.isfinite(q).all()
    assert float(q[-1].norm()) == pytest.approx(0.0, abs=1e-6)


def test_subspaces_are_disjoint():
    s = OrthoSubspaces(d_model=32, n_subspaces=4)
    assert s.basis.shape == (4, 8, 32)
    assert s.overlap(0, 1) < 0.1
    assert s.overlap(1, 3) < 0.1
    assert s.overlap(0, 0) == pytest.approx(1.0, abs=1e-5)


def test_locking_and_project_out():
    s = OrthoSubspaces(d_model=32, n_subspaces=4, seed=1)
    assert s.locked == []
    k = s.acquire()
    assert k == 0 and s.locked == [0]
    v = s.subspace(0)[2]  # a vector inside the locked subspace
    assert float(s.project_out(v).norm()) < 1e-6


def test_project_out_keeps_the_orthogonal_part():
    s = OrthoSubspaces(d_model=32, n_subspaces=4, seed=2)
    s.lock(0)
    inside = s.subspace(0)[0]
    outside = s.subspace(1)[0]
    mixed = 3.0 * inside + 0.5 * outside
    cleaned = s.project_out(mixed)
    assert torch.allclose(cleaned, 0.5 * outside, atol=1e-5)
    assert float(cleaned.norm()) > 0.1


def test_project_out_with_nothing_locked_is_identity():
    s = OrthoSubspaces(d_model=32)
    x = torch.randn(4, 32)
    assert torch.allclose(s.project_out(x), x)


def test_orthogonalize_gives_a_unit_direction_outside_locked_spaces():
    s = OrthoSubspaces(d_model=32, n_subspaces=4, seed=3)
    s.lock(0)
    s.lock(1)
    v = s.orthogonalize(s.subspace(0)[0] + torch.randn(32))
    assert v.norm() == pytest.approx(1.0, abs=1e-5)
    rows = torch.cat([s.subspace(0), s.subspace(1)], dim=0)
    assert float((rows @ v).abs().max()) < 1e-6


def test_acquire_is_bounded():
    s = OrthoSubspaces(d_model=8, n_subspaces=2)
    s.acquire()
    s.acquire()
    with pytest.raises(RuntimeError):
        s.acquire()


def test_replay_capacity_and_wrap():
    buf = ReplayBuffer(capacity=32, d_model=4)
    for i in range(50):
        buf.add(torch.full((4,), float(i)), y=i % 32, task_id=i % 3)
    assert len(buf) == 32
    batch = buf.sample(8, seed=0)
    assert batch["x"].shape == (8, 4)
    assert batch["y"].dtype == torch.long
    assert buf.sample(8, seed=0)["y"].tolist() == batch["y"].tolist()


def test_replay_sample_is_reproducible_and_seed_dependent():
    buf = ReplayBuffer(capacity=16, d_model=2)
    for i in range(16):
        buf.add(torch.tensor([float(i), -float(i)]), y=i)
    a = buf.sample(6, seed=7)["x"]
    b = buf.sample(6, seed=7)["x"]
    c = buf.sample(6, seed=8)["x"]
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_replay_mix_shape():
    buf = ReplayBuffer(capacity=8, d_model=4)
    for i in range(8):
        buf.add(torch.randn(4), y=i)
    x = torch.randn(10, 4)
    y = torch.randint(0, 4, (10,))
    mixed_x, mixed_y = buf.mix(x, y, ratio=0.5, seed=1)
    assert mixed_x.shape == (15, 4) and mixed_y.shape == (15,)
    same_x, same_y = buf.mix(x, y, ratio=0.0)
    assert torch.equal(same_x, x) and torch.equal(same_y, y)


def test_replay_empty_and_shape_errors():
    buf = ReplayBuffer(capacity=4, d_model=4)
    with pytest.raises(RuntimeError):
        buf.sample(2)
    with pytest.raises(ValueError):
        buf.add(torch.randn(3, 4), y=torch.tensor([1, 2]))
    assert buf.mix(torch.randn(2, 4), torch.tensor([0, 1]))[0].shape == (2, 4)


def test_bad_arguments():
    with pytest.raises(ValueError):
        OrthoSubspaces(d_model=10, n_subspaces=4)
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=0)
    with pytest.raises(ValueError):
        gram_schmidt(torch.randn(3))
