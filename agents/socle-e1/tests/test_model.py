"""Tests for the assembled PULSE model (task T1-07)."""

from __future__ import annotations

import pytest
import torch

from pulse import tasks
from pulse.model import PULSE


def small(**kw):
    torch.manual_seed(0)
    params = dict(vocab_size=tasks.VOCAB_SIZE, d_model=32, n_heads=4, n_ticks=2, n_steps=2)
    params.update(kw)
    return PULSE(**params)


def test_shapes_and_finiteness():
    model = small()
    x = torch.randint(0, tasks.VOCAB_SIZE, (2, 9))
    out = model(x, return_aux=True)
    assert out["logits"].shape == (2, 9, tasks.VOCAB_SIZE)
    assert out["aux_logits"].shape == (2, 9, tasks.VOCAB_SIZE)
    assert torch.isfinite(out["logits"]).all()


def test_parameter_budget():
    torch.manual_seed(0)
    model = PULSE()
    n = model.num_parameters()
    assert n < 5_000_000, n
    assert model.n_branches == 0


def test_causality():
    model = small().eval()
    x = torch.randint(0, tasks.VOCAB_SIZE, (2, 10))
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 5) % tasks.VOCAB_SIZE
    with torch.no_grad():
        a = model(x)["logits"]
        b = model(x2)["logits"]
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
    assert not torch.allclose(a[:, -1], b[:, -1])


def test_grow_does_not_change_logits():
    model = small().eval()
    x = torch.randint(0, tasks.VOCAB_SIZE, (2, 8))
    with torch.no_grad():
        before = model(x)["logits"]
    assert model.grow() == 1
    assert model.n_branches == 1
    with torch.no_grad():
        after = model(x)["logits"]
    assert (after - before).abs().max() < 1e-6


def test_grow_twice_and_new_branch_is_trainable():
    model = small()
    model.grow(2)
    assert model.n_branches == 2
    x = torch.randint(0, tasks.VOCAB_SIZE, (2, 7))
    loss = model(x)["logits"].pow(2).mean()
    loss.backward()
    for g in model.gates:
        assert g.grad is not None
        assert abs(float(g.grad)) > 0
    for branch in model.branches:
        assert any(p.grad is not None for p in branch.parameters())


def test_causality_survives_growth():
    model = small()
    model.grow()
    model.eval()
    x = torch.randint(0, tasks.VOCAB_SIZE, (1, 6))
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 3) % tasks.VOCAB_SIZE
    with torch.no_grad():
        assert torch.allclose(
            model(x)["logits"][:, :-1], model(x2)["logits"][:, :-1], atol=1e-6
        )


def test_byte_path_shapes():
    model = small()
    symbols = torch.randint(0, 256, (2, 12))
    entropy = torch.rand(2, 12)
    h = model.encode_bytes(symbols, entropy)
    assert h.shape == (2, 12, 32)
    assert torch.isfinite(h).all()


def test_gradients_are_finite():
    model = small()
    x = torch.randint(0, tasks.VOCAB_SIZE, (2, 8))
    y = torch.randint(0, tasks.VOCAB_SIZE, (2, 8))
    logits = model(x)["logits"]
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        assert torch.isfinite(p.grad).all(), name
    assert model.head.weight.grad is not None


def test_loss_decreases_on_a_fixed_batch():
    """A short optimisation must reduce the loss: the model really trains."""
    torch.manual_seed(0)
    model = small(n_steps=3)
    batch = tasks.make("copy", seed=0, batch_size=4, length=17)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    def loss_of():
        logits = model(batch.x)["logits"]
        return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.y.reshape(-1))

    first = float(loss_of().detach())
    for _ in range(60):
        opt.zero_grad()
        loss = loss_of()
        loss.backward()
        opt.step()
    last = float(loss_of().detach())
    assert last < first, (first, last)


def test_determinism():
    x = torch.randint(0, tasks.VOCAB_SIZE, (2, 6))
    torch.manual_seed(4)
    a = PULSE(vocab_size=tasks.VOCAB_SIZE, d_model=32, n_heads=4, n_ticks=2, n_steps=2)(x)["logits"]
    torch.manual_seed(4)
    b = PULSE(vocab_size=tasks.VOCAB_SIZE, d_model=32, n_heads=4, n_ticks=2, n_steps=2)(x)["logits"]
    assert torch.equal(a, b)


def test_bad_input():
    model = small()
    with pytest.raises(ValueError):
        model(torch.zeros(3, dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.full((1, 4), tasks.VOCAB_SIZE, dtype=torch.long))
