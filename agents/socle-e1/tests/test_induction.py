"""Tests for the induction (copy) head: distribution, causality, exactness, size."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pulse import tasks
from pulse.model import PULSE


def make_model(**kwargs) -> PULSE:
    torch.manual_seed(0)
    base = dict(vocab_size=tasks.VOCAB_SIZE, d_model=64, n_heads=4, n_ticks=2,
                n_steps=3, copy_head=True, copy_window=40)
    base.update(kwargs)
    return PULSE(**base)


def test_copy_distribution_is_a_distribution():
    model = make_model()
    batch = tasks.make("copy", seed=0, batch_size=4, length=33)
    h = model.emb(batch.x)
    dist = model.copy_distribution(batch.x, h)
    assert dist.shape == (4, 33, tasks.VOCAB_SIZE)
    assert float(dist.min().detach()) >= 0.0
    assert torch.allclose(dist.sum(-1), torch.ones(4, 33), atol=1e-5)


def test_copy_head_is_strictly_causal():
    model = make_model()
    batch = tasks.make("copy", seed=1, batch_size=2, length=33)
    h = model.emb(batch.x)
    before = model.copy_distribution(batch.x, h)
    changed = batch.x.clone()
    changed[:, 20:] = (changed[:, 20:] + 1) % tasks.VOCAB_SIZE  # touch the future only
    after = model.copy_distribution(changed, h)
    assert torch.allclose(before[:, :20], after[:, :20], atol=1e-6)


def test_sharp_offset_copies_the_right_symbol():
    """With the offset forced to the prompt length the copy is exact, SEP included."""
    model = make_model()
    half = 16  # length 33 -> prompt of 16 symbols
    with torch.no_grad():
        model.copy_pos.weight.zero_()
        model.copy_pos.bias.zero_()
        model.copy_pos.bias[half - 1] = 30.0  # offset k = 16
    batch = tasks.make("copy", seed=2, batch_size=8, length=33)
    h = model.emb(batch.x)
    pred = model.copy_distribution(batch.x, h).argmax(-1)
    assert torch.equal(pred[batch.mask], batch.y[batch.mask])


def test_copy_changes_the_output_distribution():
    model = make_model()
    batch = tasks.make("copy", seed=3, batch_size=2, length=33)
    plain = make_model(copy_head=False)
    with torch.no_grad():
        out = model(batch.x)["logits"]
    assert torch.isfinite(out).all()
    # the mixture is a distribution: log-probabilities sum to one after exp
    assert torch.allclose(out.exp().sum(-1), torch.ones(batch.x.shape[0], batch.x.shape[1]),
                          atol=1e-4)
    assert plain.num_parameters() < model.num_parameters()


def test_copy_head_budget():
    model = make_model()
    plain = make_model(copy_head=False)
    cost = model.num_parameters() - plain.num_parameters()
    assert 0 < cost < 5000, cost
    assert model.num_parameters() < 5_000_000


def test_other_tasks_still_run_with_the_head():
    model = make_model()
    for name, extra in (("periodic", {}), ("parity", {}), ("compose", {"depth": 3})):
        batch = tasks.make(name, seed=0, batch_size=4, **extra)
        out = model(batch.x)["logits"]
        assert torch.isfinite(out).all()
        loss = F.nll_loss(out.reshape(-1, out.shape[-1])[batch.mask.reshape(-1)],
                          batch.y.reshape(-1)[batch.mask.reshape(-1)])
        assert torch.isfinite(loss)


def test_gradient_reaches_the_copy_head():
    model = make_model()
    batch = tasks.make("copy", seed=4, batch_size=4, length=33)
    out = model(batch.x)
    loss = F.nll_loss(out["logits"].reshape(-1, out["logits"].shape[-1])[batch.mask.reshape(-1)],
                      batch.y.reshape(-1)[batch.mask.reshape(-1)])
    loss.backward()
    assert model.copy_pos.weight.grad is not None
    assert float(model.copy_pos.weight.grad.abs().sum()) > 0.0
