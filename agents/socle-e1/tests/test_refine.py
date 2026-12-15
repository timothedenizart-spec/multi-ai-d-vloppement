"""Tests for the iterative refinement loop (task T1-03)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from pulse.refine import GRURefiner, RefinementLoop, ResidualRefiner


class Probe(nn.Module):
    """Records whether each step received a live graph, and applies a tanh map."""

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor(1.0))
        self.seen: list[bool] = []

    def forward(self, z, ctx=None):
        self.seen.append(bool(z.requires_grad))
        return torch.tanh(z * self.w)


class Shift(nn.Module):
    def forward(self, z, ctx=None):
        return z + 1.0


def test_shapes_and_trajectory():
    torch.manual_seed(0)
    r = GRURefiner(d_model=16, n_steps=4)
    out = r(torch.randn(2, 5, 16), return_trajectory=True)
    assert out["out"].shape == (2, 5, 16)
    assert len(out["trajectory"]) == 4
    assert all(t.shape == (2, 5, 16) for t in out["trajectory"])


def test_one_step_gradient_detaches_between_steps():
    loop = RefinementLoop(Probe(), n_steps=5)
    z0 = torch.randn(3, 4, requires_grad=True)
    loop(z0)
    assert loop.step_fn.seen == [False, False, False, False, True]


def test_full_gradient_when_detach_disabled():
    loop = RefinementLoop(Probe(), n_steps=4)
    z0 = torch.randn(3, 4, requires_grad=True)
    loop(z0, detach_between_steps=False)
    assert loop.step_fn.seen == [True, True, True, True]


def test_damp_one_returns_exactly_the_step():
    loop = RefinementLoop(Shift(), n_steps=1, damp=1.0)
    z0 = torch.zeros(2, 3)
    assert torch.allclose(loop(z0)["final"], torch.ones(2, 3))


def test_invalid_damping_is_rejected():
    with pytest.raises(ValueError):
        RefinementLoop(Shift(), n_steps=4, damp=0.0)
    with pytest.raises(ValueError):
        RefinementLoop(Shift(), n_steps=4, damp=1.5)


def test_stable_over_16_steps_no_nan():
    torch.manual_seed(0)
    r = GRURefiner(d_model=16, n_steps=16)
    out = r(torch.randn(4, 12, 16) * 3.0)["out"]
    assert torch.isfinite(out).all()
    assert float(out.abs().max().detach()) < 10.0


def test_determinism():
    x = torch.randn(2, 6, 16)
    torch.manual_seed(3)
    a = GRURefiner(d_model=16, n_steps=4)(x)["out"]
    torch.manual_seed(3)
    b = GRURefiner(d_model=16, n_steps=4)(x)["out"]
    assert torch.equal(a, b)


def test_parameter_budget_and_depth():
    r = GRURefiner(d_model=32, n_steps=8)
    assert r.num_parameters() < 100_000
    assert r.n_steps >= 8
    assert r.blocks <= 2
    assert r.effective_depth >= 8


def test_gradient_reaches_all_parameters():
    torch.manual_seed(0)
    r = GRURefiner(d_model=16, n_steps=6)
    loss = r(torch.randn(2, 7, 16))["out"].pow(2).mean()
    loss.backward()
    for name, p in r.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(p.grad).all()


def test_output_depends_on_input():
    torch.manual_seed(0)
    r = GRURefiner(d_model=16, n_steps=2).eval()
    x = torch.randn(1, 4, 16)
    with torch.no_grad():
        a = r(x)["out"]
        b = r(x + 1.0)["out"]
    assert not torch.allclose(a, b)


def test_bad_input_rejected():
    r = GRURefiner(d_model=16, n_steps=2)
    with pytest.raises(ValueError):
        r(torch.randn(2, 4, 8))
    with pytest.raises(ValueError):
        r(torch.randn(2, 4))
    with pytest.raises(ValueError):
        RefinementLoop(Shift(), n_steps=0)


def test_residual_refiner_shapes_and_trajectory():
    torch.manual_seed(0)
    r = ResidualRefiner(d_model=16, n_steps=8)
    out = r(torch.randn(2, 5, 16), return_trajectory=True)
    assert out["out"].shape == (2, 5, 16)
    assert len(out["trajectory"]) == 8
    assert r.effective_depth == 8
    assert r.num_parameters() < 100_000


def test_residual_steps_do_not_collapse():
    """The loop must keep moving: cosine between steps stays below 0.99."""
    torch.manual_seed(0)
    r = ResidualRefiner(d_model=32, n_steps=8).eval()
    x = torch.randn(4, 6, 32)
    with torch.no_grad():
        states = r(x, return_trajectory=True)["trajectory"]
        cos = [
            float(torch.nn.functional.cosine_similarity(a[:, -1], b[:, -1], dim=-1).mean())
            for a, b in zip(states, states[1:])
        ]
    assert max(cos) < 0.99, cos


def test_residual_is_finite_over_many_steps():
    torch.manual_seed(0)
    r = ResidualRefiner(d_model=16, n_steps=16)
    out = r(torch.randn(4, 12, 16) * 3.0)["out"]
    assert torch.isfinite(out).all()
    assert float(out.abs().max().detach()) < 10.0


def test_residual_gradient_reaches_all_parameters():
    torch.manual_seed(0)
    r = ResidualRefiner(d_model=16, n_steps=6)
    r(torch.randn(2, 7, 16))["out"].pow(2).mean().backward()
    for name, p in r.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(p.grad).all()


def test_pulse_rejects_unknown_refiner():
    from pulse.model import PULSE

    with pytest.raises(ValueError):
        PULSE(vocab_size=16, d_model=16, n_heads=4, refiner="magic")


def test_cross_refiner_shapes_and_non_collapse():
    from pulse.refine import CrossAttnRefiner

    torch.manual_seed(0)
    r = CrossAttnRefiner(d_model=32, n_steps=8).eval()
    x = torch.randn(4, 7, 32)
    with torch.no_grad():
        out = r(x, return_trajectory=True)
        cos = [
            float(torch.nn.functional.cosine_similarity(a[:, -1], b[:, -1], dim=-1).mean())
            for a, b in zip(out["trajectory"], out["trajectory"][1:])
        ]
    assert out["out"].shape == (4, 7, 32)
    assert len(out["trajectory"]) == 8
    assert max(cos) < 0.99, cos
    assert r.num_parameters() < 200_000


def test_cross_refiner_is_causal():
    """Changing a future input must not change an earlier output."""
    from pulse.refine import CrossAttnRefiner

    torch.manual_seed(0)
    r = CrossAttnRefiner(d_model=16, n_steps=4).eval()
    x = torch.randn(1, 8, 16)
    y = x.clone()
    y[:, 5:] = torch.randn(1, 3, 16)
    with torch.no_grad():
        a, b = r(x)["out"], r(y)["out"]
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-5)
    assert not torch.allclose(a[:, 5:], b[:, 5:], atol=1e-5)


def test_cross_refiner_gradient_reaches_all_parameters():
    from pulse.refine import CrossAttnRefiner

    torch.manual_seed(0)
    r = CrossAttnRefiner(d_model=16, n_steps=4)
    r(torch.randn(2, 5, 16))["out"].pow(2).mean().backward()
    for name, p in r.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(p.grad).all()
