"""Tests for the CTM-style synchronization core (task T2)."""

from __future__ import annotations

import pytest
import torch

from pulse.ctm import CTMCore


def build(**kw):
    torch.manual_seed(0)
    return CTMCore(d_model=16, n_ticks=3, window=4, vocab_size=32, **kw)


def test_output_shapes():
    core = build()
    x = torch.randn(2, 9, 16)
    out = core(x, return_states=True)
    assert out["logits"].shape == (2, 3, 9, 32)
    assert out["latents"].shape == (2, 3, 9, 16)
    assert out["synchronization"].shape == (2, 3, 9, 16, 16)
    assert out["final"].shape == (2, 9, 32)
    assert torch.isfinite(out["logits"]).all()


def test_synchronization_is_symmetric_and_trace_normalized():
    core = build()
    out = core(torch.randn(2, 7, 16), return_states=True)
    state = out["synchronization"]
    assert torch.allclose(state, state.transpose(-1, -2), atol=1e-5)
    trace = state.diagonal(dim1=-2, dim2=-1).sum(-1)
    assert torch.allclose(trace, torch.full_like(trace, 16.0), atol=1e-3)


def test_state_does_not_explode_over_ticks():
    core = build()
    out = core(torch.randn(3, 8, 16) * 10.0, return_states=True)
    norms = out["latents"].norm(dim=-1).detach()
    assert torch.isfinite(norms).all()
    assert float(norms.max()) < 100.0
    assert float(out["logits"].abs().max().detach()) < 1e3


def test_decay_is_learnable_and_bounded():
    core = build()
    rho = core.sync.decay().detach()
    assert 0.0 < float(rho) < 1.0
    assert core.sync.raw_decay.requires_grad


def test_determinism():
    x = torch.randn(2, 5, 16)
    torch.manual_seed(1)
    a = CTMCore(d_model=16, n_ticks=2)(x)["logits"]
    torch.manual_seed(1)
    b = CTMCore(d_model=16, n_ticks=2)(x)["logits"]
    assert torch.equal(a, b)


def test_gradients_flow_everywhere():
    core = build()
    out = core(torch.randn(2, 6, 16))
    loss = out["logits"].pow(2).mean()
    loss.backward()
    for name, param in core.named_parameters():
        assert param.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"non finite gradient for {name}"
    assert core.nlm.history_weight.grad.abs().sum() > 0
    assert core.sync.raw_decay.grad is not None


def test_parameter_budget():
    core = CTMCore(d_model=32, n_ticks=4)
    assert core.num_parameters() < 10_000


def test_positions_are_independent_causal_cells():
    """The core mixes time (ticks) but never leaks across sequence positions."""
    core = build().eval()
    x = torch.randn(1, 6, 16)
    x2 = x.clone()
    x2[:, -1] += 5.0
    with torch.no_grad():
        a = core(x)["logits"]
        b = core(x2)["logits"]
    assert torch.allclose(a[:, :, :-1], b[:, :, :-1], atol=1e-6)
    assert not torch.allclose(a[:, :, -1], b[:, :, -1])


def test_bad_input_is_rejected():
    core = build()
    with pytest.raises(ValueError):
        core(torch.randn(2, 5, 8))
    with pytest.raises(ValueError):
        core(torch.randn(5, 8))


def test_sync_state_memory_is_bounded():
    """S is (B, ticks, L, d, d); at the project scale this stays small."""
    core = build()
    out = core(torch.randn(4, 32, 16), return_states=True)
    elements = out["synchronization"].numel()
    assert elements == 4 * 3 * 32 * 16 * 16
    assert elements * 4 < 1024 * 1024  # < 1 MiB in float32
