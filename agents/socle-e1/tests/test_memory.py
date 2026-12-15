"""Tests for the associative memory (task T1-04)."""

from __future__ import annotations

import pytest
import torch

from pulse.memory import AssociativeMemory, DeltaNetMemory, NGramMemory


def test_delta_shapes():
    m = DeltaNetMemory(d_model=16, n_heads=4)
    out = m(torch.randn(2, 7, 16))
    assert out["out"].shape == (2, 7, 16)
    assert torch.isfinite(out["out"]).all()


def test_delta_rule_by_hand():
    """With alpha = beta = 1 and an empty state, S must be exactly v k^T."""
    torch.manual_seed(0)
    m = DeltaNetMemory(d_model=8, n_heads=1)
    with torch.no_grad():
        m.alpha_gate.weight.zero_()
        m.alpha_gate.bias.fill_(20.0)
        m.beta_gate.weight.zero_()
        m.beta_gate.bias.fill_(20.0)
    x = torch.randn(1, 1, 8)
    out = m(x, return_state=True)
    k = out["k"][0, 0, 0]  # (dh,)
    v = out["v"][0, 0, 0]
    expected = torch.outer(v, k)
    assert torch.allclose(out["state"][0, 0], expected, atol=1e-5)
    # reading with the same key returns the stored value
    assert torch.allclose(torch.mv(out["state"][0, 0], k), v, atol=1e-5)


def test_delta_second_write_of_same_pair_changes_nothing():
    torch.manual_seed(0)
    m = DeltaNetMemory(d_model=8, n_heads=1)
    with torch.no_grad():
        m.alpha_gate.weight.zero_()
        m.alpha_gate.bias.fill_(20.0)
        m.beta_gate.weight.zero_()
        m.beta_gate.bias.fill_(20.0)
    x = torch.randn(1, 1, 8)
    s0 = m(x, return_state=True)["state"]
    s1 = m(torch.cat([x, x], dim=1), return_state=True)["state"]
    assert (s1 - s0).abs().max() < 1e-5


@pytest.mark.parametrize("length", [8, 64])
def test_delta_is_causal(length):
    torch.manual_seed(0)
    m = DeltaNetMemory(d_model=16, n_heads=4).eval()
    x = torch.randn(2, length, 16)
    x2 = x.clone()
    x2[:, -1] += 3.0
    with torch.no_grad():
        a = m(x)["out"]
        b = m(x2)["out"]
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
    assert not torch.allclose(a[:, -1], b[:, -1])


def test_delta_state_is_constant_size_in_length():
    m = DeltaNetMemory(d_model=16, n_heads=4)
    s_short = m(torch.randn(2, 8, 16), return_state=True)["state"]
    s_long = m(torch.randn(2, 64, 16), return_state=True)["state"]
    assert s_short.shape == s_long.shape == (2, 4, 4, 4)


def test_key_shift_stays_causal():
    m = DeltaNetMemory(d_model=16, n_heads=4, key_shift=1).eval()
    x = torch.randn(2, 10, 16)
    x2 = x.clone()
    x2[:, -1] += 2.0
    with torch.no_grad():
        assert torch.allclose(m(x)["out"][:, :-1], m(x2)["out"][:, :-1], atol=1e-6)


def test_key_shift_zero_uses_the_key_at_the_same_position():
    m = DeltaNetMemory(d_model=8, n_heads=1, key_shift=0)
    x = torch.randn(1, 5, 8)
    k = m(x, return_state=True)["k"]
    expected = torch.nn.functional.normalize(m.k_proj(x).view(1, 5, 1, 8), dim=-1)
    assert torch.allclose(k, expected, atol=1e-6)


def test_ngram_causality():
    torch.manual_seed(0)
    m = NGramMemory(d_model=16, sizes=(2, 3, 5)).eval()
    x = torch.randn(2, 12, 16)
    x2 = x.clone()
    x2[:, -1] += 4.0
    with torch.no_grad():
        assert torch.allclose(m(x)["out"][:, :-1], m(x2)["out"][:, :-1], atol=1e-6)
        assert not torch.allclose(m(x)["out"], m(x2)["out"])


def test_ngram_cosine_is_bounded():
    m = NGramMemory(d_model=16)
    out = m(torch.randn(2, 9, 16))
    assert out["cosine"].shape == (2, 9, 3)
    assert float(out["cosine"].min()) >= -1.0 - 1e-5
    assert float(out["cosine"].max()) <= 1.0 + 1e-5


def test_ngram_first_position_is_not_average_of_future():
    m = NGramMemory(d_model=4, sizes=(3,))
    x = torch.arange(12, dtype=torch.float32).view(1, 3, 4)
    pooled = m.pool(x)[0]
    assert torch.allclose(pooled[0, 0], x[0, 0])  # only x_0 is visible
    assert torch.allclose(pooled[0, 1], 0.5 * (x[0, 0] + x[0, 1]))


def test_associative_memory_shapes_and_grad():
    torch.manual_seed(0)
    m = AssociativeMemory(d_model=16, n_heads=4, key_shift=1)
    x = torch.randn(2, 6, 16, requires_grad=True)
    loss = m(x).pow(2).mean()
    loss.backward()
    assert x.grad is not None
    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all()


def test_parameter_budget():
    assert DeltaNetMemory(d_model=32, n_heads=4).num_parameters() < 20_000
    assert NGramMemory(d_model=32).num_parameters() < 20_000


def test_determinism():
    x = torch.randn(2, 6, 16)
    torch.manual_seed(5)
    a = DeltaNetMemory(d_model=16, n_heads=4)(x)["out"]
    torch.manual_seed(5)
    b = DeltaNetMemory(d_model=16, n_heads=4)(x)["out"]
    assert torch.equal(a, b)


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        DeltaNetMemory(d_model=10, n_heads=4)
    with pytest.raises(ValueError):
        DeltaNetMemory(d_model=16, n_heads=4)(torch.randn(2, 4, 8))
    with pytest.raises(ValueError):
        NGramMemory(d_model=16, sizes=())
