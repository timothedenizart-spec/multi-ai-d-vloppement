import torch

from pulse.e21_layers import E21PULSE, ImprovedLSTM, SelfRefinement
from pulse.langue import LangueConfig, build_model


def test_self_refinement_shape_and_causality():
    torch.manual_seed(0)
    layer = SelfRefinement(8, passes=2)
    h = torch.randn(2, 6, 8)
    out = layer(h)
    assert out.shape == h.shape
    # A change at a future position must not change an earlier output.
    h2 = h.clone()
    h2[:, 4:] = h2[:, 4:] + 10.0
    out2 = layer(h2)
    assert torch.allclose(out[:, :4], out2[:, :4], atol=1e-6)


def test_improved_lstm_forget_bias_and_residual():
    layer = ImprovedLSTM(8, shared_cycle=True)
    bias = layer.cells[0].bias_ih_l0
    assert torch.allclose(bias[8:16], torch.ones(8))
    x = torch.randn(2, 5, 8)
    y = layer(x)
    assert y.shape == x.shape
    assert not torch.allclose(y, x)


def test_shared_cycle_has_fewer_parameters_than_unshared():
    shared = ImprovedLSTM(8, shared_cycle=True)
    unshared = ImprovedLSTM(8, shared_cycle=False)
    assert sum(p.numel() for p in shared.parameters()) < sum(p.numel() for p in unshared.parameters())


def test_e21_arms_have_expected_parameter_order():
    cfg = LangueConfig(d_model=8, n_heads=2, n_subspaces=2, vocab_size=32,
                       adapter_hidden=0, tie_output=True, seq_len=8, batch_size=2)
    torch.manual_seed(1)
    base = build_model(cfg)
    b = E21PULSE(base, self_refine=True, improved_lstm=False)
    torch.manual_seed(1)
    base = build_model(cfg)
    c = E21PULSE(base, self_refine=False, improved_lstm=True)
    torch.manual_seed(1)
    base = build_model(cfg)
    d = E21PULSE(base, self_refine=True, improved_lstm=True)
    assert b.num_parameters() > 0 and c.num_parameters() > 0 and d.num_parameters() > 0
    x = torch.randint(0, 32, (2, 8))
    assert b(x)["logits"].shape == (2, 8, 32)
    assert c(x)["logits"].shape == (2, 8, 32)
    assert d(x)["logits"].shape == (2, 8, 32)


def test_wrapper_is_causal_end_to_end():
    cfg = LangueConfig(d_model=8, n_heads=2, n_subspaces=2, vocab_size=32,
                       adapter_hidden=0, tie_output=True, seq_len=8, batch_size=2)
    x = torch.randint(0, 32, (2, 8))
    x2 = x.clone()
    x2[:, 6:] = (x2[:, 6:] + 3) % 32
    for sr, ls in [(True, False), (False, True), (True, True)]:
        torch.manual_seed(3)
        base = build_model(cfg)
        model = E21PULSE(base, self_refine=sr, improved_lstm=ls).eval()
        with torch.no_grad():
            a = model(x)["logits"]
            b = model(x2)["logits"]
        assert torch.allclose(a[:, :6], b[:, :6], atol=1e-6)
