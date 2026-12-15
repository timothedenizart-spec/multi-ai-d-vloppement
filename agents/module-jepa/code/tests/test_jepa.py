"""Unit tests for the JEPA module (pass 2), the LM, the tokenizer and the metrics.

Run: .venv/bin/python -m pytest tests -q
"""

import math
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pulse import metrics
from pulse.jepa import JepaModule, covariance_loss, jepa_loss, variance_loss
from pulse.model import TinyLM, lm_loss, n_params
from pulse.tokenizer import BPETokenizer

V, D, CTX, SPLIT, SEG = 64, 32, 80, 16, 8
HORIZONS = (1, 4, 8)


def _tokens(batch=4, ctx=CTX, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (batch, ctx + 1), generator=g)


@pytest.fixture(scope="module")
def jepa():
    torch.manual_seed(0)
    return JepaModule(V, d_latent=D, ctx=CTX, split=SPLIT, seg=SEG, horizons=HORIZONS, n_head=4)


def test_tokenizer_roundtrip():
    text = "Le chat dort. Élise mange une pomme, puis elle rit!\n"
    tok = BPETokenizer.train(text * 20, vocab_size=300)
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert max(ids) < tok.vocab_size


def test_lm_shapes_and_causality():
    torch.manual_seed(0)
    lm = TinyLM(V, d_model=32, n_layer=2, n_head=4, ctx=CTX).eval()
    idx = _tokens()
    logits, h = lm(idx[:, :-1], return_hidden=True)
    assert logits.shape == (4, CTX, V)
    assert h.shape == (4, CTX, 32)

    k = 7
    idx2 = idx.clone()
    idx2[:, k] = (idx2[:, k] + 3) % V
    with torch.no_grad():
        a = lm(idx[:, :-1])
        b = lm(idx2[:, :-1])
    assert torch.allclose(a[:, :k], b[:, :k], atol=1e-6)
    assert not torch.allclose(a[:, k:], b[:, k:], atol=1e-6)


def test_multi_horizon_shapes_and_distinct_targets(jepa):
    idx = _tokens()
    z_hats, z_targets, z_pool = jepa(idx)
    assert len(z_hats) == len(HORIZONS) == len(z_targets)
    for z in z_hats + z_targets:
        assert z.shape == (4, D)
    # different horizons must look at different segments
    assert not torch.allclose(z_targets[0], z_targets[1], atol=1e-6)
    assert not torch.allclose(z_targets[1], z_targets[2], atol=1e-6)
    # the last horizon must fit inside the window
    assert SPLIT + max(HORIZONS) * SEG <= CTX


def test_target_encoder_no_gradient_and_ema(jepa):
    idx = _tokens()
    z_hats, z_targets, z_pool = jepa(idx)
    loss, _ = jepa_loss(z_hats, z_targets, z_pool, whiten=jepa.whiten)
    loss.backward()
    for p in jepa.target_encoder.parameters():
        assert not p.requires_grad
        assert p.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in jepa.ctx_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in jepa.predictor.parameters())

    before = [p.detach().clone() for p in jepa.target_encoder.parameters()]
    src = [p.detach().clone() for p in jepa.ctx_encoder.parameters()]
    jepa.ema_update(0.5)
    for b, t, s in zip(before, jepa.target_encoder.parameters(), src):
        assert torch.allclose(t, 0.5 * b + 0.5 * s, atol=1e-6)
        assert t.grad is None


def test_predictor_has_no_future_leak(jepa):
    idx = _tokens()
    with torch.no_grad():
        z_hats, z_targets, _ = jepa(idx)
        idx2 = idx.clone()
        idx2[:, SPLIT:] = (idx2[:, SPLIT:] + 5) % V
        z_hats2, z_targets2, _ = jepa(idx2)
    for a, b in zip(z_hats, z_hats2):
        assert torch.allclose(a, b, atol=1e-6)
    assert not torch.allclose(z_targets[0], z_targets2[0], atol=1e-6)


def test_context_encoder_sees_only_context(jepa):
    idx = _tokens()
    with torch.no_grad():
        zc1 = jepa.ctx_encoder(idx[:, :SPLIT])
        mod = idx.clone()
        mod[:, SPLIT:] = (mod[:, SPLIT:] + 1) % V
        zc2 = jepa.ctx_encoder(mod[:, :SPLIT])
    assert torch.allclose(zc1, zc2)


def test_injection_touches_only_future_positions():
    torch.manual_seed(0)
    lm = TinyLM(V, d_model=32, n_layer=1, n_head=4, ctx=CTX).eval()
    idx = _tokens()
    vec = torch.randn(4, 32)
    with torch.no_grad():
        a = lm(idx[:, :-1])
        b = lm(idx[:, :-1], inject=vec, inject_from=SPLIT)
    assert torch.allclose(a[:, :SPLIT], b[:, :SPLIT], atol=1e-6)
    assert not torch.allclose(a[:, SPLIT:], b[:, SPLIT:], atol=1e-6)


def test_vicreg_terms_and_collapse_detection():
    n, d = 256, D
    collapsed = torch.ones(n, 1) @ torch.randn(1, d)
    assert variance_loss(collapsed).item() > 0.5
    healthy = torch.randn(n, d)
    assert covariance_loss(collapsed).item() < 1e-8
    assert covariance_loss(healthy).item() < covariance_loss(collapsed).item() + 1.0
    stats = metrics.latent_stats(collapsed.numpy())
    assert stats["eff_rank"] < 2.0
    assert stats["dead_frac"] > 0.9
    hs = metrics.latent_stats(healthy.numpy())
    assert hs["eff_rank"] > 12 and hs["dead_frac"] == 0.0


def test_whitening_restores_rank():
    """Periodic whitening must raise the effective rank of an anisotropic latent set."""
    torch.manual_seed(0)
    jm = JepaModule(V, d_latent=D, ctx=CTX, split=SPLIT, seg=SEG, horizons=HORIZONS,
                    n_head=4, whiten_eps=1e-4)
    idx = _tokens(batch=256, seed=3)
    with torch.no_grad():
        _, fut = jm._split_src(idx, None)
        # make the target encoder anisotropic: 24 of 32 dimensions nearly silent
        jm.target_encoder.ln_f.weight[8:] = 0.01
        Z = torch.cat(jm._targets(fut), dim=0)
        aniso_rank = metrics.latent_stats(Z.numpy())["eff_rank"]
        lam_min, lam_max = jm.update_whitening(idx=idx)
        Zw = jm.whiten(Z)
        white_rank = metrics.latent_stats(Zw.numpy())["eff_rank"]
        cov = torch.cov(Zw.T)
    assert lam_min > 0 and lam_max > lam_min
    assert torch.isfinite(Zw).all()
    assert abs(float(Zw.mean())) < 1e-4
    assert white_rank > aniso_rank + 2.0
    diag = torch.diagonal(cov)
    # dominant directions are standardized to ~1
    assert (diag[:8] > 0.5).all() and (diag[:8] < 2.0).all()
    # silent directions are boosted far above their raw variance (clamped by whiten_eps)
    raw_var = Z.var(dim=0)
    assert (diag[8:] > 10 * raw_var[8:]).all()
    off = cov - torch.diag(diag)
    assert off.abs().max() < 0.5


def test_rank_row_has_all_keys(jepa):
    batches = [_tokens(batch=8, seed=s).numpy() for s in (1, 2)]
    row = metrics.latent_rank_row(jepa, batches)
    for key in ("eff_rank_target", "eff_rank_ratio_target", "dead_frac_target", "eff_rank_pred"):
        assert key in row
    for hz in HORIZONS:
        assert f"cos_pred_h{hz}" in row and f"cos_copy_h{hz}" in row
    assert 0.0 <= row["eff_rank_ratio_target"] <= 1.0


def test_shared_hidden_aux_loss_reaches_the_lm():
    torch.manual_seed(0)
    lm = TinyLM(V, d_model=32, n_layer=1, n_head=4, ctx=CTX)
    jm = JepaModule(V, d_latent=D, ctx=CTX, split=SPLIT, seg=SEG, horizons=HORIZONS, d_in=32)
    idx = _tokens()
    x, y = idx[:, :-1], idx[:, 1:]
    logits, h = lm(x, return_hidden=True)
    z_hats, z_t, z_pool = jm(h=h)
    aux, _ = jepa_loss(z_hats, z_t, z_pool, whiten=jm.whiten)
    lm_loss(logits, y).add(0.1 * aux).backward()
    assert jm.ctx_encoder.in_proj.weight.grad is not None
    assert jm.ctx_encoder.in_proj.weight.grad.abs().sum() > 0
    assert lm.tok_emb.weight.grad is not None and lm.tok_emb.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in jm.target_encoder.parameters())


def test_bpc_arithmetic():
    assert abs(metrics.bpc_from_nats(math.log(V), 2.0) - math.log2(V) / 2.0) < 1e-9
    assert metrics.bpc_from_nats(0.0, 3.0) == 0.0


def test_lm_param_budget():
    lm = TinyLM(512, d_model=88, n_layer=2, n_head=4, ctx=128)
    assert 130_000 <= n_params(lm) <= 300_000


def test_loss_is_finite_and_gradients_flow_for_all_arms():
    torch.manual_seed(0)
    lm = TinyLM(V, d_model=32, n_layer=1, n_head=4, ctx=CTX)
    jm = JepaModule(V, d_latent=D, ctx=CTX, split=SPLIT, seg=SEG, horizons=HORIZONS)
    proj = torch.nn.Linear(D, 32)
    idx = _tokens()
    x, y = idx[:, :-1], idx[:, 1:]
    z_hats, z_t, z_pool = jm(x)
    aux, _ = jepa_loss(z_hats, z_t, z_pool, whiten=jm.whiten)
    loss = lm_loss(lm(x, inject=proj(z_hats[0]), inject_from=SPLIT), y) + 0.1 * aux
    assert torch.isfinite(loss)
    loss.backward()
    assert proj.weight.grad is not None and proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in jm.target_encoder.parameters())


def test_eval_loss_deterministic_and_injection_path():
    torch.manual_seed(0)
    lm = TinyLM(V, d_model=32, n_layer=1, n_head=4, ctx=CTX)
    jm = JepaModule(V, d_latent=D, ctx=CTX, split=SPLIT, seg=SEG, horizons=HORIZONS)
    proj = torch.nn.Linear(D, 32)
    batches = [_tokens(seed=1).numpy(), _tokens(seed=2).numpy()]
    l1 = metrics.eval_loss(lm, batches, inject_proj=proj, jepa=jm, inject=True)
    l2 = metrics.eval_loss(lm, batches, inject_proj=proj, jepa=jm, inject=True)
    assert abs(l1 - l2) < 1e-6
    assert math.isfinite(l1)
