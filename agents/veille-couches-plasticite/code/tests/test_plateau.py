"""Focused tests for the plateau prototypes (adapter replacement, fast heads, calibration)."""
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapter_exp import (AdapterNet, DenseAdapter, MoEAdapter, PKMAdapter,
                         full_head_accuracy, make_adapter)
from bench import build_tasks
from versions_calib_exp import (RidgeHead, auroc, ece, fit_temperature, gate_from_conf,
                                ridge_fit, ridge_fit_select, rff, rff_matrix)


def test_adapter_params_and_macs():
    d = DenseAdapter()
    assert sum(p.numel() for p in d.parameters()) == 66112
    assert d.macs_per_token() == 65536
    m = MoEAdapter()
    assert sum(p.numel() for p in m.parameters()) == 59404
    assert m.macs_per_token() == 17152
    p = PKMAdapter()
    assert sum(p.numel() for p in p.parameters()) == 72800
    assert p.macs_per_token() == 7680
    pc = PKMAdapter(normalize=True)
    assert sum(q.numel() for q in pc.parameters()) == 72801
    assert pc.macs_per_token() == 7680
    # Ratios quoted in the report
    assert round(d.macs_per_token() / m.macs_per_token(), 2) == 3.82
    assert round(d.macs_per_token() / p.macs_per_token(), 2) == 8.53
    # Capacity controls: same MACs as MoE, and same params as MoE
    d134 = make_adapter("dense134")
    assert d134.macs_per_token() == m.macs_per_token() == 17152
    assert sum(q.numel() for q in d134.parameters()) == 17350
    d460 = make_adapter("dense460")
    assert sum(q.numel() for q in d460.parameters()) == 59404
    assert d460.macs_per_token() == 58880


def test_adapters_zero_init_and_learning():
    x = torch.randn(16, 64)
    for ad in [DenseAdapter(), MoEAdapter(), PKMAdapter(), PKMAdapter(normalize=True)]:
        ad.train()
        y = ad(x)
        assert y.shape == (16, 64)
        assert torch.allclose(y, torch.zeros_like(y), atol=1e-6)
        target = torch.randn(16, 64)
        loss = (y - target).pow(2).mean()
        loss.backward()
        opt = torch.optim.Adam(ad.parameters(), lr=1e-2)
        opt.step()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in ad.parameters())


def test_moe_routing_and_aux():
    torch.manual_seed(0)
    m = MoEAdapter()  # balanced, differentiable aux by default
    m.train()
    x = torch.randn(32, 64)
    y = m(x)
    assert torch.isfinite(y).all()
    assert m.last_aux is not None and torch.isfinite(m.last_aux)
    assert float(m.last_aux.detach()) >= -1e-9
    assert m.last_aux.requires_grad  # real gradient path to the gate
    (y.pow(2).mean() + 0.05 * m.last_aux).backward()
    assert m.gate.weight.grad is not None and m.gate.weight.grad.abs().sum() > 0
    out = m.gate(x)
    assert out.shape == (32, 12)
    # Legacy phase-2 mode is still reproducible and stays detached.
    legacy = MoEAdapter(aux_mode="switch_detached")
    legacy.train()
    legacy(x.detach())
    assert legacy.last_aux is not None and not legacy.last_aux.requires_grad


def test_pkm_product_key_factorisation():
    torch.manual_seed(0)
    p = PKMAdapter(normalize=False)
    x = torch.randn(5, 64)
    scores = p.slot_scores(x)
    assert scores.shape == (5, 1024)
    q = p.q(x)
    q1, q2 = q[:, :16], q[:, 16:]
    a = q1 @ p.K1.T
    b = q2 @ p.K2.T
    s3 = scores.view(5, 32, 32)
    assert torch.allclose(s3[:, 3, 7], a[:, 3] + b[:, 7], atol=1e-5)
    # i = id // m, j = id % m is a bijection on 0..m*m-1 -> no key collision
    ids = [0, 1, 31, 32, 513, 1023]
    pairs = [(i // 32, i % 32) for i in ids]
    assert len(set(pairs)) == len(ids)
    pc = PKMAdapter(normalize=True)
    sc = pc.slot_scores(x)
    assert torch.isfinite(sc).all() and sc.shape == (5, 1024)


def test_adapter_net_one_task_and_mask():
    torch.manual_seed(0)
    task = build_tasks(0)[0]
    net = AdapterNet(h=64, seed=0, kind="dense")
    before_in = net.W_in.detach().clone()
    before_ad = [p.detach().clone() for p in net.adapter.parameters()]
    net.train_task(task, rule="align_act", workspace=8, steps=3, seed=0)
    assert net.represent(task.test_x).shape == (task.test_x.shape[0], 64)
    acc = full_head_accuracy(net, [task])
    assert 0.0 <= acc["task_acc_full"] <= 1.0
    # inactive rows of W_in stay frozen; adapter parameters moved
    active = set(net._last_session_active)
    for i in range(64):
        if i not in active:
            assert torch.equal(net.W_in.detach()[i], before_in[i])
    assert any(not torch.equal(p.detach(), q) for p, q in zip(net.adapter.parameters(), before_ad))


def test_ridge_fast_head_learns_and_rff_shape():
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(10, 64, generator=g) * 2.0
    y = torch.arange(10).repeat_interleave(30)
    X = centers[y] + torch.randn(300, 64, generator=g) * 0.3
    rh, lam, val = ridge_fit_select(X, y, 10)
    assert isinstance(rh, RidgeHead)
    assert lam in (0.01, 0.1, 1.0, 10.0)
    with torch.no_grad():
        acc = float((rh.logits(X).argmax(1) == y).float().mean())
    assert acc > 0.95
    W = rff_matrix(64, 256, seed=0)
    assert rff(X, W).shape == (300, 64 + 256)
    rh2 = ridge_fit(rff(X, W), y, 10, lam=1.0)
    assert rh2.logits(rff(X[:7], W)).shape == (7, 10)


def test_calibration_metric_helpers():
    conf = torch.tensor([1.0, 1.0, 0.0, 0.0])
    correct = torch.tensor([True, True, False, False])
    assert ece(conf, correct) < 1e-6
    assert abs(auroc(torch.tensor([0.9, 0.8, 0.2, 0.1]),
                     torch.tensor([True, True, False, False])) - 1.0) < 1e-9
    logits = torch.randn(40, 10)
    y = torch.randint(0, 10, (40,))
    t = fit_temperature(logits, y)
    assert t > 0 and math.isfinite(t)
    nll_t = float(F.cross_entropy(logits / t, y))
    nll_1 = float(F.cross_entropy(logits, y))
    assert nll_t <= nll_1 + 1e-9  # grid includes T=1
    pred = logits.argmax(1)
    gc = gate_from_conf(conf, torch.tensor([0, 0, 1, 1]), torch.tensor([0, 0, 1, 1]),
                        conf, torch.tensor([0, 0, 1, 1]), torch.tensor([0, 0, 1, 1]),
                        0.5, torch.ones(4, dtype=torch.bool))
    assert gc["tau"] == 0.0 and gc["accepted_acc"] == 1.0 and gc["abstention"] == 0.0
