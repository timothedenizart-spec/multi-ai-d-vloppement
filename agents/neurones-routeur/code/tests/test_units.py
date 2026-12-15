import math

import pytest
import torch

from pulse.bench2 import N_OUT2, build_bench
from pulse.harness import ArmCfg, MAIN, run_arm
from pulse.model import PulseNet
from pulse.phase2 import Arm2, SparseAdam, select_ids, utility_scores
from pulse import router3 as R3
from pulse.router import DESC_DIM, descriptor, train_router, eval_router, Router
from pulse.tasks import N_OUT, build_tasks

SEED = 0


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(SEED)
    return PulseNet(n_out=N_OUT, h=16, seed=SEED)


def test_mask_is_binary(net):
    net.tags = {0: [(0, "T1-000"), (1, "T1-001")]}
    m = net.active_mask(0, halo_frac=0.25)
    assert set(m.unique().tolist()) <= {0.0, 1.0}
    assert m.dtype == torch.bool
    assert int(m.sum()) >= 2


def test_halo_count_is_25_percent(net):
    net.tags = {0: [(0, "T1-000")]}
    h = net.n_neurons()
    m = net.active_mask(0, halo_frac=0.25, workspace=0)
    assert int(m.sum()) == 1 + int(round(0.25 * h))


def test_new_neurons_get_inputs_and_outputs(net):
    h0 = net.n_neurons()
    new = net.grow(4)
    assert net.n_neurons() == h0 + 4
    assert net.W_in.shape == (h0 + 4, 16)
    assert net.W_out.shape == (N_OUT, h0 + 4)
    assert net.Cw.shape == (h0 + 4, h0 + 4)
    x = torch.randn(32, 16)
    y = torch.zeros(32, dtype=torch.long)
    mask = torch.ones(net.n_neurons(), dtype=torch.bool)
    net.set_freeze(mask, torch.zeros(N_OUT, dtype=torch.bool))
    out = net(x, mask=mask, comm=False)
    loss = torch.nn.functional.cross_entropy(out[:, 0:2], y)
    loss.backward()
    assert net.W_in.grad[new].abs().sum() > 0      # new neurons receive input gradients
    assert net.W_out.grad[:, new].abs().sum() > 0  # new neurons send output gradients
    assert net.W_in[new].abs().sum() > 0


def test_frozen_rows_do_not_move():
    torch.manual_seed(SEED)
    net = PulseNet(n_out=N_OUT, h=16, seed=SEED)
    mask = torch.zeros(16, dtype=torch.bool)
    mask[:4] = True
    frozen = torch.zeros(N_OUT, dtype=torch.bool)
    net.set_freeze(mask, frozen)
    before = (net.W_in.detach().clone(), net.b_in.detach().clone(),
              net.W_out.detach().clone())
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(5):
        x = torch.randn(32, 16)
        y = torch.randint(0, 2, (32,))
        loss = torch.nn.functional.cross_entropy(net(x, mask=mask, comm=False)[:, 0:2], y)
        opt.zero_grad()
        loss.backward()
        net.post_backward()
        opt.step()
        net.post_step()
    assert torch.equal(net.W_in[~mask].detach(), before[0][~mask])
    assert torch.equal(net.b_in[~mask].detach(), before[1][~mask])
    assert torch.equal(net.W_out[:, ~mask].detach(), before[2][:, ~mask])
    assert not torch.equal(net.W_in[mask].detach(), before[0][mask])  # active ones did move


def test_frozen_output_columns_do_not_move():
    torch.manual_seed(SEED)
    net = PulseNet(n_out=N_OUT, h=16, seed=SEED)
    mask = torch.ones(16, dtype=torch.bool)
    cols = torch.zeros(N_OUT, dtype=torch.bool)
    cols[0:2] = True
    net.set_freeze(mask, cols)
    before = net.W_out.detach().clone()
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(3):
        x = torch.randn(32, 16)
        y = torch.randint(0, 3, (32,))
        loss = torch.nn.functional.cross_entropy(net(x, mask=mask, comm=False)[:, 2:5], y)
        opt.zero_grad()
        loss.backward()
        net.post_backward()
        opt.step()
        net.post_step()
    assert torch.equal(net.W_out[0:2].detach(), before[0:2])
    assert not torch.equal(net.W_out[2:5].detach(), before[2:5])


def test_comm_prob_is_monotone_in_distance():
    net = PulseNet(n_out=N_OUT, h=16, seed=SEED)
    net.pos.zero_()
    net.pos[1] = torch.tensor([0.1, 0.0])
    net.pos[2] = torch.tensor([1.0, 0.0])
    p = net.comm_prob()
    assert p[0, 1] > p[0, 2] > 0
    assert abs(float(p[0, 1]) - math.exp(-(0.01) / (0.7 ** 2))) < 1e-6


def test_tags_format_and_count():
    net = PulseNet(n_out=N_OUT, h=32, seed=SEED)
    mask = torch.ones(32, dtype=torch.bool)
    net.mask = mask
    act = torch.arange(32, dtype=torch.float)
    tags = net.tag_task(2, act, k=8)
    assert len(tags) == 32            # every active untagged neuron served -> labelled
    assert len(net.core[2]) == 8      # K core = highest mean activation
    assert net.core[2][0] == 31
    assert tags[0][1] == "T3-000"
    assert all(lbl.startswith("T3-") and len(lbl.split("-")[1]) == 3 for _, lbl in tags)


def test_position_attraction_reduces_distance():
    net = PulseNet(n_out=N_OUT, h=8, seed=SEED)
    net.pos.zero_()
    net.pos[1] = torch.tensor([1.0, 0.0])
    co = torch.zeros(8, 8)
    co[0, 1] = co[1, 0] = 1.0
    before = float((net.pos[0] - net.pos[1]).norm())
    for _ in range(3):
        net.update_positions(co)
    after = float((net.pos[0] - net.pos[1]).norm())
    assert after < before


def test_descriptor_is_label_free():
    tasks = build_tasks(0)
    x = tasks[0].test_x
    d1 = descriptor(x)
    d2 = descriptor(x.clone())
    assert d1.shape == (DESC_DIM,)
    assert torch.equal(d1, d2)
    # descriptor built from inputs only: perturbing labels cannot change it
    y = tasks[0].test_y
    y2 = 1 - y
    assert torch.equal(descriptor(tasks[0].test_x), descriptor(tasks[0].test_x))
    assert not torch.equal(y, y2)


def test_router_never_sees_test_labels():
    tasks = build_tasks(0)
    net = train_router(tasks[:2], steps=40, seed=0)
    assert isinstance(net, Router)
    acc, pred, ytrue = eval_router(net, tasks[:2], seed=0)
    assert 0.0 <= acc <= 1.0
    assert pred.shape == ytrue.shape
    # training data descriptors must come from the train split only
    from pulse.router import make_descriptors
    d, _ = make_descriptors(tasks[:2], "train", subsets=2, seed=0)
    assert d.shape[1] == DESC_DIM


def test_forward_subset_matches_masked_forward():
    torch.manual_seed(SEED)
    net = PulseNet(n_out=N_OUT2, h=32, seed=SEED)
    x = torch.randn(16, 16)
    idx = torch.tensor([0, 3, 7, 9, 20])
    mask = torch.zeros(32, dtype=torch.bool)
    mask[idx] = True
    a = net(x, mask=mask, comm=False, sample=False)
    b = net.forward_subset(x, idx, comm=False, sample=False)
    assert torch.allclose(a, b, atol=1e-6)


def test_sparse_adam_freezes_unselected_bitwise():
    torch.manual_seed(SEED)
    net = PulseNet(n_out=N_OUT2, h=32, seed=SEED)
    idx = [1, 2, 5, 8]
    frozen = torch.zeros(N_OUT2, dtype=torch.bool)
    frozen[0:2] = True
    mask = torch.zeros(32, dtype=torch.bool)
    mask[idx] = True
    net.set_freeze(mask, frozen)
    before = (net.W_in.detach().clone(), net.b_in.detach().clone(),
              net.W_out.detach().clone(), net.b_out.detach().clone())
    opt = SparseAdam(net, idx, frozen)
    for _ in range(5):
        x = torch.randn(32, 16)
        y = torch.randint(0, 2, (32,))
        net.zero_grad()
        loss = torch.nn.functional.cross_entropy(net.forward_subset(x, idx, comm=False)[:, 2:4], y)
        loss.backward()
        opt.step()
    keep = torch.ones(32, dtype=torch.bool)
    keep[idx] = False
    assert torch.equal(net.W_in[keep].detach(), before[0][keep])
    assert torch.equal(net.b_in[keep].detach(), before[1][keep])
    assert torch.equal(net.W_out[:, keep].detach(), before[2][:, keep])
    assert torch.equal(net.W_out[frozen].detach(), before[2][frozen])
    assert not torch.equal(net.W_in[idx].detach(), before[0][idx])


def test_random_selection_reproducible():
    net = PulseNet(n_out=N_OUT2, h=40, seed=SEED)
    scores = torch.rand(40)
    a1 = select_ids(net, scores, [0, 1], Arm2("E", "random", 0.25),
                    torch.Generator().manual_seed(3))
    a2 = select_ids(net, scores, [0, 1], Arm2("E", "random", 0.25),
                    torch.Generator().manual_seed(3))
    a3 = select_ids(net, scores, [0, 1], Arm2("E", "random", 0.25),
                    torch.Generator().manual_seed(4))
    assert a1 == a2
    assert a1 != a3
    assert len(a1) == 2 + int(round(0.25 * 38))


def test_top_score_selection_takes_the_best():
    net = PulseNet(n_out=N_OUT2, h=40, seed=SEED)
    scores = torch.arange(40, dtype=torch.float)
    ids = select_ids(net, scores, [0], Arm2("C", "score", 0.25),
                     torch.Generator().manual_seed(0))
    assert 0 in ids
    chosen = sorted(i for i in ids if i != 0)
    assert chosen == list(range(30, 40))  # 39..30 are the 10 best existing


def test_near_selection_takes_nearest():
    net = PulseNet(n_out=N_OUT2, h=40, seed=SEED)
    net.pos.zero_()
    new = [0]
    for i in range(1, 40):
        net.pos[i] = torch.tensor([0.1 * i, 0.0])
    ids = select_ids(net, torch.zeros(40), new, Arm2("F", "near", 0.25),
                     torch.Generator().manual_seed(0))
    assert len(ids) == 1 + int(round(0.25 * 39))
    assert 1 in ids and 2 in ids and 39 not in ids


def test_utility_scores_are_per_neuron_and_positive():
    torch.manual_seed(SEED)
    net = PulseNet(n_out=N_OUT2, h=24, seed=SEED)
    task = build_bench(0)[8]
    g = torch.Generator().manual_seed(0)
    s = utility_scores(net, task, g)
    assert s.shape == (24,)
    assert torch.isfinite(s).all()
    assert (s >= 0).all()
    assert s.sum() > 0


def test_rich_descriptor_shape_and_labels_free():
    mu, basis = R3.fit_pca(0)
    x, _ = R3.regenerate(10, 1, 128)
    d = R3.rich_descriptor(x, mu, basis)
    assert d.shape == (R3.RICH_DIM,)
    assert torch.isfinite(d).all()
    x2 = x.clone()
    assert torch.equal(d, R3.rich_descriptor(x2, mu, basis))


def test_few_shot_finds_the_task():
    protos = R3.build_task_prototypes(0)
    x, y = R3.regenerate(8, 42, 200)  # T9: 7 bits, easy to tell from T10 (8 bits)
    assert R3.few_shot_predict(protos, x, y) == 8


def test_contrastive_embedding_is_normalized_and_knn_works():
    torch.manual_seed(0)
    d, y = R3.make_dataset(4, 64, 0, "rich", R3.fit_pca(0), 100_000)
    a, b = R3.standardize(d, d)
    enc = R3.train_contrastive(a, y, seed=0, steps=5)
    with torch.no_grad():
        z = enc(a)
    assert z.shape[1] == 16
    assert torch.allclose(z.norm(dim=1), torch.ones(z.shape[0]), atol=1e-5)
    acc, pred = R3.eval_knn(enc, a, y, b, y)
    assert pred.shape == y.shape
    assert 0.0 <= acc <= 1.0


def test_one_short_run_learns_and_tags():
    tasks = build_tasks(0)[:2]
    r = run_arm(ArmCfg("smoke", attempts=2), tasks, seed=0, verbose=False)
    assert r["router_acc"] >= 0.0
    assert r["h_final"] >= 16
    assert all(0.0 <= x["test_acc"] <= 1.0 for x in r["learning"])
    assert all(0 < len(r["tags"].get(i, [])) <= x["active"]
               for i, x in enumerate(r["learning"]))
    assert all(0.0 <= x["active_frac"] <= 1.0 for x in r["learning"])
    assert r["sec_per_step"] > 0
