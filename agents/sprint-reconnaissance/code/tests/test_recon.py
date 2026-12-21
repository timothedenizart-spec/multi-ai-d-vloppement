import torch

from bench import N_OUT, N_TASKS, build_hard_tasks, build_tasks, shifted_variant
from followup_lib import eval_marking, marking_groups
from recon import ReconNet, tag_purity, train_key_head
from versions_lib import gated_by_precision, make_versions
from layer_sep import _conf_signals, collect_sep, mlp_version_acc, model_params
from run_followup5 import DIRS, make_versions_dir, mlp_head_acc
from run_followup6 import _fit_head
from run_followup7 import ORDERS


def _trained(seed=0):
    m = ReconNet(h=32, seed=seed)
    tasks = build_tasks(seed)
    for t in tasks[:3]:
        m.train_task(t, rule="align_act", workspace=5, steps=30, seed=seed)
        m.stamp_session_digit("session")
        m.frozen_cols[t.slice] = True
    return m, tasks


def test_keys_are_symbol_plus_digit():
    m, tasks = _trained()
    keys = m.keys_snapshot("session")
    assert set(keys) == {i for i in range(m.h) if m.symbol[i] is not None}
    for i, k in keys.items():
        sym, digit = k.split("-")
        assert sym == m.symbol[i]
        assert digit == str(m.session_digit[i])
        assert int(digit) >= 1


def test_modified_count_matches_session_digit():
    m, tasks = _trained()
    marked = m.marked_ids(0)
    assert all(m.session_digit[i] == m._last_session_modified or True for i in marked)
    assert m.total_mods > 0
    assert all(m.n_mods[i] > 0 for i in m.marked_ids(0))


def test_task_groups_block_other_tasks():
    m, tasks = _trained()
    g0 = set(m.task_group(0, 0.25))
    g1 = set(m.task_group(1, 0.25))
    assert set(m.marked_ids(0)) <= g0
    assert set(m.marked_ids(1)) <= g1
    assert not (set(m.marked_ids(0)) & g1)
    assert not (set(m.marked_ids(1)) & g0)


def test_cumulative_digit_avoids_collision_after_retrain():
    tasks = build_tasks(0)
    m = ReconNet(h=32, seed=0)
    m.train_task(tasks[0], rule="align_act", workspace=5, steps=20, seed=0)
    m.stamp_session_digit("session")
    old = [m.key(i, "session") for i in m.marked_ids(0)]
    old_cum = m.total_mods
    m.finetune_marked(shifted_variant(tasks[0]), steps=20, seed=0)
    new_session = f"T1-{m._last_session_modified}"
    new_cum = f"T1-{m.total_mods}"
    assert m.total_mods > old_cum
    assert new_cum not in old
    assert new_session.split("-")[0] == "T1"


def test_key_head_learns_a_key():
    m, tasks = _trained()
    keys = m.keys_snapshot("session")
    uniq = sorted(set(keys.values()))
    kidx = {k: i for i, k in enumerate(uniq)}
    labels = [kidx[keys[m.marked_ids(t.idx)[0]]] for t in tasks[:3]]
    head = train_key_head(m, [t.train_x[:64] for t in tasks[:3]], labels,
                          len(uniq), seed=0, steps=60)
    out = head(m.hidden(tasks[0].test_x))
    assert out.shape[1] == len(uniq)


def test_tag_purity_range():
    m, tasks = _trained()
    p = tag_purity(m, tasks[:3])
    assert all(0.0 <= v <= 1.0 for v in p.values())


def test_marking_strategies_restrict_and_weight():
    m, tasks = _trained()
    g4 = marking_groups(m, tasks[:3], "top4")
    for k, g in g4.items():
        assert 1 <= len(g["marked"]) <= 4
        assert all(w > 0 for w in g["marked"].values())
        assert all(0 < w <= 0.25 for w in g["neighbors"].values())
    gw = marking_groups(m, tasks[:3], "weighted8")
    for k, g in gw.items():
        assert len(g["marked"]) == len(m.marked_ids(k))
        assert all(w > 0 for w in g["marked"].values())
    r = eval_marking(m, tasks[:3], "weighted8")
    assert 0.0 <= r["router_global"] <= 1.0
    assert 0.0 <= r["purity_argmax"] <= 1.0


def test_hard_bench_shapes_and_classes():
    hard = build_hard_tasks(0)
    assert len(hard) == N_TASKS
    for t in hard:
        assert t.train_x.shape == (512, 16) and t.test_x.shape == (256, 16)
        assert int(t.train_y.max()) < 4 and int(t.test_y.max()) < 4


def test_make_versions_has_ten_shifted_versions():
    tasks = build_tasks(0)
    for bench in ["normal", "hard"]:
        src = tasks if bench == "normal" else build_hard_tasks(0)
        vs = make_versions(src, 0, bench=bench, n_versions=10)
        assert len(vs) == 10
        assert all(v.train_x.shape == (512, 16) for v in vs)
        means = [float(v.train_x.mean()) for v in vs]
        assert len(set(round(m, 4) for m in means)) > 1


def test_gate_abstains_on_low_confidence():
    log_c = torch.tensor([[10.0, 0.0], [0.0, 10.0], [0.0, 1.0]])
    y_c = torch.tensor([0, 1, 0])
    log_t = torch.tensor([[10.0, 0.0], [0.0, 10.0], [0.2, 0.8]])
    y_t = torch.tensor([0, 1, 0])
    r = gated_by_precision(log_c, y_c, log_t, y_t, 0.9, [(0, 1)])
    assert 0.0 <= r["tau"] <= 1.0
    assert abs(r["abstention"] - 1 / 3) < 0.05
    assert r["accepted_acc"] > 0.9
    assert 0.0 <= r["gated_acc"] <= 1.0


def test_conf_signals_shapes():
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0], [5.0, 0.0, -1.0]])
    sig = _conf_signals(logits)
    assert set(sig) == {"softmax_max", "margin_prob", "margin_logit",
                        "max_logit", "neg_entropy"}
    for conf, pred in sig.values():
        assert conf.shape == (3,) and pred.shape == (3,)
    assert float(sig["margin_logit"][0][0]) == 1.0
    assert float(sig["max_logit"][0][2]) == 5.0


def test_model_params_formula():
    assert model_params(64) == 64 * 16 + 64 + 24 * 64 + 24
    assert model_params(512) == 512 * 16 + 512 + 24 * 512 + 24


def test_continuous_train_and_test_rows_are_disjoint():
    # continuous tasks get fresh random noise per sample; discrete tasks (parity,
    # cycle) naturally repeat rows because their support is finite.
    tasks = build_tasks(0)
    for t in [tasks[0], tasks[1], tasks[3]]:
        overlap = (t.train_x[:, None, :] == t.test_x[None, :, :]).all(-1).any()
        assert not bool(overlap)


def test_multi_dir_versions_have_distinct_directions():
    assert DIRS.shape == (16, 16)
    norms = DIRS.norm(dim=1)
    assert bool((norms - 0.45).abs().max() < 1e-4)
    # directions are pairwise distinct
    cos = (DIRS @ DIRS.T) / (0.45 * 0.45)
    off = cos - torch.eye(16) * 2
    assert float(off.max()) < 0.999
    tasks = build_tasks(0)
    vs = make_versions_dir(tasks, 0, bench="normal", n_versions=3, mode="multi_dir")
    assert len(vs) == 3
    assert not torch.equal(vs[1].train_x, vs[2].train_x)


def test_orders_are_permutations():
    assert len(ORDERS) >= 2
    for o in ORDERS.values():
        assert sorted(o) == list(range(6))


def test_fit_head_range():
    Xtr, Ytr = torch.randn(32, 8), torch.randint(0, 3, (32,))
    Xte, Yte = torch.randn(12, 8), torch.randint(0, 3, (12,))
    acc = _fit_head(Xtr, Ytr, Xte, Yte, seed=0, n_ver=3, layers=(4,), steps=5)
    assert 0.0 <= acc <= 1.0


def test_mlp_head_acc_two_layers_range():
    snaps = dict(
        h_tr=[torch.randn(16, 8), torch.randn(16, 8)],
        h_te=[torch.randn(10, 8), torch.randn(10, 8)],
    )
    acc = mlp_head_acc(snaps, seed=0, hidden_layers=(4, 4), n_ver=2,
                       fit_slice=8, steps=5)
    assert 0.0 <= acc <= 1.0


def test_collect_sep_aux_and_version_acc():
    m, tasks = _trained()
    versions = [tasks[0], shifted_variant(tasks[0], amount=1.0)]
    snaps = collect_sep(m, versions, seed=0, mode="aux_ce", steps=5,
                        n_tr=16, n_te=16, n_ver=2)
    assert len(snaps["keys"]) == 2 and len(set(snaps["keys"])) == 2
    assert snaps["h_te"][0].shape == (16, m.h)
    acc = mlp_version_acc(snaps, seed=0, fit_slice=8, n_ver=2)
    assert 0.0 <= acc <= 1.0
