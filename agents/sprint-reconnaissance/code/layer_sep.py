"""Suivi 3 : portes non-softmax, separation des versions dans la couche, capacite."""
import torch
import torch.nn.functional as F

from bench import N_TASKS
from recon import ReconNet, train_key_head
from run_followup2 import REPS
from versions_lib import (collect_snapshots, head_logits, _fit_net,
                          _cat_pairs, _predict_logits, _centroids, _centroids as _cen)


# ---------- 1. portes non-softmax ----------
def _train_mlp_on(Xtr, Ytr, seed, n_ver=10, steps=350):
    return _fit_net("mlp", Xtr, Ytr, seed, n_ver, steps=steps)


def _ensemble_probs(tr_list, y_tr, te_list, seed, n_ver=10, n_heads=5, frac=0.8):
    """n_heads MLP trained on different bootstrap subsamples; mean probs and vote."""
    Xtr, Ytr = _cat_pairs(tr_list)
    Xte, _ = _cat_pairs(te_list)
    probs = []
    votes = []
    gen = torch.Generator().manual_seed(seed + 101)
    n = Xtr.shape[0]
    for h in range(n_heads):
        idx = torch.randperm(n, generator=gen)[:int(frac * n)]
        net = _fit_net("mlp", Xtr[idx], Ytr[idx], seed + 31 * h, n_ver)
        p = _predict_logits("mlp", net, Xte).softmax(1)
        probs.append(p)
        votes.append(p.argmax(1))
    mean_p = torch.stack(probs).mean(0)
    vote_stack = torch.stack(votes)
    vote_counts = torch.stack([(vote_stack == c).sum(0) for c in range(n_ver)], 1).float()
    return mean_p, vote_counts


def _conf_signals(logits):
    p = logits.softmax(1)
    top2 = p.topk(2, dim=1).values
    ltop2 = logits.topk(2, dim=1).values
    ent = -(p * torch.log(p.clamp(min=1e-9))).sum(1)
    return {
        "softmax_max": (p.max(1).values, p.argmax(1)),
        "margin_prob": (top2[:, 0] - top2[:, 1], p.argmax(1)),
        "margin_logit": (ltop2[:, 0] - ltop2[:, 1], logits.argmax(1)),
        "max_logit": (ltop2[:, 0], logits.argmax(1)),
        "neg_entropy": (-ent, p.argmax(1)),
    }


def _curve_at_coverages(conf_c, pred_c, y_c, conf_t, pred_t, y_t,
                        coverages=(1.0, 0.75, 0.5, 0.25, 0.1)):
    """Threshold chosen on calibration to keep ~coverage of samples; evaluate on test."""
    out = {}
    for cov in coverages:
        if cov >= 1.0:
            tau = -1e9
        else:
            q = torch.quantile(conf_c, 1.0 - cov)
            tau = float(q)
        accept = conf_t >= tau
        correct = pred_t == y_t
        abst = float((~accept).float().mean())
        acc_acc = float(correct[accept].float().mean()) if accept.any() else 0.0
        gated = float((correct & accept).float().mean())
        out[str(cov)] = dict(tau=tau, abstention=abst, accepted_acc=acc_acc,
                             gated_acc=gated)
    return out


def eval_gates(snaps, seed, n_ver=10):
    """Single MLP (fit 128, calib 64, test 96) and 5-head ensemble."""
    log_c, y_c, log_t, y_t = head_logits("mlp_hidden", snaps, seed, n_ver=n_ver,
                                         fit_slice=128)
    # single-head curves at coverage of the calibration set itself
    res = {}
    sig_c = _conf_signals(log_c)
    sig_t = _conf_signals(log_t)
    plain_acc = float((sig_t["softmax_max"][1] == y_t).float().mean())
    res["plain_acc"] = plain_acc
    for name in sig_c:
        res[name] = _curve_at_coverages(sig_c[name][0], sig_c[name][1], y_c,
                                        sig_t[name][0], sig_t[name][1], y_t)
    # ensemble: 5 MLP heads on random 80 % of the 128 fit samples
    tr = [h[:128] for h in snaps["h_tr"]]
    ca = [h[128:] for h in snaps["h_tr"]]
    te = snaps["h_te"]
    # mean prob / vote on calibration and test
    mp_c, vc_c = _ensemble_probs(tr, None, ca, seed, n_ver)
    mp_t, vc_t = _ensemble_probs(tr, None, te, seed, n_ver)
    ens_pred = mp_t.argmax(1)
    res["ensemble_acc"] = float((ens_pred == y_t).float().mean())
    res["ensemble_max_prob"] = _curve_at_coverages(
        mp_c.max(1).values, mp_c.argmax(1), y_c,
        mp_t.max(1).values, mp_t.argmax(1), y_t)
    res["ensemble_vote"] = _curve_at_coverages(
        vc_c.max(1).values, vc_c.argmax(1), y_c,
        vc_t.max(1).values, vc_t.argmax(1), y_t)
    return res


# ---------- 2. separation dans la couche ----------
def _mask_for_task0(model, frac=0.25):
    marked = model.marked_ids(0)
    other = [i for i in range(model.h)
             if model.symbol[i] is not None and i not in marked]
    nbr = model.neighbours(marked, int(round(frac * len(marked))), exclude=other)
    active = sorted(set(marked) | set(nbr))
    mask = torch.zeros(model.h, dtype=torch.bool)
    mask[torch.tensor(active)] = True
    return mask


def collect_sep(model, versions, seed, mode="base", lam=0.3, steps=120,
                n_tr=192, n_te=96, n_ver=10, temp=0.1):
    """Sequential versions; mode base | aux_ce | contrastive adds an auxiliary loss
    on the hidden layer during each session."""
    i0 = model.marked_ids(0)[0]
    sym = model.symbol[i0]
    keys = [f"{sym}-{model.cum_digit[i0]}"]
    h_tr, h_te, x_tr, x_te = [], [], [], []
    with torch.no_grad():
        h_tr.append(model.hidden(versions[0].train_x[:n_tr]).clone())
        h_te.append(model.hidden(versions[0].test_x[:n_te]).clone())
    x_tr.append(versions[0].train_x[:n_tr].clone())
    x_te.append(versions[0].test_x[:n_te].clone())
    seen_x = [versions[0].train_x[:128].clone()]
    seen_y = [versions[0].train_y[:128].clone()]
    aux_head = torch.nn.Linear(model.h, n_ver) if mode == "aux_ce" else None
    proj = torch.nn.Sequential(torch.nn.Linear(model.h, 32), torch.nn.ReLU()) \
        if mode == "contrastive" else None
    torch.manual_seed(seed + 7)
    for k in range(1, len(versions)):
        if mode == "base":
            model.finetune_marked(versions[k], steps=steps, seed=seed * 100 + k)
        else:
            mask = _mask_for_task0(model)
            model.set_freeze(mask, model.frozen_cols)
            params = list(model.parameters())
            if aux_head is not None:
                params += list(aux_head.parameters())
            if proj is not None:
                params += list(proj.parameters())
            opt = torch.optim.Adam(params, lr=3e-3)
            gen = torch.Generator().manual_seed(seed * 1000 + k + 53)
            seen_x.append(versions[k].train_x[:128].clone())
            seen_y.append(versions[k].train_y[:128].clone())
            m = max(4, 64 // (k + 1))
            for _ in range(steps):
                xs, ys, cur_y = [], [], None
                for j in range(k + 1):
                    idx = torch.randint(0, 128, (m,), generator=gen)
                    xs.append(seen_x[j][idx])
                    ys.append(torch.full((m,), j, dtype=torch.long))
                    if j == k:
                        cur_y = seen_y[j][idx]
                xb = torch.cat(xs)
                yv = torch.cat(ys)
                out = model.forward_out(xb, versions[k].slice)
                loss = F.cross_entropy(out[-m:], cur_y)
                if aux_head is not None:
                    h = model.hidden(xb)
                    loss = loss + lam * F.cross_entropy(aux_head(h), yv)
                if proj is not None:
                    h = model.hidden(xb)
                    z = F.normalize(proj(h), dim=1)
                    N = xb.shape[0]
                    sim = (z @ z.T) / temp
                    eye = torch.eye(N, dtype=torch.bool)
                    lse = torch.logsumexp(sim.masked_fill(eye, -1e9), dim=1)
                    pos = (yv[:, None] == yv[None, :]) & (~eye)
                    pos_mean = (sim * pos).sum(1) / pos.sum(1).clamp(min=1)
                    loss = loss + lam * (lse - pos_mean).mean()
                opt.zero_grad()
                loss.backward()
                model.post_backward()
                opt.step()
                model.post_step()
        i0 = model.marked_ids(0)[0]
        keys.append(f"{sym}-{model.total_mods}")
        with torch.no_grad():
            h_tr.append(model.hidden(versions[k].train_x[:n_tr]).clone())
            h_te.append(model.hidden(versions[k].test_x[:n_te]).clone())
        x_tr.append(versions[k].train_x[:n_tr].clone())
        x_te.append(versions[k].test_x[:n_te].clone())
    return dict(h_tr=h_tr, h_te=h_te, x_tr=x_tr, x_te=x_te, keys=keys)


def mlp_version_acc(snaps, seed, fit_slice=128, norm=None, n_ver=10):
    tr = [s[:fit_slice] for s in snaps["h_tr"]]
    te = snaps["h_te"]
    if norm == "l2":
        tr = [F.normalize(s, dim=1) for s in tr]
        te = [F.normalize(s, dim=1) for s in te]
    elif norm == "zscore":
        mu = torch.cat(tr).mean(0, keepdim=True)
        sd = torch.cat(tr).std(0, keepdim=True).clamp(min=1e-6)
        tr = [(s - mu) / sd for s in tr]
        te = [(s - mu) / sd for s in te]
    Xtr, Ytr = _cat_pairs(tr)
    Xte, Yte = _cat_pairs(te)
    net = _fit_net("mlp", Xtr, Ytr, seed, n_ver)
    pred = _predict_logits("mlp", net, Xte).argmax(1)
    return float((pred == Yte).float().mean())


def global_metrics(model, tasks, seed, n_ver=10):
    """Task accuracy on the original 6 tasks and key-only global routing."""
    task_accs = {t.symbol: model.task_accuracy(t) for t in tasks}
    keys = model.keys_snapshot("cumulative")
    key_of_task = {}
    for t in tasks:
        ids = model.marked_ids(t.idx)
        if ids:
            key_of_task[t.idx] = keys[ids[0]]
    uniq = sorted(set(key_of_task.values()))
    kidx = {k: i for i, k in enumerate(uniq)}
    sym_of_key = {i: k.split("-")[0] for k, i in kidx.items()}
    samples = [t.train_x[:256] for t in tasks]
    labels = [kidx[key_of_task[t.idx]] for t in tasks]
    head = train_key_head(model, samples, labels, len(uniq), seed=seed)
    with torch.no_grad():
        corr = tot = 0
        for t in tasks:
            klog = head(model.hidden(t.test_x))
            out = torch.full((t.test_x.shape[0], N_TASKS), -1e9)
            for ki, sym in sym_of_key.items():
                k = int(sym[1:]) - 1
                out[:, k] = torch.maximum(out[:, k], klog[:, ki])
            pred = out.argmax(1)
            corr += int((pred == t.idx).sum())
            tot += pred.numel()
    return dict(task_acc_mean=sum(task_accs.values()) / len(task_accs),
                task_per_task=task_accs, key_global=corr / tot)


# ---------- 3. capacite ----------
def model_params(h, d_in=16, n_out=24):
    """Parameters of one hidden layer: W_in, b_in, W_out, b_out."""
    return h * d_in + h + n_out * h + n_out


def train_all_h(tasks, rule, seed, h=256, workspace=32):
    model = ReconNet(h=h, seed=seed)
    for task in tasks:
        model.train_task(task, rule=rule, workspace=workspace, seed=seed)
        model.stamp_session_digit("session")
        model.frozen_cols[task.slice] = True
    saved_frozen = model.frozen_cols.clone()
    model.frozen_cols = torch.zeros_like(saved_frozen)
    for task in tasks:
        model.train_output_head(task, seed=seed)
        model.frozen_cols = saved_frozen.clone()
    return model
