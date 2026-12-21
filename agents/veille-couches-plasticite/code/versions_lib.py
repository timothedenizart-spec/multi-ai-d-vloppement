"""Versions proches d'un meme symbole : representations, tetes, porte de confiance."""
import torch
import torch.nn.functional as F

from bench import (N_TASKS, PROTOS, SHIFT, TEST_N, TRAIN_N, Task, shifted_variant)


def _hard_gen(g, n, amount):
    y = torch.randint(0, 4, (n,), generator=g)
    x = PROTOS[y] * 0.6 + torch.randn(n, 16, generator=g) * 0.8
    if amount:
        x = x + SHIFT * amount
    return x, y


def make_versions(tasks, seed, bench="normal", n_versions=10):
    base = tasks[0]
    out = [base]
    for k in range(1, n_versions):
        amount = 0.25 * k
        if bench == "normal":
            out.append(shifted_variant(base, seed=200 + k, amount=amount))
        else:
            g = torch.Generator().manual_seed(700 + seed * 100 + k)
            tx, ty = _hard_gen(g, TRAIN_N, amount)
            vx, vy = _hard_gen(g, TEST_N, amount)
            out.append(Task(0, tx, ty, vx, vy, spec=(base.name, base.offset)))
    return out


def collect_snapshots(model, versions, seed, steps=120, n_tr=128, n_te=96):
    """Sequential retraining of task 0; capture inputs and hidden activations."""
    i0 = model.marked_ids(0)[0]
    sym = model.symbol[i0]
    keys = [f"{sym}-{model.cum_digit[i0]}"]
    h_tr, h_te, x_tr, x_te = [], [], [], []
    with torch.no_grad():
        h_tr.append(model.hidden(versions[0].train_x[:n_tr]).clone())
        h_te.append(model.hidden(versions[0].test_x[:n_te]).clone())
    x_tr.append(versions[0].train_x[:n_tr].clone())
    x_te.append(versions[0].test_x[:n_te].clone())
    for k in range(1, len(versions)):
        model.finetune_marked(versions[k], steps=steps, seed=seed * 100 + k)
        i0 = model.marked_ids(0)[0]
        keys.append(f"{sym}-{model.total_mods}")
        with torch.no_grad():
            h_tr.append(model.hidden(versions[k].train_x[:n_tr]).clone())
            h_te.append(model.hidden(versions[k].test_x[:n_te]).clone())
        x_tr.append(versions[k].train_x[:n_tr].clone())
        x_te.append(versions[k].test_x[:n_te].clone())
    return dict(h_tr=h_tr, h_te=h_te, x_tr=x_tr, x_te=x_te, keys=keys,
                n_tr=n_tr, n_te=n_te)


def _cat_pairs(seq):
    X = torch.cat(seq)
    Y = torch.cat([torch.full((s.shape[0],), k, dtype=torch.long)
                   for k, s in enumerate(seq)])
    return X, Y


def _fit_net(kind, Xtr, Ytr, seed, n_ver, steps=350, lr=1e-2):
    torch.manual_seed(seed)
    dim = Xtr.shape[1]
    if kind == "linear":
        net = torch.nn.Linear(dim, n_ver)
    elif kind == "mlp":
        net = torch.nn.Sequential(torch.nn.Linear(dim, 64), torch.nn.ReLU(),
                                  torch.nn.Linear(64, n_ver))
    else:
        raise ValueError(kind)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed + 17)
    for _ in range(steps):
        i = torch.randint(0, Xtr.shape[0], (128,), generator=gen)
        loss = F.cross_entropy(net(Xtr[i]), Ytr[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def _predict_logits(kind, net_or_model, X):
    with torch.no_grad():
        if kind in ("linear", "mlp"):
            return net_or_model(X)
        if kind == "knn":
            Xn = F.normalize(X, dim=1)
            Cn = F.normalize(net_or_model, dim=1)
            return 8.0 * (Xn @ Cn.T)
        raise ValueError(kind)


def _centroids(Xtr, Ytr, n_ver):
    return torch.stack([Xtr[Ytr == k].mean(0) for k in range(n_ver)])


def eval_heads(snaps, seed, n_ver=10):
    """Compare heads/representations on the same snapshots (3 seeds, same data)."""
    Htr, Ytr = _cat_pairs(snaps["h_tr"])
    Hte, Yte = _cat_pairs(snaps["h_te"])
    Xtr, _ = _cat_pairs(snaps["x_tr"])
    Xte, _ = _cat_pairs(snaps["x_te"])
    IHtr = torch.cat([Xtr, Htr], 1)
    IHte = torch.cat([Xte, Hte], 1)
    res = {}
    for name, kind, tr, te in [
        ("linear_hidden", "linear", Htr, Hte),
        ("mlp_hidden", "mlp", Htr, Hte),
        ("linear_input", "linear", Xtr, Xte),
        ("linear_input_hidden", "linear", IHtr, IHte),
    ]:
        net = _fit_net(kind, tr, Ytr, seed, n_ver)
        pred = _predict_logits(kind, net, te).argmax(1)
        res[name] = float((pred == Yte).float().mean())
    for name, tr, te in [
        ("knn_hidden", Htr, Hte),
        ("knn_input_hidden", IHtr, IHte),
    ]:
        cen = _centroids(tr, Ytr, n_ver)
        pred = _predict_logits("knn", cen, te).argmax(1)
        res[name] = float((pred == Yte).float().mean())
    res["chance"] = 1.0 / n_ver
    return res


def head_logits(rep, snaps, seed, n_ver=10, fit_slice=64):
    """Train a head on the first 64 train samples per version, return calib and test logits."""
    if rep in ("linear_hidden", "mlp_hidden"):
        tr = [s[:fit_slice] for s in snaps["h_tr"]]
        ca = [s[fit_slice:] for s in snaps["h_tr"]]
        te = snaps["h_te"]
        kind = "linear" if rep.startswith("linear") else "mlp"
    elif rep == "linear_input":
        tr = [s[:fit_slice] for s in snaps["x_tr"]]
        ca = [s[fit_slice:] for s in snaps["x_tr"]]
        te = snaps["x_te"]
        kind = "linear"
    elif rep == "linear_input_hidden":
        tr = [torch.cat([s[:fit_slice], h[:fit_slice]], 1)
              for s, h in zip(snaps["x_tr"], snaps["h_tr"])]
        ca = [torch.cat([s[fit_slice:], h[fit_slice:]], 1)
              for s, h in zip(snaps["x_tr"], snaps["h_tr"])]
        te = [torch.cat([s, h], 1) for s, h in zip(snaps["x_te"], snaps["h_te"])]
        kind = "linear"
    elif rep == "knn_hidden":
        tr = [s[:fit_slice] for s in snaps["h_tr"]]
        ca = [s[fit_slice:] for s in snaps["h_tr"]]
        te = snaps["h_te"]
        kind = "knn"
    elif rep == "knn_input_hidden":
        tr = [torch.cat([s[:fit_slice], h[:fit_slice]], 1)
              for s, h in zip(snaps["x_tr"], snaps["h_tr"])]
        ca = [torch.cat([s[fit_slice:], h[fit_slice:]], 1)
              for s, h in zip(snaps["x_tr"], snaps["h_tr"])]
        te = [torch.cat([s, h], 1) for s, h in zip(snaps["x_te"], snaps["h_te"])]
        kind = "knn"
    else:
        raise ValueError(rep)
    Xtr, Ytr = _cat_pairs(tr)
    if kind == "knn":
        model = _centroids(Xtr, Ytr, n_ver)
    else:
        model = _fit_net(kind, Xtr, Ytr, seed, n_ver)
    Xc, Yc = _cat_pairs(ca)
    Xt, Yt = _cat_pairs(te)
    log_c = _predict_logits(kind, model, Xc)
    log_t = _predict_logits(kind, model, Xt)
    return log_c, Yc, log_t, Yt


def gated_by_precision(log_c, Yc, log_t, Yt, target_prec, version_ids):
    """Threshold learned on calibration so accepted precision >= target."""
    pc = log_c.softmax(1)
    conf_c, pred_c = pc.max(1)
    correct_c = (pred_c == Yc)
    grid = [i / 100 for i in range(101)]
    tau = 1.0
    for t in grid:
        mask = conf_c >= t
        if mask.sum() == 0:
            continue
        prec = float(correct_c[mask].float().mean())
        if prec >= target_prec:
            tau = t
            break
    pt = log_t.softmax(1)
    conf_t, pred_t = pt.max(1)
    accept = conf_t >= tau
    correct_t = (pred_t == Yt)
    accepted_acc = float(correct_t[accept].float().mean()) if accept.any() else 0.0
    abstention = float((~accept).float().mean())
    gated_acc = float((correct_t & accept).float().mean())
    # version-level fallback to router: router only knows the task, not the version
    # (all versions share task T1), so an abstention is counted wrong for version.
    # Adjacent close pairs only
    close_mask = torch.zeros_like(accept)
    for vid in version_ids:
        close_mask |= (Yt == vid[0]) | (Yt == vid[1])
    acc_close = accept & close_mask
    close_acc = (float(correct_t[acc_close].float().mean())
                 if acc_close.any() else 0.0)
    close_abst = (float((~accept[close_mask]).float().mean())
                  if close_mask.any() else 0.0)
    return dict(tau=tau, abstention=abstention, accepted_acc=accepted_acc,
                gated_acc=gated_acc, accepted_frac=float(accept.float().mean()),
                close_abstention=close_abst, close_accepted_acc=close_acc)
