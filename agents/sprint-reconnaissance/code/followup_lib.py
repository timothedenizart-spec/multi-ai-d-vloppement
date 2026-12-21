"""Follow-up sprint: finer marking, learned fusion, cumulative digit over versions."""
import torch
import torch.nn.functional as F

from bench import N_TASKS


def mean_train_activations(model, tasks):
    with torch.no_grad():
        return {t.idx: model.hidden(t.train_x).mean(0) for t in tasks}


def marking_groups(model, tasks, strategy, frac=0.25):
    """Return {task_idx: {"marked": {id: weight}, "neighbors": {id: weight}}}."""
    acts = mean_train_activations(model, tasks)
    all_marked = [i for i in range(model.h) if model.symbol[i] is not None]
    groups = {}
    other_cache = {}
    for t in tasks:
        cand = model.marked_ids(t.idx)
        means = acts[t.idx]
        if strategy == "all8":
            sel = list(cand)
            w = {i: 1.0 for i in sel}
        elif strategy == "top4":
            sel = sorted(cand, key=lambda i: -float(means[i]))[:4]
            w = {i: 1.0 for i in sel}
        elif strategy == "top2":
            sel = sorted(cand, key=lambda i: -float(means[i]))[:2]
            w = {i: 1.0 for i in sel}
        elif strategy == "contrast4":
            if t.idx not in other_cache:
                other = torch.stack([acts[o.idx] for o in tasks if o.idx != t.idx]).mean(0)
                other_cache[t.idx] = other
            score = means - other_cache[t.idx]
            sel = sorted(cand, key=lambda i: -float(score[i]))[:4]
            w = {i: 1.0 for i in sel}
        elif strategy == "weighted8":
            sel = list(cand)
            m = torch.tensor([float(means[i]) for i in sel]).clamp(min=0.0)
            wv = m / (m.mean() + 1e-8)
            w = {i: float(v) for i, v in zip(sel, wv)}
        elif strategy == "contrast_weight8":
            if t.idx not in other_cache:
                other = torch.stack([acts[o.idx] for o in tasks if o.idx != t.idx]).mean(0)
                other_cache[t.idx] = other
            score = (means - other_cache[t.idx]).clamp(min=0.0)
            sel = list(cand)
            m = torch.tensor([float(score[i]) for i in sel])
            wv = m / (m.mean() + 1e-8)
            w = {i: float(v) for i, v in zip(sel, wv)}
        else:
            raise ValueError(strategy)
        excl = [i for i in all_marked if i not in sel]
        nbr = model.neighbours(sel, int(round(frac * len(sel))), exclude=excl)
        mean_w = sum(w.values()) / max(len(w), 1)
        groups[t.idx] = {"marked": w, "neighbors": {i: frac * mean_w for i in nbr}}
    return groups


def _scores_from_groups(model, x, groups, marked_only=False):
    with torch.no_grad():
        h = model.hidden(x)
        scores = torch.zeros(x.shape[0], N_TASKS)
        for k, g in groups.items():
            if marked_only:
                wt_map = g["marked"]
            else:
                wt_map = dict(g["marked"])
                wt_map.update(g["neighbors"])
            if not wt_map:
                continue
            idx = torch.tensor(sorted(wt_map))
            wt = torch.tensor([wt_map[i] for i in idx.tolist()])
            scores[:, k] = (h[:, idx] * wt).sum(1)
        return scores


def eval_marking(model, tasks, strategy):
    groups = marking_groups(model, tasks, strategy)
    per_task_route, per_task_task, per_task_pure_vote = {}, {}, {}
    correct = total = pair_c = pair_t = 0
    vote_correct = vote_total = 0
    for t in tasks:
        x, y = t.test_x, t.test_y
        s = _scores_from_groups(model, x, groups)
        pred = s.argmax(1)
        acc = float((pred == t.idx).float().mean())
        per_task_route[t.symbol] = acc
        correct += int((pred == t.idx).sum())
        total += pred.numel()
        if t.idx in (0, 1):
            pair_c += int((pred == t.idx).sum())
            pair_t += pred.numel()
        sv = _scores_from_groups(model, x, groups, marked_only=True)
        pv = sv.argmax(1)
        per_task_pure_vote[t.symbol] = float((pv == t.idx).float().mean())
        vote_correct += int((pv == t.idx).sum())
        vote_total += pv.numel()
        # task accuracy with the task's own weighted group
        g = groups[t.idx]
        wt_map = dict(g["marked"])
        wt_map.update(g["neighbors"])
        idx = torch.tensor(sorted(wt_map))
        wt = torch.tensor([wt_map[i] for i in idx.tolist()])
        with torch.no_grad():
            h = model.hidden(x)[:, idx] * wt
            logits = h @ model.W_out[t.slice][:, idx].T + model.b_out[t.slice]
            per_task_task[t.symbol] = float((logits.argmax(1) == y).float().mean())
    # old purity metric: top-activated selected marked neuron has the task symbol
    purity_vals = []
    all_sel = sorted(set().union(*[set(g["marked"].keys()) for g in groups.values()]))
    with torch.no_grad():
        for t in tasks:
            h = model.hidden(t.test_x)[:, all_sel]
            syms = [model.symbol[all_sel[j]] for j in h.argmax(1).tolist()]
            purity_vals.append(sum(s == t.symbol for s in syms) / len(syms))
    return dict(
        router_global=correct / total,
        router_pair01=pair_c / pair_t,
        marked_vote_global=vote_correct / vote_total,
        purity_argmax=sum(purity_vals) / len(purity_vals),
        task_acc=sum(per_task_task.values()) / len(per_task_task),
        per_task_route=per_task_route,
        per_task_pure_vote=per_task_pure_vote,
        per_task_task=per_task_task,
    )


# ---------- learned fusion ----------
def make_fusion_data(model, head, sym_of_key, tasks, split):
    from run_sprint import recon_task_logits
    rs_list, rl_list, ys = [], [], []
    for t in tasks:
        x = t.train_x if split == "train" else t.test_x
        with torch.no_grad():
            rs = model.router_scores(x)
            rl = recon_task_logits(model, head, x, sym_of_key)
        rs_list.append(rs)
        rl_list.append(rl)
        ys.append(torch.full((x.shape[0],), t.idx, dtype=torch.long))
    return torch.cat(rs_list), torch.cat(rl_list), torch.cat(ys)


def fit_fusion(rs_c, rl_c, y, kind, seed=0, steps=400, lr=1e-2):
    torch.manual_seed(seed)
    rm, rs_ = rs_c.mean(0, keepdim=True), rs_c.std(0, keepdim=True).clamp(min=1e-6)
    lm, ls_ = rl_c.mean(0, keepdim=True), rl_c.std(0, keepdim=True).clamp(min=1e-6)
    Xs = torch.cat([(rs_c - rm) / rs_, (rl_c - lm) / ls_], 1)
    gen = torch.Generator().manual_seed(seed + 11)
    if kind == "linear":
        net = torch.nn.Linear(Xs.shape[1], N_TASKS)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        for _ in range(steps):
            i = torch.randint(0, Xs.shape[0], (128,), generator=gen)
            loss = F.cross_entropy(net(Xs[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return dict(kind=kind, net=net, rm=rm, rs_=rs_, lm=lm, ls_=ls_)
    if kind == "scalar":
        a = torch.nn.Parameter(torch.tensor(1.0))
        b = torch.nn.Parameter(torch.tensor(0.5))
        opt = torch.optim.Adam([a, b], lr=lr)
        for _ in range(steps):
            i = torch.randint(0, Xs.shape[0], (256,), generator=gen)
            logits = a * ((rs_c[i] - rm) / rs_) + b * ((rl_c[i] - lm) / ls_)
            loss = F.cross_entropy(logits, y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return dict(kind=kind, a=float(a.detach()), b=float(b.detach()),
                    rm=rm, rs_=rs_, lm=lm, ls_=ls_)
    raise ValueError(kind)


def apply_fusion(fm, rs, rl):
    rs_n = (rs - fm["rm"]) / fm["rs_"]
    rl_n = (rl - fm["lm"]) / fm["ls_"]
    if fm["kind"] == "linear":
        with torch.no_grad():
            return fm["net"](torch.cat([rs_n, rl_n], 1))
    return fm["a"] * rs_n + fm["b"] * rl_n
