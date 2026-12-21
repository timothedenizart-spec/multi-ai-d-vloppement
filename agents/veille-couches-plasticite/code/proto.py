"""Paired micro-prototypes for the veille-couches-plasticite note.

Three cheap experiments on the exact synthetic bench of sprint-reconnaissance
(6 tasks, 16 dims, hidden 64, seeds shared, 1 CPU thread):

  faast : closed-form fast weights (ridge / FAAST-style) vs 300-step Adam key
          head, for task-key recognition and for old/new version recognition.
  sae   : unsupervised TopK sparse autoencoder features (post-hoc layer) vs raw
          64 neuron activations: feature purity, key recognition, near pair.
  snr   : Self-Normalized Resets style dead-neuron reset (unmarked/dead units)
          vs identical training without reset: task acc, router, purity.

No heavy training. No weights saved. Usage:
  python -B proto.py --exp faast|sae|snr|all --seeds 0 1 2 3 4 --out ../mesures
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time

import torch
import torch.nn.functional as F

from bench import N_OUT, N_TASKS, build_tasks, shifted_variant
from recon import KeyHead, ReconNet, tag_purity, train_key_head
from run_sprint import H, WORKSPACE, recon_task_logits, roc_router_acc, train_all

torch.set_num_threads(1)


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _hidden_all(model, xs):
    with torch.no_grad():
        return torch.cat([model.hidden(x) for x in xs], 0)


def _task_key_map(keys, sym_of_key):
    return sym_of_key, keys


def _acc_task_logits(logits_by_task, tasks):
    correct = total = pair_c = pair_t = 0
    for t in tasks:
        pred = logits_by_task[t.idx].argmax(1)
        acc = (pred == t.idx).float()
        correct += int(acc.sum())
        total += pred.numel()
        if t.idx in (0, 1):
            pair_c += int(acc.sum())
            pair_t += pred.numel()
    return dict(global_acc=correct / total, pair01_acc=pair_c / pair_t)


# --------------------------------------------------------------------------- #
# 1. FAAST-style closed-form fast weights
# --------------------------------------------------------------------------- #
class RidgeHead:
    """Closed-form linear readout on frozen hidden features (with standardisation)."""

    def __init__(self, mu, sd, W):
        self.mu, self.sd, self.W = mu, sd, W

    def logits(self, H):
        X = (H - self.mu) / self.sd
        X = torch.cat([X, torch.ones(H.shape[0], 1)], 1)
        return X @ self.W


def ridge_fit(H, y_idx, n_keys, lam=1.0):
    """One closed-form solve: W = (X^T X + lam I)^-1 X^T Y, bias unpenalised.
    Keeps only (mu, sd, W); the examples can be discarded after the solve."""
    Y = F.one_hot(y_idx, n_keys).float()
    mu = H.mean(0, keepdim=True)
    sd = H.std(0, keepdim=True).clamp_min(1e-6)
    X = torch.cat([(H - mu) / sd, torch.ones(H.shape[0], 1)], 1)
    reg = lam * torch.eye(X.shape[1])
    reg[-1, -1] = 0.0
    A = X.T @ X + reg
    B = X.T @ Y
    W = torch.linalg.solve(A, B)
    return RidgeHead(mu, sd, W)


def ridge_fit_select(H, y, n_keys, lambdas=(0.01, 0.1, 1.0)):
    """Pick lambda on a deterministic quarter of the training rows only; refit on all."""
    val_mask = (torch.arange(H.shape[0]) % 4 == 3)
    best = None
    for lam in lambdas:
        rh = ridge_fit(H[~val_mask], y[~val_mask], n_keys, lam=lam)
        with torch.no_grad():
            acc = float((rh.logits(H[val_mask]).argmax(1) == y[val_mask]).float().mean())
        if best is None or acc > best[0]:
            best = (acc, lam)
    return ridge_fit(H, y, n_keys, lam=best[1]), best[1], best[0]


def _key_eval(model, tasks, sym_of_key, logits_fn):
    key_correct = key_total = 0
    rl_by_task = {}
    with torch.no_grad():
        for t in tasks:
            h = model.hidden(t.test_x)
            klog = logits_fn(h)
            # key accuracy (key label of the task's marked neurons)
            key_i = _task_key_idx(t)
            pred = klog.argmax(1)
            key_correct += int((pred == key_i).sum())
            key_total += pred.numel()
            n = h.shape[0]
            out = torch.full((n, N_TASKS), -1e9)
            for ki, sym in enumerate(sym_of_key):
                k = int(sym[1:]) - 1
                out[:, k] = torch.maximum(out[:, k], klog[:, ki])
            rl_by_task[t.idx] = out
    task = _acc_task_logits(rl_by_task, tasks)
    return dict(key_acc=key_correct / key_total, **task)


sym_of_key_global = []
_task_key_idx_map = {}


def _task_key_idx(task):
    return _task_key_idx_map[task.idx]


def exp_faast(seeds):
    out = {}
    for seed in seeds:
        tasks = build_tasks(seed)
        model = train_all(tasks, "align_act", seed)

        # Session-1 keys, same rule as run_sprint._key_setup.
        keys = model.keys_snapshot("session")
        uniq = sorted(set(keys.values()))
        kidx = {k: i for i, k in enumerate(uniq)}
        sym_of_key = [k.split("-")[0] for k in uniq]
        global sym_of_key_global
        sym_of_key_global = sym_of_key
        _task_key_idx_map.clear()
        labels = []
        for t in tasks:
            keys_i = model.marked_ids(t.idx)
            key_i = kidx[keys[keys_i[0]]]
            labels.append(key_i)
            _task_key_idx_map[t.idx] = key_i

        samples = [t.train_x[:256] for t in tasks]

        t0 = time.perf_counter()
        head = train_key_head(model, samples, labels, len(uniq), seed=seed)
        t_adam = time.perf_counter() - t0
        res_adam = _key_eval(model, tasks, sym_of_key,
                             lambda h: head(h))

        H = _hidden_all(model, samples)
        y = torch.cat([torch.full((256,), lab, dtype=torch.long) for lab in labels])
        Y = F.one_hot(y, len(uniq)).float()

        t0 = time.perf_counter()
        rh, ridge_lam, ridge_val = ridge_fit_select(H, y, len(uniq))
        t_ridge = time.perf_counter() - t0
        res_ridge = _key_eval(model, tasks, sym_of_key, lambda h: rh.logits(h))

        # Frozen random ReLU features + closed-form ridge (no backprop).
        g_rff = torch.Generator().manual_seed(seed + 404)
        W_rff = torch.randn(H.shape[1], 256, generator=g_rff) / math.sqrt(H.shape[1])

        def rff(h):
            return torch.cat([h, F.relu(h @ W_rff)], 1)

        t0 = time.perf_counter()
        rh_rff, rff_lam, _ = ridge_fit_select(rff(H), y, len(uniq))
        t_rff = time.perf_counter() - t0
        res_rff = _key_eval(model, tasks, sym_of_key, lambda h: rh_rff.logits(rff(h)))

        # ---- version recognition (old T1 vs re-trained shifted T1) ----
        new_task = shifted_variant(tasks[0])
        old_sym = model.symbol[model.marked_ids(0)[0]]
        old_keys = model.keys_snapshot("cumulative")
        old_key = old_keys[model.marked_ids(0)[0]]
        model.finetune_marked(new_task, seed=seed)
        i0 = model.marked_ids(0)[0]
        new_key = f"{old_sym}-{model.total_mods}"
        collision = old_key == new_key

        old_x = tasks[0].test_x[:128]
        new_x = new_task.test_x[:128]
        t0 = time.perf_counter()
        head_v = train_key_head(model, [old_x, new_x], [0, 1], 2, seed=seed, steps=250)
        t_adam_ver = time.perf_counter() - t0
        with torch.no_grad():
            acc_old = float((head_v(model.hidden(old_x)).argmax(1) == 0).float().mean())
            acc_new = float((head_v(model.hidden(new_x)).argmax(1) == 1).float().mean())
        adam_version = 0.5 * (acc_old + acc_new)

        Hv = _hidden_all(model, [old_x, new_x])
        yv = torch.cat([torch.zeros(128, dtype=torch.long), torch.ones(128, dtype=torch.long)])
        Yv = F.one_hot(yv, 2).float()
        t0 = time.perf_counter()
        rhv, ridge_lam_v, _ = ridge_fit_select(Hv, yv, 2)
        t_ridge_ver = time.perf_counter() - t0
        with torch.no_grad():
            acc_old_r = float((rhv.logits(model.hidden(old_x)).argmax(1) == 0).float().mean())
            acc_new_r = float((rhv.logits(model.hidden(new_x)).argmax(1) == 1).float().mean())
        ridge_version = 0.5 * (acc_old_r + acc_new_r)
        rhv_rff, _, _ = ridge_fit_select(rff(Hv), yv, 2)
        with torch.no_grad():
            a_o = float((rhv_rff.logits(rff(model.hidden(old_x))).argmax(1) == 0).float().mean())
            a_n = float((rhv_rff.logits(rff(model.hidden(new_x))).argmax(1) == 1).float().mean())
        rff_version = 0.5 * (a_o + a_n)

        res = dict(
            adam=res_adam, ridge=res_ridge, ridge_rff=res_rff,
            delta_ridge_vs_adam=dict(
                key_acc=res_ridge["key_acc"] - res_adam["key_acc"],
                global_acc=res_ridge["global_acc"] - res_adam["global_acc"],
                pair01_acc=res_ridge["pair01_acc"] - res_adam["pair01_acc"],
            ),
            delta_rff_vs_adam=dict(
                key_acc=res_rff["key_acc"] - res_adam["key_acc"],
                global_acc=res_rff["global_acc"] - res_adam["global_acc"],
                pair01_acc=res_rff["pair01_acc"] - res_adam["pair01_acc"],
            ),
            version=dict(
                old_key=old_key, new_key=new_key, collision=collision,
                adam_250=adam_version, ridge=ridge_version, ridge_rff=rff_version,
            ),
            time_s=dict(adam_key_head=t_adam, ridge_fit=t_ridge, rff_fit=t_rff,
                        adam_version_head=t_adam_ver, ridge_version_fit=t_ridge_ver),
            ridge_lambda=dict(session=ridge_lam, version=ridge_lam_v, rff=rff_lam),
            ridge_val_acc=ridge_val,
            shapes=dict(H=list(H.shape), Y=list(Y.shape)),
        )
        out[str(seed)] = res
        print(f"[faast] seed={seed} adam key={res_adam['key_acc']:.3f} "
              f"rec={res_adam['global_acc']:.3f}/{res_adam['pair01_acc']:.3f} | "
              f"ridge key={res_ridge['key_acc']:.3f} rec={res_ridge['global_acc']:.3f}/"
              f"{res_ridge['pair01_acc']:.3f} | rff key={res_rff['key_acc']:.3f} "
              f"rec={res_rff['global_acc']:.3f}/{res_rff['pair01_acc']:.3f} | "
              f"ver adam={adam_version:.3f} ridge={ridge_version:.3f} rff={rff_version:.3f} | "
              f"t adam={t_adam:.2f}s ridge={t_ridge*1000:.1f}ms rff={t_rff*1000:.1f}ms")

    summary = {
        "adam_key_acc": statistics.mean(out[str(s)]["adam"]["key_acc"] for s in seeds),
        "ridge_key_acc": statistics.mean(out[str(s)]["ridge"]["key_acc"] for s in seeds),
        "adam_global": statistics.mean(out[str(s)]["adam"]["global_acc"] for s in seeds),
        "ridge_global": statistics.mean(out[str(s)]["ridge"]["global_acc"] for s in seeds),
        "adam_pair01": statistics.mean(out[str(s)]["adam"]["pair01_acc"] for s in seeds),
        "ridge_pair01": statistics.mean(out[str(s)]["ridge"]["pair01_acc"] for s in seeds),
        "rff_key_acc": statistics.mean(out[str(s)]["ridge_rff"]["key_acc"] for s in seeds),
        "rff_global": statistics.mean(out[str(s)]["ridge_rff"]["global_acc"] for s in seeds),
        "rff_pair01": statistics.mean(out[str(s)]["ridge_rff"]["pair01_acc"] for s in seeds),
        "adam_version": statistics.mean(out[str(s)]["version"]["adam_250"] for s in seeds),
        "ridge_version": statistics.mean(out[str(s)]["version"]["ridge"] for s in seeds),
        "rff_version": statistics.mean(out[str(s)]["version"]["ridge_rff"] for s in seeds),
        "collisions": sum(int(out[str(s)]["version"]["collision"]) for s in seeds),
        "mean_t_adam_s": statistics.mean(out[str(s)]["time_s"]["adam_key_head"] for s in seeds),
        "mean_t_ridge_s": statistics.mean(out[str(s)]["time_s"]["ridge_fit"] for s in seeds),
    }
    return out, summary


# --------------------------------------------------------------------------- #
# 2. TopK SAE post-hoc feature layer
# --------------------------------------------------------------------------- #
class TopKSAE(torch.nn.Module):
    def __init__(self, d_in=64, width=256, k=8, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.width, self.k = width, k
        self.enc = torch.nn.Linear(d_in, width)
        self.dec = torch.nn.Linear(width, d_in)
        with torch.no_grad():
            self.enc.weight.copy_(torch.randn(width, d_in, generator=g) * (1.0 / math.sqrt(d_in)))
            self.enc.bias.zero_()
            self.dec.weight.copy_(torch.randn(d_in, width, generator=g) * (1.0 / math.sqrt(width)))
            self.dec.bias.zero_()

    def features(self, x):
        f = F.relu(self.enc(x))
        if self.training:
            return f
        vals, idx = f.topk(self.k, dim=-1)
        out = torch.zeros_like(f)
        out.scatter_(-1, idx, vals)
        return out

    def forward(self, x):
        f = self.features(x)
        return self.dec(f), f


def train_sae(H, seed, width=256, k=8, steps=400, batch=256, lr=1e-3):
    torch.manual_seed(seed)
    sae = TopKSAE(H.shape[1], width=width, k=k, seed=seed)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed + 17)
    for _ in range(steps):
        idx = torch.randint(0, H.shape[0], (batch,), generator=gen)
        xb = H[idx]
        # train with hard top-k on the batch as well (no labels)
        f = F.relu(sae.enc(xb))
        vals, ii = f.topk(k, dim=-1)
        fs = torch.zeros_like(f)
        fs.scatter_(-1, ii, vals)
        rec = sae.dec(fs)
        loss = F.mse_loss(rec, xb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    sae.eval()
    return sae


def _feature_purity(model, tasks, featurize, n_select=8, mode="mean"):
    """Purity analogue: select top-8 features per task on train, then check
    whether the single most active feature on each test input belongs to the
    task's selected set. Control and SAE use the exact same rule."""
    per_task = {}
    with torch.no_grad():
        train_act = {t.idx: featurize(model.hidden(t.train_x)) for t in tasks}
        means = {k: v.mean(0) for k, v in train_act.items()}
        all_mean = torch.stack([means[t.idx] for t in tasks]).mean(0)
        selected = {}
        for t in tasks:
            if mode == "mean":
                score = means[t.idx]
            else:
                score = means[t.idx] - (all_mean * len(tasks) - means[t.idx]) / (len(tasks) - 1)
            selected[t.idx] = set(score.topk(n_select).indices.tolist())
        purities = []
        for t in tasks:
            act = featurize(model.hidden(t.test_x))
            top = act.argmax(1).tolist()
            purities.append(sum(1 for j in top if j in selected[t.idx]) / len(top))
            per_task[t.symbol] = purities[-1]
    return dict(purity=float(statistics.mean(purities)), per_task=per_task,
                selected={str(k): sorted(v) for k, v in selected.items()})


def exp_sae(seeds):
    out = {}
    for seed in seeds:
        tasks = build_tasks(seed)
        model = train_all(tasks, "align_act", seed)

        keys = model.keys_snapshot("session")
        uniq = sorted(set(keys.values()))
        kidx = {k: i for i, k in enumerate(uniq)}
        sym_of_key = [k.split("-")[0] for k in uniq]
        global sym_of_key_global
        sym_of_key_global = sym_of_key
        labels = []
        _task_key_idx_map.clear()
        for t in tasks:
            ki = model.marked_ids(t.idx)[0]
            labels.append(kidx[keys[ki]])
            _task_key_idx_map[t.idx] = labels[-1]
        samples = [t.train_x[:256] for t in tasks]
        H = _hidden_all(model, samples)
        y = torch.cat([torch.full((256,), lab, dtype=torch.long) for lab in labels])

        # Raw neuron purity (same metric for raw activations as features).
        raw_mean = _feature_purity(model, tasks, lambda h: h, mode="mean")
        raw_contrast = _feature_purity(model, tasks, lambda h: h, mode="contrast")

        t0 = time.perf_counter()
        sae = train_sae(H, seed)
        t_sae = time.perf_counter() - t0
        with torch.no_grad():
            F_tr = F.relu(sae.enc(H))
            rec = sae.dec(F_tr)
            mse = float(F.mse_loss(rec, H))
            active = (F_tr > 1e-6).any(0).float().mean()
            l0 = (F_tr > 1e-6).float().sum(1).mean()
            # hard-topk view (inference features)
            F_top = sae.features(H)
            l0_top = (F_top > 1e-6).float().sum(1).mean()

        sae_mean = _feature_purity(model, tasks, lambda h: sae.features(h), mode="mean")
        sae_contrast = _feature_purity(model, tasks, lambda h: sae.features(h), mode="contrast")

        def rec_acc(feat_fn):
            Hf = feat_fn(H)
            rh, lam, _ = ridge_fit_select(Hf, y, len(uniq))
            return _key_eval(model, tasks, sym_of_key, lambda h: rh.logits(feat_fn(h)))

        t0 = time.perf_counter()
        acc_raw = rec_acc(lambda h: h)
        t_raw = time.perf_counter() - t0
        t0 = time.perf_counter()
        acc_sae = rec_acc(lambda h: sae.features(h))
        t_sae_head = time.perf_counter() - t0
        t0 = time.perf_counter()
        acc_cat = rec_acc(lambda h: torch.cat([h, sae.features(h)], 1))
        t_cat = time.perf_counter() - t0

        res = dict(
            sae=dict(width=sae.width, k=sae.k, params=sum(p.numel() for p in sae.parameters()),
                     recon_mse=mse, active_feature_share_pre_topk=float(active),
                     mean_l0_pre_topk=float(l0), mean_l0_topk=float(l0_top)),
            purity=dict(raw_mean=raw_mean["purity"], raw_contrast=raw_contrast["purity"],
                        sae_mean=sae_mean["purity"], sae_contrast=sae_contrast["purity"]),
            heads=dict(raw=acc_raw, sae=acc_sae, concat=acc_cat),
            time_s=dict(sae_train=t_sae, raw_head=t_raw, sae_head=t_sae_head, concat_head=t_cat),
        )
        out[str(seed)] = res
        print(f"[sae] seed={seed} purity raw={raw_mean['purity']:.3f} sae={sae_mean['purity']:.3f} "
              f"(contrast {raw_contrast['purity']:.3f}/{sae_contrast['purity']:.3f}) | "
              f"key raw={acc_raw['key_acc']:.3f} sae={acc_sae['key_acc']:.3f} cat={acc_cat['key_acc']:.3f} | "
              f"rec raw={acc_raw['global_acc']:.3f}/{acc_raw['pair01_acc']:.3f} "
              f"sae={acc_sae['global_acc']:.3f}/{acc_sae['pair01_acc']:.3f} "
              f"cat={acc_cat['global_acc']:.3f}/{acc_cat['pair01_acc']:.3f}")

    def m(fn):
        return statistics.mean(fn(out[str(s)]) for s in seeds)

    summary = dict(
        raw_purity_mean=m(lambda r: r["purity"]["raw_mean"]),
        sae_purity_mean=m(lambda r: r["purity"]["sae_mean"]),
        raw_purity_contrast=m(lambda r: r["purity"]["raw_contrast"]),
        sae_purity_contrast=m(lambda r: r["purity"]["sae_contrast"]),
        raw_key_acc=m(lambda r: r["heads"]["raw"]["key_acc"]),
        sae_key_acc=m(lambda r: r["heads"]["sae"]["key_acc"]),
        concat_key_acc=m(lambda r: r["heads"]["concat"]["key_acc"]),
        raw_global=m(lambda r: r["heads"]["raw"]["global_acc"]),
        sae_global=m(lambda r: r["heads"]["sae"]["global_acc"]),
        concat_global=m(lambda r: r["heads"]["concat"]["global_acc"]),
        raw_pair01=m(lambda r: r["heads"]["raw"]["pair01_acc"]),
        sae_pair01=m(lambda r: r["heads"]["sae"]["pair01_acc"]),
        concat_pair01=m(lambda r: r["heads"]["concat"]["pair01_acc"]),
        recon_mse=m(lambda r: r["sae"]["recon_mse"]),
        active_feature_share_pre_topk=m(lambda r: r["sae"]["active_feature_share_pre_topk"]),
        mean_l0_topk=m(lambda r: r["sae"]["mean_l0_topk"]),
        mean_sae_train_s=m(lambda r: r["time_s"]["sae_train"]),
        params=m(lambda r: r["sae"]["params"]),
    )
    return out, summary


# --------------------------------------------------------------------------- #
# 3. SNR dead-neuron reset
# --------------------------------------------------------------------------- #
def train_all_snr(tasks, seed, reset=True, fire_eps=0.01, reset_pct=None):
    model = ReconNet(h=H, seed=seed)
    gen_reset = torch.Generator().manual_seed(seed * 991 + 3)
    resets = []
    for task in tasks:
        model.train_task(task, rule="align_act", workspace=WORKSPACE, seed=seed)
        model.stamp_session_digit("session")
        if reset:
            with torch.no_grad():
                h = model.hidden(task.train_x)
                fire = (h > 1e-6).float().mean(0)
            dead = [i for i in range(model.h) if model.symbol[i] is None and fire[i] < fire_eps]
            if reset_pct is not None:
                # reset the lowest-firing unmarked neurons down to reset_pct of H
                free = [i for i in range(model.h) if model.symbol[i] is None]
                k = int(round(reset_pct * model.h))
                order = sorted(free, key=lambda i: float(fire[i]))
                dead = order[:k]
            for nid in dead:
                with torch.no_grad():
                    model.W_in[nid] = torch.randn(model.d_in, generator=gen_reset) / math.sqrt(model.d_in)
                    model.b_in[nid] = 0.0
                    model.W_out[:, nid] = 0.0
            resets.append(len(dead))
        model.frozen_cols[task.slice] = True
    # same output-head cleanup as run_sprint.train_all
    saved_frozen = model.frozen_cols.clone()
    model.frozen_cols = torch.zeros_like(saved_frozen)
    for task in tasks:
        model.train_output_head(task, seed=seed)
        model.frozen_cols = saved_frozen.clone()
    return model, resets


def _eval_model(model, tasks):
    accs = {t.symbol: model.task_accuracy(t) for t in tasks}
    with torch.no_grad():
        dead_end = []
        for i in range(model.h):
            fire = (model.hidden(torch.cat([t.train_x for t in tasks], 0)) > 1e-6).float().mean(0)[i]
            if float(fire) < 0.01:
                dead_end.append(i)
    return dict(
        task_acc=float(statistics.mean(accs.values())),
        per_task=accs,
        router=roc_router_acc(model, tasks),
        purity=float(statistics.mean(tag_purity(model, tasks).values())),
        dead_neurons_end=len(dead_end),
        marked=sum(1 for s in model.symbol if s is not None),
    )


def exp_snr(seeds):
    out = {}
    for seed in seeds:
        tasks = build_tasks(seed)
        t0 = time.perf_counter()
        m_ctrl = train_all(tasks, "align_act", seed)
        ctrl = _eval_model(m_ctrl, tasks)
        t_ctrl = time.perf_counter() - t0

        t0 = time.perf_counter()
        m_snr, resets = train_all_snr(tasks, seed, reset=True, fire_eps=0.01)
        snr = _eval_model(m_snr, tasks)
        t_snr = time.perf_counter() - t0

        res = dict(ctrl=ctrl, snr=snr, resets=resets,
                   time_s=dict(ctrl=t_ctrl, snr=t_snr),
                   delta=dict(
                       task_acc=snr["task_acc"] - ctrl["task_acc"],
                       router_global=snr["router"]["global_acc"] - ctrl["router"]["global_acc"],
                       pair01=snr["router"]["pair01_acc"] - ctrl["router"]["pair01_acc"],
                       purity=snr["purity"] - ctrl["purity"],
                   ))
        out[str(seed)] = res
        print(f"[snr] seed={seed} reset={sum(resets)} ctrl task={ctrl['task_acc']:.3f} "
              f"router={ctrl['router']['global_acc']:.3f} pure={ctrl['purity']:.3f} | "
              f"snr task={snr['task_acc']:.3f} router={snr['router']['global_acc']:.3f} "
              f"pure={snr['purity']:.3f} dead={ctrl['dead_neurons_end']}->{snr['dead_neurons_end']}")

    def m_arm(arm, fn):
        return statistics.mean(fn(out[str(s)][arm]) for s in seeds)

    summary = dict(
        ctrl_task_acc=m_arm("ctrl", lambda r: r["task_acc"]),
        snr_task_acc=m_arm("snr", lambda r: r["task_acc"]),
        ctrl_router=m_arm("ctrl", lambda r: r["router"]["global_acc"]),
        snr_router=m_arm("snr", lambda r: r["router"]["global_acc"]),
        ctrl_pair01=m_arm("ctrl", lambda r: r["router"]["pair01_acc"]),
        snr_pair01=m_arm("snr", lambda r: r["router"]["pair01_acc"]),
        ctrl_purity=m_arm("ctrl", lambda r: r["purity"]),
        snr_purity=m_arm("snr", lambda r: r["purity"]),
        ctrl_dead=m_arm("ctrl", lambda r: r["dead_neurons_end"]),
        snr_dead=m_arm("snr", lambda r: r["dead_neurons_end"]),
        total_resets=sum(sum(out[str(s)]["resets"]) for s in seeds),
        seeds_with_gain_router=sum(
            1 for s in seeds if out[str(s)]["delta"]["router_global"] > 0),
    )
    return out, summary


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", choices=["faast", "sae", "snr", "all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=os.path.join("..", "mesures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    exps = {"faast": exp_faast, "sae": exp_sae, "snr": exp_snr}
    names = list(exps) if args.exp == "all" else [args.exp]
    for name in names:
        t0 = time.perf_counter()
        res, summary = exps[name](args.seeds)
        wall = time.perf_counter() - t0
        path = os.path.join(args.out, f"proto_{name}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(dict(experiment=name, seeds=args.seeds, wall_sec=wall,
                           results=res, summary=summary), fh, indent=2)
        print(f"== {name}: {wall:.1f}s -> {path}")
        print("   summary:", json.dumps(summary))


if __name__ == "__main__":
    main()
