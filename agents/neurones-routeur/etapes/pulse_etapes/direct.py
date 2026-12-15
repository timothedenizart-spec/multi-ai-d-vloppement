"""Execution normale (directe, sans moteur) du bras full v1, avec predictions.

Reproduit a l'identique pulse.harness.run_arm pour ArmCfg("full") et enregistre
en plus les predicitions par tache, la retention et les decisions du routeur.
Sert de reference pour l'invariance au bit pres.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from pulse.harness import ArmCfg, MAIN, _batch
from pulse.model import PulseNet
from pulse.tasks import N_OUT, build_tasks
from pulse import router as router_mod

FULL_CFG = ArmCfg("full")


@torch.no_grad()
def _accuracy_and_pred(model, task, mask, split="test", comm=False):
    x, y = (task.train_x, task.train_y) if split == "train" else (task.test_x, task.test_y)
    out = model(x, mask=mask, comm=comm, sample=False)
    pred = out[:, task.slice].argmax(1)
    return float((pred == y).float().mean()), pred.detach().cpu().numpy().astype(np.int64)


def _rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def run_direct_full(seed=0, verbose=False):
    cfg = FULL_CFG
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed * 1000 + 7)
    tasks = build_tasks(seed)
    model = PulseNet(n_out=N_OUT, h=MAIN["h_init"], seed=seed)
    frozen_cols = torch.zeros(N_OUT, dtype=torch.bool)
    t_start = time.perf_counter()
    learning, retention, geo, routing = [], [], [], []
    acc_after = {}
    task_preds = {}
    steps_total, steps_time = 0, 0.0

    for task in tasks:
        attempts, grown = 0, 0
        while True:
            if cfg.growth and attempts > 0:
                if model.n_neurons() + MAIN["grow_k"] > MAIN["h_max"]:
                    break
                model.grow(MAIN["grow_k"], gen)
                grown += len(range(1, MAIN["grow_k"] + 1))
            mask = model.active_mask(task.idx, cfg.halo) if cfg.masked \
                else torch.ones(model.n_neurons(), dtype=torch.bool)
            model.set_freeze(mask, frozen_cols)
            opt = torch.optim.Adam(model.parameters(), lr=MAIN["lr"])
            t_train = time.perf_counter()
            for _ in range(MAIN["steps"]):
                xb, yb = _batch(task, "train", MAIN["batch"], gen)
                out = model(xb, mask=mask, comm=cfg.comm, sample=True)
                loss = F.cross_entropy(out[:, task.slice], yb)
                opt.zero_grad()
                loss.backward()
                model.post_backward()
                opt.step()
                model.post_step()
            steps_time += time.perf_counter() - t_train
            steps_total += MAIN["steps"]
            attempts += 1
            train_acc, _ = _accuracy_and_pred(model, task, mask, "train", cfg.comm)
            if train_acc >= MAIN["threshold"] or attempts >= cfg.attempts:
                break

        if cfg.tag:
            with torch.no_grad():
                h = model.hidden(task.train_x, mask)
                mean_act = h.mean(0)
            model.tag_task(task.idx, mean_act, MAIN["tag_k"])
        n_tags = len(model.tags.get(task.idx, []))
        eval_mask = model.active_mask(task.idx, cfg.halo, workspace=0) if cfg.masked \
            else torch.ones(model.n_neurons(), dtype=torch.bool)
        active = int(mask.sum())
        test_acc, pred = _accuracy_and_pred(model, task, eval_mask, "test", cfg.comm)
        acc_after[task.idx] = test_acc
        task_preds[task.idx] = pred

        with torch.no_grad():
            hb = (model.hidden(task.train_x, mask) > 0).float()
            coact = (hb.T @ hb) / hb.shape[0]
            idx = torch.nonzero(mask).flatten()
            if len(idx) > 1:
                sub = model.distances()[idx][:, idx]
                iu = torch.triu_indices(len(idx), len(idx), offset=1)
                d_mean = float(sub[iu[0], iu[1]].mean())
                p = torch.exp(-(sub ** 2) / (model.sigma ** 2))
                p_mean = float(p[iu[0], iu[1]].mean())
            else:
                d_mean = p_mean = 0.0
        if cfg.tag:
            model.update_positions(coact)
        geo.append(dict(task=task.idx + 1, name=task.name, mean_dist=d_mean,
                        mean_p=p_mean, active=active, neurons=model.n_neurons()))
        learning.append(dict(
            task=task.idx + 1, name=task.name, train_acc=train_acc,
            test_acc=test_acc, steps=MAIN["steps"] * attempts, attempts=attempts,
            neurons=model.n_neurons(), grown=grown, active=active,
            active_frac=active / model.n_neurons(), n_tags=n_tags,
        ))
        frozen_cols[task.slice] = True
        if verbose:
            print(f"  direct {task.name:8s} acc={test_acc:.3f} H={model.n_neurons()}", flush=True)

    retention_preds = {}
    for task in tasks:
        mask = model.active_mask(task.idx, cfg.halo, workspace=0) if cfg.masked \
            else torch.ones(model.n_neurons(), dtype=torch.bool)
        final, pred = _accuracy_and_pred(model, task, mask, "test", cfg.comm)
        retention_preds[task.idx] = pred
        retention.append(dict(task=task.idx + 1, name=task.name,
                              acc_after=acc_after[task.idx], acc_final=final,
                              drop=acc_after[task.idx] - final))

    net = router_mod.train_router(tasks, seed=seed)
    r_acc, rpred, ytrue = router_mod.eval_router(net, tasks, seed=seed)
    pipeline_preds = {}
    for task in tasks:
        sel = rpred[ytrue == task.idx].mode().values.item()
        mask = model.active_mask(sel, cfg.halo, workspace=0) if cfg.masked \
            else torch.ones(model.n_neurons(), dtype=torch.bool)
        _, pred = _accuracy_and_pred(model, task, mask, "test", cfg.comm)
        pipeline_preds[task.idx] = pred
        routing.append(dict(task=task.idx + 1, name=task.name, selected=sel + 1,
                            correct=bool(sel == task.idx),
                            pipeline_acc=float((pred == task.test_y.numpy()).mean()),
                            n_tags=len(model.tags.get(sel, []))))

    params = sum(p.numel() for p in model.parameters())
    wall = time.perf_counter() - t_start
    tags_plain = {int(k): list(v) for k, v in model.tags.items()}
    import hashlib
    labels_sha = hashlib.sha256(repr({
        str(k): [list(x) for x in v] for k, v in tags_plain.items()
    }).encode("utf-8")).hexdigest()
    return {
        "seed": seed, "h_final": model.n_neurons(), "params": params,
        "wall_s": wall, "steps": steps_total,
        "peak_rss_mb": _rss_mb(),
        "tags": tags_plain,
        "core": {int(k): list(v) for k, v in model.core.items()},
        "labels_sha": labels_sha,
        "learning": learning, "retention": retention, "geo": geo,
        "routing": routing, "router_acc": r_acc,
        "router_pred": rpred.numpy().astype(np.int64),
        "router_ytrue": ytrue.numpy().astype(np.int64),
        "task_preds": task_preds, "retention_preds": retention_preds,
        "pipeline_preds": pipeline_preds,
        "weight_shas": {
            "W_in": _sha(model.W_in), "b_in": _sha(model.b_in),
            "W_out": _sha(model.W_out), "b_out": _sha(model.b_out),
            "pos": _sha(model.pos), "Cw": _sha(model.Cw),
        },
    }


def _sha(t):
    import hashlib
    a = np.ascontiguousarray(t.detach().cpu().numpy())
    return hashlib.sha256(a.tobytes()).hexdigest()
