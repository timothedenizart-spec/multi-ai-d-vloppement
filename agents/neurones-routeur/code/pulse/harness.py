"""Training harness: one shared network, tasks in sequence, tagged masks and growth."""
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .model import PulseNet
from . import router as router_mod
from .tasks import N_OUT


@dataclass
class ArmCfg:
    name: str
    growth: bool = True
    masked: bool = True
    halo: float = 0.25
    comm: bool = True
    tag: bool = True
    h_fixed: int = None
    attempts: int = 6


MAIN = dict(h_init=16, h_max=160, grow_k=8, steps=150, lr=3e-3,
            batch=64, tag_k=8, threshold=0.90)


def _rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _batch(task, split, bs, g):
    x, y = (task.train_x, task.train_y) if split == "train" else (task.test_x, task.test_y)
    idx = torch.randint(0, x.shape[0], (bs,), generator=g)
    return x[idx], y[idx]


@torch.no_grad()
def accuracy(model, task, mask, split="test", comm=False):
    x, y = (task.train_x, task.train_y) if split == "train" else (task.test_x, task.test_y)
    out = model(x, mask=mask, comm=comm, sample=False)
    pred = out[:, task.slice].argmax(1)
    return float((pred == y).float().mean())


def run_arm(cfg: ArmCfg, tasks, seed=0, h_ref=None, verbose=True):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed * 1000 + 7)
    h0 = cfg.h_fixed if cfg.h_fixed else MAIN["h_init"]
    if cfg.h_fixed is None and not cfg.growth and h_ref is not None:
        h0 = h_ref
    model = PulseNet(n_out=N_OUT, h=h0, seed=seed)
    frozen_cols = torch.zeros(N_OUT, dtype=torch.bool)

    learning, geo = [], []
    acc_after = {}
    steps_total, steps_time = 0, 0.0
    peak_rss = _rss_mb()
    t_start = time.perf_counter()
    all_grad_probe = None

    for task in tasks:
        attempts = 0
        grown = 0
        while True:
            if cfg.growth and attempts > 0:
                if model.n_neurons() + MAIN["grow_k"] > MAIN["h_max"]:
                    break
                new_ids = model.grow(MAIN["grow_k"], gen)
                grown += len(new_ids)
                all_grad_probe = new_ids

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
            train_acc = accuracy(model, task, mask, "train", cfg.comm)
            if train_acc >= MAIN["threshold"] or attempts >= cfg.attempts:
                break

        # --- tag the task: top-K mean activation among active neurons
        if cfg.tag:
            with torch.no_grad():
                h = model.hidden(task.train_x, mask)
                mean_act = h.mean(0)
            model.tag_task(task.idx, mean_act, MAIN["tag_k"])
        n_tags = len(model.tags.get(task.idx, []))

        # evaluation uses the symbol only: tags + halo, no untagged workspace
        if cfg.masked:
            eval_mask = model.active_mask(task.idx, cfg.halo, workspace=0)
        else:
            eval_mask = torch.ones(model.n_neurons(), dtype=torch.bool)
        active = int(mask.sum())
        test_acc = accuracy(model, task, eval_mask, "test", cfg.comm)
        acc_after[task.idx] = test_acc

        # --- proximity + communication stats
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
        peak_rss = max(peak_rss, _rss_mb())
        if verbose:
            print(f"  {task.name:8s} acc={test_acc:.3f} train={train_acc:.3f} "
                  f"neu={model.n_neurons():3d} act={active:3d} "
                  f"({active/model.n_neurons():.0%}) steps={MAIN['steps']*attempts}")

    # --- retention with the oracle symbol
    retention = []
    for task in tasks:
        mask = model.active_mask(task.idx, cfg.halo, workspace=0) if cfg.masked \
            else torch.ones(model.n_neurons(), dtype=torch.bool)
        final = accuracy(model, task, mask, "test", cfg.comm)
        retention.append(dict(task=task.idx + 1, name=task.name,
                              acc_after=acc_after[task.idx], acc_final=final,
                              drop=acc_after[task.idx] - final))

    # --- router (trained and tested on label-free descriptors)
    net = router_mod.train_router(tasks, seed=seed)
    r_acc, pred, ytrue = router_mod.eval_router(net, tasks, seed=seed)

    # --- pipeline: router picks the symbol, then tagged activation runs
    routing = []
    for task in tasks:
        sel = pred[ytrue == task.idx].mode().values.item()
        mask = model.active_mask(sel, cfg.halo, workspace=0) if cfg.masked \
            else torch.ones(model.n_neurons(), dtype=torch.bool)
        acc = accuracy(model, task, mask, "test", cfg.comm)
        routing.append(dict(task=task.idx + 1, name=task.name, selected=sel + 1,
                            correct=bool(sel == task.idx), pipeline_acc=acc,
                            n_tags=len(model.tags.get(sel, []))))

    params = sum(p.numel() for p in model.parameters())
    wall = time.perf_counter() - t_start
    return dict(run_id=f"{cfg.name}_s{seed}", arm=cfg.name, seed=seed,
                cfg=cfg, model=model, learning=learning, retention=retention,
                geo=geo, routing=routing, router_acc=r_acc,
                steps=steps_total, sec_per_step=steps_time / max(steps_total, 1),
                params=params, wall=wall, peak_rss=peak_rss,
                h_final=model.n_neurons(), tags=dict(model.tags))
