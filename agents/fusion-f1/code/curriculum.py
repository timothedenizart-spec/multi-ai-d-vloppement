"""Curriculum 8 taches: croissance, etiquettes dures (coeur K=8, halo 0), phase 2, routeur.

Regle d'etiquettes: au debut de chaque tache, 8 neurones libres recoivent l'etiquette du groupe
de la tache. Pendant l'entrainement de la tache g, seuls les neurones libres et ceux du groupe g
recoivent du gradient (halo 0). Si moins de 8 neurones libres restent, on ajoute un bloc de 8.
La croissance par blocs de 8 se declenche aussi quand le critere de succes (0,90) est atteint.
"""
import numpy as np
import torch
from pulse import data, tasks, model as M, train as T, common as C

SEQ = tasks.TASK_NAMES[1:]
TEXT_GROUP = 1


def free_units(model):
    return [i for i in range(model.d) if int(model.labels[i]) == 0]


def label_core(model, group, k=8, grow_if_needed=True):
    free = free_units(model)
    if len(free) < k and grow_if_needed and model.d + 8 <= model.cap:
        model.grow(8, group=0)
        free = free_units(model)
    units = free[:k]
    model.set_labels(group, units)
    return units


def add_replay_task(rep, suite, group, seed):
    g = np.random.default_rng(seed + group)
    ids = []
    for _ in range(300):
        p, a = suite.gen(SEQ[group - 2], g)
        ids.extend(p + a)
    rep.add_task(group, np.array(ids, dtype=np.int32), g)


def run_curriculum(seed, use_labels=True, use_growth=True, use_replay=True, use_router=True,
                   steps_text=400, steps_task=1200, lr=0.2, phase2_steps=120, verbose=False,
                   freeze_emb=False):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=True)
    opt = T.make_opt(m, lr)
    rng = np.random.default_rng(seed)
    rep = T.Replay() if use_replay else None
    log = {"seed": seed, "arms": dict(labels=use_labels, growth=use_growth,
                                      replay=use_replay, router=use_router),
           "params0": m.n_params(), "phases": []}

    r = T.train_steps(m, opt, C.lm_step_fn(d, 24, 128, seed + 1), steps_text, lr)
    bpcA0 = T.lm_eval(m, d, "val")["bpc"]
    log["bpcA_after_A"] = bpcA0
    log["sec_text"] = r["sec_per_step"]
    if rep:
        rep.add_task(0, d["train"], rng)
    if use_labels:
        label_core(m, TEXT_GROUP)

    for gi, name in enumerate(SEQ, start=2):
        if use_labels:
            units = label_core(m, gi)
        before = T.score_task(m, suite, name, n=150)
        fn = C.task_step_fn(suite, name, 64, seed * 100 + gi, rep=rep)
        r = T.train_steps(m, opt, fn, steps_task, lr,
                          mask_group=gi if use_labels else None, freeze_emb=freeze_emb)
        acc = T.score_task(m, suite, name, n=300)
        ph = {"task": name, "acc_before": before, "acc_after_phase": acc,
              "sec_per_step": r["sec_per_step"], "loss_last": r["loss_last"],
              "d_end": m.d, "grew": False}
        if rep:
            add_replay_task(rep, suite, gi, seed)
        if use_growth and acc >= 0.90 and m.d + 8 <= m.cap:
            new = list(range(m.d, m.d + 8))
            m.grow(8, group=gi)
            if use_labels:
                m.set_labels(gi, new)
            ph["grew"] = True
            r2 = T.train_steps(m, opt, fn, phase2_steps, lr * 0.5,
                               mask_group=gi if use_labels else None, only_new=use_labels)
            ph["phase2_sec_per_step"] = r2["sec_per_step"]
            ph["acc_p2"] = T.score_task(m, suite, name, n=300)
        log["phases"].append(ph)
        if verbose:
            print(ph, flush=True)

    ret = {n: T.score_task(m, suite, n, n=400) for n in SEQ}
    log["retention"] = ret
    log["retention_mean"] = float(np.mean(list(ret.values())))
    log["retention_min"] = float(min(ret.values()))
    log["bpcA_end"] = T.lm_eval(m, d, "val")["bpc"]
    log["forget_A"] = log["bpcA_end"] - bpcA0
    log["params_end"] = m.n_params()
    log["d_end"] = m.d
    log["replay_bytes"] = rep.bytes if rep else 0
    log["sec_per_step_mean"] = float(np.mean([p["sec_per_step"] for p in log["phases"]]))
    log["sec_text"] = log["sec_text"]
    log["n_labeled"] = int((m.labels[:m.d] != 0).sum())
    if use_router:
        log["router"] = router_eval(m, suite, seed)
    return log


@torch.no_grad()
def router_eval(model, suite, seed, sizes=(64, 256, 1024), probes=300):
    rng = np.random.default_rng(seed + 900)
    rng2 = np.random.default_rng(seed + 901)
    feats, test = {}, {}
    for n in SEQ:
        X, _ = suite.batch(n, max(sizes) + 10, rng)
        feats[n] = model.task_vector(model(torch.as_tensor(X), keep_h=True)[1]["hs"]).numpy()
        X, _ = suite.batch(n, probes, rng2)
        test[n] = model.task_vector(model(torch.as_tensor(X), keep_h=True)[1]["hs"]).numpy()
    out = {}
    for k in sizes:
        means = np.stack([feats[n][:k].mean(0) for n in SEQ])
        correct = tot = 0
        for i, n in enumerate(SEQ):
            dd = ((test[n][:, None, :] - means[None]) ** 2).sum(-1)
            correct += int((dd.argmin(1) == i).sum())
            tot += len(dd)
        out[k] = correct / tot
    return out
