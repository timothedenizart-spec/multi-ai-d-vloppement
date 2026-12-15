"""M2 — trois strategies de conservation sur les 8 taches, meme socle, meme budget par bras.

1. frozen  : une copie figee du socle par tache, routeur sur 52 valeurs (le plafond).
2. head    : socle commun + une petite tete par tache (32 unites), sequentiel, sans rejeu,
             socle a lr reduit (0,04) pour limiter la derive.
3. replay  : le meilleur rejeu actuel (10 %, croissance, sans etiquettes) = temoin.

Retention = score de chaque tache apres tout le curriculum. 8 taches : A texte (top-1 val)
+ B..H synthetiques (exactitude du token de reponse).
"""
import argparse, copy, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pulse import data, tasks, model as M, train as T, common as C

SEQ = tasks.TASK_NAMES[1:]
ALL = tasks.TASK_NAMES
ANS = {}


def answer_ids(suite, name):
    if name == "B_rappel":
        return list(suite.vals)
    if name == "C_comptage":
        return list(suite.dig)
    if name in ("D_copie", "E_inverse"):
        return list(suite.keys[:8])
    if name == "F_parite":
        return list(suite.bit)
    if name == "G_modadd":
        return list(suite.keys[:8])
    if name == "H_majorite":
        return list(suite.keys[:16])
    raise ValueError(name)


def setup(seed):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=True)
    return d, suite, m


def text_score(m, d):
    return T.lm_eval(m, d, "val")["top1"], T.lm_eval(m, d, "val")["bpc"]


# ---------------------------------------------------------------- bras frozen
def run_frozen(seed, steps_text=300, steps_task=900, lr=0.2):
    d, suite, m = setup(seed)
    opt = T.make_opt(m, lr)
    T.train_steps(m, opt, C.lm_step_fn(d, 24, 128, seed + 1), steps_text, lr)
    snaps = [copy.deepcopy(m)]
    rmeans = []
    rng = np.random.default_rng(seed + 50)
    ids = d["train"]
    starts = rng.integers(0, len(ids) - 129, size=256)
    X = np.stack([ids[s:s + 128] for s in starts])
    with torch.no_grad():
        H = snaps[0](torch.as_tensor(X), keep_h=True)[1]["hs"]
        rmeans.append(snaps[0].task_vector(H).numpy().mean(0))
    secs = []
    for gi, name in enumerate(SEQ, start=2):
        r = T.train_steps(m, opt, C.task_step_fn(suite, name, 64, seed * 100 + gi),
                          steps_task, lr)
        secs.append(r["sec_per_step"] * steps_task)
        s = copy.deepcopy(m)
        s.eval()
        snaps.append(s)
        rng = np.random.default_rng(seed + 50 + gi)
        X, _ = suite.batch(name, 256, rng)
        with torch.no_grad():
            H = s(torch.as_tensor(X), keep_h=True)[1]["hs"]
            rmeans.append(s.task_vector(H).numpy().mean(0))
    # score oracle: chaque copie sur sa propre tache (le plafond si le routage est parfait)
    oracle = {"A_langue": T.lm_eval(snaps[0], d, "val", n_windows=40)["top1"]}
    for i, name in enumerate(SEQ, start=1):
        oracle[name] = T.score_task(snaps[i], suite, name, n=300, seed=seed + 999)

    # routage par lot, features prises sous la DERNIERE copie (le modele qui existe a la fin)
    last = snaps[-1]
    means, probes = [], []
    for name in ALL:
        if name == "A_langue":
            ids = d["val"]
            r = np.random.default_rng(seed + 5)
            st = r.integers(0, len(ids) - 129, size=256)
            X = np.stack([ids[s:s + 128] for s in st])
        else:
            X, _ = suite.batch(name, 256, np.random.default_rng(seed + 50))
        with torch.no_grad():
            H = last(torch.as_tensor(X), keep_h=True)[1]["hs"]
            means.append(last.task_vector(H).numpy().mean(0))
    means = np.stack(means)
    routed = {}
    for i, name in enumerate(ALL):
        if name == "A_langue":
            ids = d["val"]
            r = np.random.default_rng(seed + 5)
            st = r.integers(0, len(ids) - 129, size=300)
            X = np.stack([ids[s:s + 128] for s in st])
        else:
            X, _ = suite.batch(name, 300, np.random.default_rng(seed + 999))
        with torch.no_grad():
            H = last(torch.as_tensor(X), keep_h=True)[1]["hs"]
            v = last.task_vector(H).numpy().mean(0)
        sel = int(((means - v[None]) ** 2).sum(-1).argmin())
        if name == "A_langue":
            routed[name] = T.lm_eval(snaps[sel], d, "val", n_windows=40)["top1"]
        else:
            routed[name] = T.score_task(snaps[sel], suite, name, n=300, seed=seed + 999)
        routed[name + "_sel"] = sel
    hits = sum(1 for i, n in enumerate(ALL) if routed[n + "_sel"] == i)
    clean = {n: routed[n] for n in ALL}
    mem = sum(p.numel() for s in snaps for p in s.parameters()) * 4
    nparam = sum(p.numel() for p in snaps[0].parameters())
    return {"seed": seed, "arm": "frozen", "oracle": oracle, "routed": clean,
            "ret_mean": float(np.mean(list(oracle.values()))),
            "ret_min": float(min(oracle.values())),
            "routed_mean": float(np.mean(list(clean.values()))),
            "routed_min": float(min(clean.values())),
            "router_hits": hits,
            "params_total": mem // 4, "params_one": nparam, "mem_bytes": mem,
            "sec_task": float(np.mean(secs)), "n_copies": len(snaps)}


# ---------------------------------------------------------------- bras head
class Heads(nn.Module):
    def __init__(self, d, suite):
        super().__init__()
        self.map = {n: answer_ids(suite, n) for n in SEQ}
        self.idx = {n: {g: i for i, g in enumerate(self.map[n])} for n in SEQ}
        self.net = nn.ModuleDict({n: nn.Sequential(nn.Linear(d, 32), nn.Tanh(),
                                                   nn.Linear(32, len(self.map[n])))
                                  for n in SEQ})

    def logits(self, name, H):
        return self.net[name](H)

    def localize(self, name, Y):
        m = torch.full_like(Y, -100)
        for g, i in self.idx[name].items():
            m[Y == g] = i
        return m


def run_head(seed, steps_text=300, steps_task=900, lr_trunk=0.04, lr_head=0.2):
    d, suite, m = setup(seed)
    heads = Heads(48, suite)
    opt_t = torch.optim.SGD(m.parameters(), lr=lr_trunk, momentum=0.9, nesterov=True)
    opt_h = torch.optim.SGD(heads.parameters(), lr=lr_head, momentum=0.9, nesterov=True)
    T.train_steps(m, opt_t, C.lm_step_fn(d, 24, 128, seed + 1), steps_text, lr_trunk)
    secs = []
    for gi, name in enumerate(SEQ, start=2):
        rng = np.random.default_rng(seed * 100 + gi)
        t0 = time.time()
        for i in range(steps_task):
            X, Y = suite.batch(name, 64, rng)
            x = torch.as_tensor(X)
            y = torch.as_tensor(Y)
            ly = heads.localize(name, y)
            H = m(x, keep_h=True)[1]["hs"]
            loss = F.cross_entropy(heads.logits(name, H).reshape(-1, len(heads.map[name])),
                                   ly.reshape(-1), ignore_index=-100)
            opt_t.zero_grad(set_to_none=True)
            opt_h.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(heads.parameters()), 1.0)
            opt_t.step()
            opt_h.step()
        secs.append(time.time() - t0)
    # scores par tete (oracle)
    oracle = {}
    oracle["A_langue"] = T.lm_eval(m, d, "val", n_windows=40)["top1"]
    for name in SEQ:
        X, Y = suite.batch(name, 300, np.random.default_rng(seed + 999))
        with torch.no_grad():
            H = m(torch.as_tensor(X), keep_h=True)[1]["hs"]
            pred = heads.logits(name, H).argmax(-1)
        y = torch.as_tensor(Y)
        msk = y != -100
        oracle[name] = float((pred[msk] == torch.as_tensor(heads.localize(name, y))[msk]).float().mean())
    nhead = sum(p.numel() for p in heads.parameters())
    return {"seed": seed, "arm": "head", "oracle": oracle,
            "ret_mean": float(np.mean(list(oracle.values()))),
            "ret_min": float(min(oracle.values())),
            "params_trunk": m.n_params(), "params_heads": nhead,
            "params_total": m.n_params() + nhead, "mem_bytes": nhead * 4,
            "sec_task": float(np.mean(secs))}


# ---------------------------------------------------------------- bras replay
def run_replay(seed, steps_text=300, steps_task=900, lr=0.2):
    d, suite, m = setup(seed)
    opt = T.make_opt(m, lr)
    rng = np.random.default_rng(seed)
    rep = T.Replay()
    T.train_steps(m, opt, C.lm_step_fn(d, 24, 128, seed + 1), steps_text, lr)
    rep.add_task(0, d["train"], rng)
    secs = []
    for gi, name in enumerate(SEQ, start=2):
        r = T.train_steps(m, opt, C.task_step_fn(suite, name, 64, seed * 100 + gi, rep=rep),
                          steps_task, lr)
        secs.append(r["sec_per_step"] * steps_task)
        g = np.random.default_rng(seed + gi)
        ids = []
        for _ in range(300):
            p, a = suite.gen(name, g)
            ids.extend(p + a)
        rep.add_task(gi, np.array(ids, dtype=np.int32), g)
    oracle = {"A_langue": T.lm_eval(m, d, "val", n_windows=40)["top1"]}
    for name in SEQ:
        oracle[name] = T.score_task(m, suite, name, n=300, seed=seed + 999)
    return {"seed": seed, "arm": "replay", "oracle": oracle,
            "ret_mean": float(np.mean(list(oracle.values()))),
            "ret_min": float(min(oracle.values())),
            "params_total": m.n_params(), "mem_bytes": rep.bytes,
            "sec_task": float(np.mean(secs)), "d_end": m.d}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default="replay,frozen,head")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--steps_task", type=int, default=900)
    p.add_argument("--steps_text", type=int, default=300)
    a = p.parse_args()
    fns = {"replay": run_replay, "frozen": run_frozen, "head": run_head}
    for arm in a.arms.split(","):
        out = []
        for s in [int(x) for x in a.seeds.split(",")]:
            t0 = time.time()
            r = fns[arm](s, steps_task=a.steps_task, steps_text=a.steps_text)
            r["wall"] = round(time.time() - t0, 1)
            print(json.dumps(r), flush=True)
            out.append(r)
        T.save_run("m2_" + arm, out)
        print(f"--- {arm}: ret_mean", [round(x['ret_mean'], 3) for x in out],
              "ret_min", [round(x['ret_min'], 3) for x in out], flush=True)
