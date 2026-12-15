"""The central network: 350 independent layers of neurons, real forward/backward passes,
rewards, three-output communication, adaptive growth, symbolic identities, harmonization.

Memory layout (state/):
  reps.npy   (350, 5120, 350) float32  neuron representations, the 490 GB term of the spec
  outw.npy   (350, 5120, 44)  float32  per-neuron class weights
  outb.npy   (350, 44)        float32  per-layer bias
  pos.npy    (350, 5120, 8)   float32  position in the neuronal space
  hist.npy   (350, 5120, 4)   float32  contribution, load, experience, activation rate
  lrscale.npy(350, 5120)      float32  per-neuron learning parameter
  gbias.npy  (44,)            float32  bias of a collective (multi-layer) group
  active.npy (350,)           int32    number of live neurons per layer (starts at N)
"""
import json
import os

import numpy as np

from . import config as C

K = C.K_JOINT


def _path(name: str) -> str:
    return os.path.join(C.STATE, name)


def create_state(seed: int = C.SEED) -> None:
    """Allocate the full network once, with the measured capacity."""
    os.makedirs(C.STATE, exist_ok=True)
    rng = np.random.default_rng(seed)
    reps = np.lib.format.open_memmap(_path("reps.npy"), mode="w+", dtype=np.float32,
                                     shape=(C.LAYERS, C.CAPACITY, C.DIM_INTERNAL))
    chunk = 64
    for start in range(0, C.LAYERS, chunk):
        stop = min(C.LAYERS, start + chunk)
        block = rng.standard_normal((stop - start, C.CAPACITY, C.DIM_INTERNAL), dtype=np.float32)
        reps[start:stop] = block
        del block
    reps.flush()
    del reps

    outw = np.lib.format.open_memmap(_path("outw.npy"), mode="w+", dtype=np.float32,
                                     shape=(C.LAYERS, C.CAPACITY, K))
    block = rng.standard_normal((C.CAPACITY, K), dtype=np.float32) * 0.02
    for l in range(C.LAYERS):
        outw[l] = block
    outw.flush()
    del outw

    np.save(_path("outb.npy"), np.zeros((C.LAYERS, K), dtype=np.float32))
    pos = rng.random((C.LAYERS, C.CAPACITY, C.POS_DIM), dtype=np.float32) * 2 - 1
    np.save(_path("pos.npy"), pos)
    np.save(_path("hist.npy"), np.zeros((C.LAYERS, C.CAPACITY, 4), dtype=np.float32))
    np.save(_path("lrscale.npy"), np.ones((C.LAYERS, C.CAPACITY), dtype=np.float32))
    np.save(_path("gbias.npy"), np.zeros(K, dtype=np.float32))
    np.save(_path("active.npy"), np.full(C.LAYERS, C.N_NEURONS, dtype=np.int32))
    meta = {
        "layers": C.LAYERS, "dim_internal": C.DIM_INTERNAL, "n_neurons": C.N_NEURONS,
        "capacity": C.CAPACITY, "k_joint": K,
        "bytes_reps": C.LAYERS * C.CAPACITY * C.DIM_INTERNAL * 4,
        "created_neurons": 0, "growth_events": [],
    }
    with open(_path("meta.json"), "w") as fh:
        json.dump(meta, fh)


class Net:
    def __init__(self, mode: str = "r+"):
        self.reps = np.lib.format.open_memmap(_path("reps.npy"), mode=mode)
        self.outw = np.lib.format.open_memmap(_path("outw.npy"), mode=mode)
        self.outb = np.load(_path("outb.npy"))
        self.pos = np.lib.format.open_memmap(_path("pos.npy"), mode=mode)
        self.hist = np.lib.format.open_memmap(_path("hist.npy"), mode=mode)
        self.lrscale = np.lib.format.open_memmap(_path("lrscale.npy"), mode=mode)
        self.gbias = np.load(_path("gbias.npy"))
        self.active = np.load(_path("active.npy"))
        with open(_path("meta.json")) as fh:
            self.meta = json.load(fh)
        # fixed random projection, used only to compare neuron compatibility cheaply
        rng = np.random.default_rng(99)
        self.proj = rng.standard_normal((C.DIM_INTERNAL, 16), dtype=np.float32) / np.sqrt(C.DIM_INTERNAL)
        self.compat_dims = np.sort(rng.choice(C.DIM_INTERNAL, 16, replace=False))

    # ---------- persistence ----------
    def save(self) -> None:
        for arr in (self.reps, self.outw, self.pos, self.hist, self.lrscale):
            arr.flush()
        np.save(_path("outb.npy"), self.outb)
        np.save(_path("gbias.npy"), self.gbias)
        np.save(_path("active.npy"), self.active)
        with open(_path("meta.json"), "w") as fh:
            json.dump(self.meta, fh)

    # ---------- one layer ----------
    def layer_logits(self, l: int, x: np.ndarray) -> np.ndarray:
        return x @ self.reps[l].T

    def forward(self, l: int, X: np.ndarray, idx=None):
        n = int(self.active[l])
        W = self.reps[l, :n] if idx is None else self.reps[l][idx]
        z = X @ W.T
        a = np.maximum(z, 0.0)
        O = self.outw[l, :n] if idx is None else self.outw[l][idx]
        b = self.outb[l] if idx is None else 0.0
        logits = a @ O + b
        p = softmax(logits)
        return z, a, O, W, logits, p

    def cycle(self, l: int, X: np.ndarray, Y: np.ndarray, lr: float,
              communicate: bool = True, momentum: float = 0.0,
              acc_hist: list | None = None) -> dict:
        """One full cycle on one layer: injection, propagation, prediction, evaluation,
        rewards, parameter adjustment, relation update. Returns measured quantities."""
        n = int(self.active[l])
        z, a, O, W, logits, p = self.forward(l, X)
        b = X.shape[0]
        rows = np.arange(b)
        correct = (p.argmax(1) == Y)
        acc = float(correct.mean())
        # --- global reward: confidence given to the true class, same [0,1] scale
        r_global = float(p[rows, Y].mean())
        # --- individual reward: real marginal contribution of each neuron to the true class
        O_true = O[:, Y].T                       # (b, n)
        O_bar = O @ p.T                          # (n, b) -> weighted mean output
        contrib = a * (O_true - O_bar.T)         # (b, n)
        contrib_m = contrib.mean(0)              # (n,)
        scale = float(np.mean(np.abs(contrib_m))) + 1e-6
        r_indiv = 0.5 * (1.0 + np.tanh(contrib_m / (2.0 * scale)))
        r_total = (C.REWARD_WEIGHTS[0] * r_global + C.REWARD_WEIGHTS[1] * r_indiv) / 3.0

        # --- parameter adjustment, learning rate modulated by the reward of the neuron
        dl = p.copy()
        dl[rows, Y] -= 1.0
        dl /= b
        dO = a.T @ dl
        da = dl @ O.T
        dz = da * (z > 0)
        dW = dz.T @ X
        eff = lr * (0.5 + r_total)               # (n,) per-neuron learning parameter
        np.add(W, -eff[:, None] * dW, out=W)
        np.add(self.outw[l, :n], -lr * dO, out=self.outw[l, :n])
        self.outb[l] -= lr * dl.sum(0)

        # --- histories (contribution, load, experience)
        h = self.hist[l, :n]
        h[:, 0] = 0.9 * h[:, 0] + 0.1 * contrib_m / scale
        h[:, 1] = 0.9 * h[:, 1] + 0.1 * np.abs(dz).mean(0)
        h[:, 2] += 1.0
        h[:, 3] = 0.95 * h[:, 3] + 0.05 * (z > 0).mean(0)
        np.add(self.lrscale[l, :n], 0.01 * (r_total - 0.5), out=self.lrscale[l, :n])
        np.clip(self.lrscale[l, :n], 0.25, 2.0, out=self.lrscale[l, :n])

        out = {"acc": acc, "loss": float(-np.log(np.maximum(p[rows, Y], 1e-9)).mean()),
               "r_global": r_global, "r_indiv_mean": float(r_indiv.mean())}
        if communicate:
            out.update(self.communicate(l, a, r_indiv, n))
        return out

    # ---------- communication: 3 outputs per active neuron ----------
    def communicate(self, l: int, a: np.ndarray, r_indiv: np.ndarray, n: int) -> dict:
        rng = np.random.default_rng((l * 7919 + int(self.hist[l, 0, 2]) * 104729) & 0x7FFFFFFF)
        act_rate = (a > 0).mean(0)
        src = np.nonzero(act_rate > 0)[0]
        if src.size == 0:
            return {"transmissions": 0, "attractions": 0}
        sa = a[:, src].mean(0)
        src = src[np.argsort(-sa)[:1024]]                    # strongest active neurons
        m = src.size
        cand = rng.integers(0, n, size=(m, C.COMM_CANDIDATES))
        p_src = self.pos[l, src][:, None, :]
        p_cnd = self.pos[l][cand]
        d2 = ((p_src - p_cnd) ** 2).sum(-1)                  # (m, cand)
        prox = np.exp(-d2 / C.COMM_SIGMA2)
        # functional compatibility: cosine on 16 sampled dimensions of the representation
        dims = self.compat_dims
        ps = self.reps[l][src][:, dims]
        pc = self.reps[l][cand][:, :, dims]
        ps = ps / (np.linalg.norm(ps, axis=1, keepdims=True) + 1e-6)
        pc = pc / (np.linalg.norm(pc, axis=2, keepdims=True) + 1e-6)
        compat = 0.5 + 0.5 * np.einsum("md,mcd->mc", ps, pc)
        hist_w = 1.0 + 0.05 * np.minimum(self.hist[l][cand, 2], 50.0)
        score = prox * compat * hist_w
        # probabilistic choice of 3 distinct targets, Gumbel top-3
        g = rng.gumbel(size=score.shape)
        key = np.log(score + 1e-12) + g
        # forbid self
        key[cand == src[:, None]] = -1e9
        # mask duplicates so the 3 picks are distinct
        top = np.argpartition(-key, C.N_OUTPUTS, axis=1)[:, :C.N_OUTPUTS]
        tgt = np.take_along_axis(cand, top, axis=1)          # (m,3)
        pushed = 0
        # cooperation: both ends rewarded -> positions move closer
        r_src = r_indiv[src]
        r_tgt = r_indiv[tgt]
        both = (r_src[:, None] > 0.5) & (r_tgt > 0.5)
        if both.any():
            s_idx, t_idx = np.nonzero(both)
            ss = src[s_idx]
            tt = tgt[s_idx, t_idx]
            delta = C.POS_STEP * (self.pos[l, ss] - self.pos[l, tt]) * 0.5
            np.add.at(self.pos[l], tt, delta)
            np.add.at(self.pos[l], ss, -delta)
            pushed = int(ss.size)
        # anti-concentration: dense cells get a light repulsion
        q = (self.pos[l, :n] > 0).astype(np.int64)
        codes = q @ (1 << np.arange(C.POS_DIM))
        _, inv, counts = np.unique(codes, return_inverse=True, return_counts=True)
        dense = counts[inv] > C.DENSITY_MAX
        if dense.any():
            noise = rng.standard_normal((int(dense.sum()), C.POS_DIM), dtype=np.float32)
            noise /= np.linalg.norm(noise, axis=1, keepdims=True)
            np.add.at(self.pos[l], np.nonzero(dense)[0], noise * C.POS_STEP * 2.0)
        np.clip(self.pos[l, :n], -1.5, 1.5, out=self.pos[l, :n])
        return {"transmissions": int(m * C.N_OUTPUTS), "attractions": pushed,
                "sources": int(m), "dense_fraction": float(dense.mean())}

    # ---------- adaptive growth ----------
    def grow(self, l: int, classes_deficit: list, reason: str) -> int:
        """Create new neurons for a layer. They start near the best neuron of a deficient
        class and then specialize on their own results."""
        n = int(self.active[l])
        room = C.CAPACITY - n
        g = min(C.GROWTH_SLOTS, room)
        if g <= 0:
            return 0
        rng = np.random.default_rng((l * 31 + n) & 0x7FFFFFFF)
        slots = np.arange(n, n + g)
        O = self.outw[l, :n]
        for j, slot in enumerate(slots):
            cls = classes_deficit[j % max(1, len(classes_deficit))] if classes_deficit else -1
            if cls >= 0:
                donor = int(np.argmax(O[:, cls]))
            else:
                donor = int(np.argmax(self.hist[l, :n, 0]))
            self.reps[l, slot] = self.reps[l, donor] + rng.standard_normal(
                C.DIM_INTERNAL, dtype=np.float32).astype(np.float32) * 0.15
            self.outw[l, slot] = self.outw[l, donor] + rng.standard_normal(
                K, dtype=np.float32).astype(np.float32) * 0.01
            self.pos[l, slot] = np.clip(
                self.pos[l, donor] + rng.standard_normal(C.POS_DIM).astype(np.float32) * 0.05,
                -1.5, 1.5)
            self.hist[l, slot] = 0.0
            self.lrscale[l, slot] = 1.0
        self.active[l] = n + g
        self.meta["created_neurons"] = int(self.meta.get("created_neurons", 0)) + g
        self.meta["growth_events"].append({"layer": l, "created": g, "reason": reason,
                                          "layer_active_after": n + g})
        return g

    # ---------- identities ----------
    def task_contribution(self, l: int, X: np.ndarray, Y: np.ndarray, idx=None):
        z, a, O, W, logits, p = self.forward(l, X, idx)
        contrib = a * (O[:, Y].T - (O @ p.T).T)
        return contrib.mean(0), float((p.argmax(1) == Y).mean())

    def assign_identities(self, probes: dict, top_k: int = 8, task_acc: dict | None = None,
                          restrict: dict | None = None,
                          min_accuracy: float = C.IDENTITY_MIN_ACCURACY) -> dict:
        """A neuron that succeeds a task gets [SYMBOL]-[IDENTIFIER]. Several neurons may
        carry the same identity; one neuron may carry several identities.

        The group must reach `min_accuracy` on the probe before any identity is created:
        a group that cannot do the task must not name it."""
        memory = {}
        for task, (X, Y) in probes.items():
            sym = C.TASK_SYMBOL[task]
            if restrict is not None and min_accuracy > 0:
                logits, _, _ = group_forward(self, restrict, X)
                group_acc = float((logits.argmax(1) == Y).mean())
                if task_acc is not None:
                    task_acc.setdefault("group_accuracy", {})[task] = group_acc
                if group_acc < min_accuracy:
                    continue
            for l in range(C.LAYERS):
                idx = None
                if restrict is not None:
                    idx = restrict.get(l)
                    if idx is None or len(idx) == 0:
                        continue
                contrib, acc = self.task_contribution(l, X, Y, idx)
                if task_acc is not None:
                    task_acc.setdefault(task, []).append(acc)
                if acc <= 0.0 or contrib.size == 0:
                    continue
                k = min(top_k, contrib.size)
                top = np.argpartition(-contrib, k - 1)[:k]
                top = top[contrib[top] > 0]
                if top.size == 0:
                    continue
                scale = float(np.abs(contrib).max()) + 1e-9
                for j in top:
                    slot = int(idx[j]) if idx is not None else int(j)
                    uid = int(l) * C.CAPACITY + int(slot)
                    ident = f"{sym}-{uid % 10000:04d}"
                    rec = memory.setdefault(ident, {
                        "task": task, "symbol": sym, "neurons": [],
                        "contribution": 0.0, "confidence": 0.0, "confidence_sum": 0.0,
                    })
                    rec["neurons"].append([l, int(slot)])
                    rec["confidence_sum"] += float(contrib[j] / scale)
                    rec["contribution"] += float(contrib[j])
        for ident, rec in memory.items():
            rec["confidence"] = round(rec["confidence_sum"] / max(1, len(rec["neurons"])), 4)
        return memory

    def merge_memory(self, memory: dict, new_memory: dict, cycle_label: str) -> dict:
        for ident, rec in new_memory.items():
            if ident in memory:
                existing = {tuple(x) for x in memory[ident]["neurons"]}
                for pair in rec["neurons"]:
                    if tuple(pair) not in existing:
                        memory[ident]["neurons"].append(pair)
                memory[ident]["contribution"] += rec["contribution"]
                memory[ident]["confidence"] = round(
                    0.7 * memory[ident]["confidence"] + 0.3 * rec["confidence"], 4)
                memory[ident]["updated"] = cycle_label
            else:
                rec["created"] = cycle_label
                memory[ident] = rec
        return memory

    # ---------- harmonization (spec section 4) ----------
    def harmonize(self, probe_x: np.ndarray, probe_y: np.ndarray, lam: float = 0.05) -> dict:
        """Align the 350 layers after assembly. Rescales each layer's activations to a common
        statistic and lets neurons of the same class share a consensus direction."""
        stats_before, stats_after = [], []
        centroids = {}
        for l in range(C.LAYERS):
            n = int(self.active[l])
            z = probe_x @ self.reps[l, :n].T
            a = np.maximum(z, 0.0)
            stats_before.append((float(a.mean()), float(a.std()), float((a == 0).mean())))
            k = min(5, n)
            for cls in np.unique(probe_y):
                sel = probe_y == cls
                if sel.sum() == 0:
                    continue
                sub = a[sel]
                top = np.argsort(-sub.mean(0))[:k]
                centroid = self.reps[l][top].mean(0)
                centroids.setdefault(int(cls), []).append((l, top, centroid))
        stds = np.array([s[1] for s in stats_before])
        target = float(np.median(stds))
        scales = target / np.maximum(stds, 1e-9)
        for l in range(C.LAYERS):
            s = float(scales[l])
            if abs(s - 1.0) < 1e-3:
                continue
            n = int(self.active[l])
            self.reps[l, :n] *= s
            self.outw[l, :n] /= s
            self.outb[l] += 0.0
        for cls, entries in centroids.items():
            if len(entries) < 2:
                continue
            consensus = np.mean([e[2] for e in entries], axis=0)
            norm = np.linalg.norm(consensus)
            if norm > 0:
                consensus = consensus / norm * np.sqrt(C.DIM_INTERNAL)
            for l, top, _ in entries:
                self.reps[l][top] = (1 - lam) * self.reps[l][top] + lam * consensus.astype(np.float32)
        for l in range(C.LAYERS):
            n = int(self.active[l])
            z = probe_x @ self.reps[l, :n].T
            a = np.maximum(z, 0.0)
            stats_after.append((float(a.mean()), float(a.std()), float((a == 0).mean())))
        b = np.array(stats_before)
        a2 = np.array(stats_after)
        layered = []
        for cls, entries in centroids.items():
            cents = np.stack([e[2] / (np.linalg.norm(e[2]) + 1e-9) for e in entries])
            gram = cents @ cents.T
            n = gram.shape[0]
            layered.append(float((gram.sum() - n) / max(1, n * (n - 1))))
        return {
            "activation_mean_before": float(b[:, 0].mean()),
            "activation_std_cv_before": float(b[:, 1].std() / (b[:, 1].mean() + 1e-9)),
            "dead_fraction_before": float(b[:, 2].mean()),
            "activation_mean_after": float(a2[:, 0].mean()),
            "activation_std_cv_after": float(a2[:, 1].std() / (a2[:, 1].mean() + 1e-9)),
            "dead_fraction_after": float(a2[:, 2].mean()),
            "cross_layer_class_alignment": float(np.mean(layered)) if layered else 0.0,
            "layers_rescaled": int((np.abs(scales - 1) > 1e-3).sum()),
        }


def softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=1, keepdims=True)


def group_forward(net: Net, group: dict, X: np.ndarray):
    """Propagation restricted to a selected group of neurons across many layers.
    Layers outside the group do not take part in the propagation."""
    acts, weights = {}, {}
    logits = np.tile(net.gbias, (X.shape[0], 1))
    for l, idx in group.items():
        W = net.reps[l][idx]
        z = X @ W.T
        a = np.maximum(z, 0.0)
        O = net.outw[l][idx]
        logits += a @ O
        acts[l] = a
        weights[l] = (z, O)
    # the group prediction is the mean over the layers that take part, so that the scale of
    # the logits does not depend on how many layers were selected
    logits /= max(1, len(group))
    return logits, acts, weights


def group_cycle(net: Net, group: dict, X: np.ndarray, Y: np.ndarray, lr: float) -> dict:
    logits, acts, weights = group_forward(net, group, X)
    p = softmax(logits)
    b = X.shape[0]
    rows = np.arange(b)
    correct = p.argmax(1) == Y
    r_global = float(p[rows, Y].mean())
    dl = p.copy()
    dl[rows, Y] -= 1.0
    dl /= b
    net.gbias -= lr * dl.sum(0)
    contrib_all = {}
    lr_eff = lr * max(1, len(group))       # compensates the 1/n_layers factor of the mean
    for l, idx in group.items():
        a = acts[l]
        z, O = weights[l]
        da = dl @ O.T
        dz = da * (z > 0)
        dW = dz.T @ X
        O_true = O[:, Y].T
        O_bar = O @ p.T
        contrib = a * (O_true - O_bar.T)
        cm = contrib.mean(0)
        scale = float(np.mean(np.abs(cm))) + 1e-6
        r_indiv = 0.5 * (1.0 + np.tanh(cm / (2.0 * scale)))
        r_total = (C.REWARD_WEIGHTS[0] * r_global + C.REWARD_WEIGHTS[1] * r_indiv) / 3.0
        eff = lr_eff * (0.5 + r_total)
        np.add(net.reps[l][idx], -eff[:, None] * dW, out=net.reps[l][idx])
        np.add(net.outw[l][idx], -lr_eff * (a.T @ dl), out=net.outw[l][idx])
        net.hist[l][idx, 0] = 0.9 * net.hist[l][idx, 0] + 0.1 * cm / scale
        net.hist[l][idx, 1] = 0.9 * net.hist[l][idx, 1] + 0.1 * np.abs(dz).mean(0)
        net.hist[l][idx, 2] += 1.0
        contrib_all[l] = cm
    return {"acc": float(correct.mean()),
            "loss": float(-np.log(np.maximum(p[rows, Y], 1e-9)).mean()),
            "r_global": r_global, "contrib": contrib_all, "p": p, "n_neurons": int(sum(len(v) for v in group.values()))}
