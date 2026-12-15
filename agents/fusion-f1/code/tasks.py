"""8 tasks over one shared token vocabulary: text (A) + 7 synthetic tasks.
Every example is a token sequence; the answer part is scored by teacher forcing."""
import numpy as np
from dataclasses import dataclass

TASK_NAMES = ["A_langue", "B_rappel", "C_comptage", "D_copie", "E_inverse", "F_parite",
              "G_modadd", "H_majorite"]


@dataclass
class Batch:
    x: np.ndarray        # [B, T] int64
    y: np.ndarray        # [B, T] int64, -100 where not scored
    label: np.ndarray    # [B] int64


class SynthVocab:
    """Symbols appended after the BPE vocabulary."""
    def __init__(self, base_vocab):
        self.base = base_vocab
        self.off = base_vocab
        self.n = 0
        self.sym = {}

    def get(self, name):
        if name not in self.sym:
            self.sym[name] = self.off + self.n
            self.n += 1
        return self.sym[name]

    def total(self):
        return self.off + self.n


class TaskSuite:
    def __init__(self, base_vocab, seed=0):
        self.v = SynthVocab(base_vocab)
        self.rng = np.random.default_rng(seed)
        self.tags = {n: self.v.get("TAG_" + n) for n in TASK_NAMES[1:]}
        self.keys = [self.v.get(f"K{i}") for i in range(16)]
        self.vals = [self.v.get(f"V{i}") for i in range(16)]
        self.dig = [self.v.get(f"D{i}") for i in range(10)]
        self.bit = [self.v.get(f"B{i}") for i in range(2)]
        self.q = self.v.get("QUERY")
        self.t = {n: self.v.get("TAG_" + n) for n in TASK_NAMES[1:]}

    # each generator returns (prompt_ids, answer_ids)
    def gen(self, name, rng):
        if name == "B_rappel":
            ks = rng.choice(16, 2, replace=False)
            vs = rng.choice(16, 2, replace=False)
            i = int(rng.integers(0, 2))
            p = [self.t[name]]
            for a, b in zip(ks, vs):
                p += [self.keys[a], self.vals[b]]
            p += [self.q, self.keys[ks[i]]]
            return p, [self.vals[vs[i]]]
        if name == "C_comptage":
            d = int(rng.integers(0, 10))
            seq = list(rng.integers(0, 10, 4))
            return [self.t[name]] + [self.dig[x] for x in seq] + [self.q, self.dig[d]], [self.dig[seq.count(d) % 10]]
        if name in ("D_copie", "E_inverse"):
            seq = list(rng.choice(8, 4, replace=False))
            ans = seq if name == "D_copie" else seq[::-1]
            return [self.t[name]] + [self.keys[x] for x in seq], [self.keys[x] for x in ans]
        if name == "F_parite":
            bits = list(rng.integers(0, 2, 4))
            return [self.t[name]] + [self.bit[x] for x in bits], [self.bit[sum(bits) % 2]]
        if name == "G_modadd":
            seq = list(rng.choice(8, 4, replace=False))
            i = int(rng.integers(0, 4))
            return [self.t[name]] + [self.keys[x] for x in seq] + [self.q, self.dig[i]], [self.keys[seq[i]]]
        if name == "H_majorite":
            seq = list(rng.choice(16, 3, replace=False))
            maj = seq[0]
            seq = [maj, maj, maj] + [int(rng.choice(16)) for _ in range(2)]
            rng.shuffle(seq)
            return [self.t[name]] + [self.keys[x] for x in seq], [self.keys[maj]]
        raise ValueError(name)

    def batch(self, name, bs, rng, pad=0, ypad=-100):
        xs, ys = [], []
        for _ in range(bs):
            p, a = self.gen(name, rng)
            seq = p + a
            x = seq[:-1]
            y = [ypad] * (len(p) - 1) + a
            xs.append(x)
            ys.append(y)
        T = max(len(x) for x in xs)
        X = np.full((bs, T), pad, dtype=np.int64)
        Y = np.full((bs, T), ypad, dtype=np.int64)
        for i, (x, y) in enumerate(zip(xs, ys)):
            X[i, :len(x)] = x
            Y[i, :len(y)] = y
        return X, Y
