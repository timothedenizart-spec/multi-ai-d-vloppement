"""Test de transfert: teacher exact 4/4 sur 200 segments, puis student sur les MEMES segments
tenus a l'ecart (le student n'apprend que sur d'autres segments)."""
import numpy as np
import torch
import torch.nn.functional as F
from pulse import data, model as M, train as T

SEG = 4


def make_segments(ids, n, seg=SEG, seed=0):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(ids) - seg - 1, size=n)
    return np.stack([ids[s:s + seg + 1] for s in starts])


@torch.no_grad()
def exact4(model, segs):
    model.eval()
    hit = 0
    x = torch.as_tensor(segs[:, :-1], dtype=torch.long)
    y = torch.as_tensor(segs[:, 1:], dtype=torch.long)
    logits, _ = model(x)
    pred = logits.argmax(-1)
    for i in range(len(segs)):
        if bool((pred[i] == y[i]).all()):
            hit += 1
    return hit, len(segs)


def kd_train(student, teacher, segs, steps, lr=0.2, seed=0):
    """Student learns the teacher's predictions on segments it sees; the 200 teacher segments are never shown."""
    opt = T.make_opt(student, lr)
    s = torch.as_tensor(segs[:, :-1], dtype=torch.long)
    with torch.no_grad():
        tlog, _ = teacher(s)
        tlab = tlog.argmax(-1)
    rng = np.random.default_rng(seed)

    def fn(i):
        idx = rng.integers(0, len(segs), size=32)
        return s[idx], tlab[idx]
    return T.train_steps(student, opt, fn, steps, lr)


if __name__ == "__main__":
    import sys
    d = data.build()
    train_segs = make_segments(d["train"], 400, seed=1)
    held = make_segments(d["test"], 200, seed=99)
    torch.manual_seed(0)
    teacher = M.Pulse(d["vocab"], d=48)
    opt = T.make_opt(teacher, 0.2)
    x = torch.as_tensor(train_segs[:, :-1], dtype=torch.long)
    y = torch.as_tensor(train_segs[:, 1:], dtype=torch.long)

    def fn(i):
        idx = np.random.default_rng(i).integers(0, len(x), size=32)
        return x[idx], y[idx]
    T.train_steps(teacher, opt, fn, 600, 0.2)
    print("teacher exact 4/4 on its 400 train segments:", exact4(teacher, train_segs))
    print("teacher exact 4/4 on 200 held-out segments:", exact4(teacher, held))
    for name, mk in [("base", lambda: M.Pulse(d["vocab"], d=48)),
                     ("fused", lambda: M.Pulse(d["vocab"], d=48, adapter=True, mem=True))]:
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            st = mk()
            kd_train(st, teacher, train_segs, 300, seed=seed)
            h, n = exact4(st, held)
            print(f"student {name} seed{seed}: exact 4/4 held = {h}/{n}", flush=True)
