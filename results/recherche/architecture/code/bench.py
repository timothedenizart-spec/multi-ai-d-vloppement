"""Micro-benchmark: cost of one train step per variant (fwd+bwd), single thread."""
import time
import torch
import torch.nn.functional as F

import architecture as A

torch.set_num_threads(1)
B, T = 64, 256
x = torch.randint(0, 256, (B, T))
y = torch.randint(0, 256, (B, T))


def bench(model, n=3):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    t0 = time.process_time()
    for _ in range(n):
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return (time.process_time() - t0) / n


if __name__ == "__main__":
    for chunk in (16, 32, 64):
        for inv in ("solve", "double"):
            m = A.DeltaModel(88, 2, 4, chunk=chunk, inv=inv)
            print(f"delta chunk={chunk} inv={inv}: {bench(m):.2f}s/step")
    for C in (8, 16, 32):
        A.SSMBlock.C = C
        m = A.SSMModel(92, 3)
        print(f"ssm C={C}: {bench(m):.2f}s/step")
