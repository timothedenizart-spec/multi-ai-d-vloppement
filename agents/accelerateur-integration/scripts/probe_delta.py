"""Sonde rapide : formes DeltaNet bit-exactes avec DeltaLoop."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
AGENT = HERE.parents[2]
EXEC = AGENT / "accelerateur-exec"
sys.path.insert(0, str(EXEC / "src"))
sys.path.insert(0, str(AGENT / "etape10-exec" / "vendor" / "socle_e1"))

import accelerateur as acc  # noqa: E402
from pulse.memory import DeltaNetMemory  # noqa: E402


def check(b, L, d, heads, shift, seed=0):
    torch.manual_seed(seed)
    m_ref = DeltaNetMemory(d_model=d, n_heads=heads, key_shift=shift)
    m_acc = DeltaNetMemory(d_model=d, n_heads=heads, key_shift=shift)
    m_acc.load_state_dict(m_ref.state_dict())
    m_acc.forward = types.MethodType(acc.delta_forward_accel, m_acc)
    g = torch.Generator().manual_seed(seed + 1)
    x0 = torch.randn(b, L, d, generator=g)
    grad = torch.randn(b, L, d, generator=g)
    xr = x0.clone().requires_grad_(True)
    xa = x0.clone().requires_grad_(True)
    out_r = m_ref(xr)["out"]
    out_a = m_acc(xa)["out"]
    out_r.backward(grad)
    out_a.backward(grad)
    ok_out = bool(torch.equal(out_r, out_a))
    ok_gx = bool(torch.equal(xr.grad, xa.grad))
    ok_par = all(torch.equal(a.grad, b_.grad)
                 for a, b_ in zip(m_ref.parameters(), m_acc.parameters()))
    return ok_out, ok_gx, ok_par


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for d, heads in ((48, 2), (64, 4), (96, 4), (16, 1)):
        for b in (1, 2, 3, 4, 7, 8, 16, 32, 33):
            res = check(b, 7, d, heads, 1)
            rows.append((b, d, heads, res))
            print(b, d, heads, res)
    print("ALL", all(all(r[3]) for r in rows))
