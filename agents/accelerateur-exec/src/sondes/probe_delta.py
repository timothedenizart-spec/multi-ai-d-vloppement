"""Sonde : DeltaNet memoire avec Function autograd dediee (teste l'egalite bit a bit)."""
import sys, os, time, hashlib, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'etape10-exec', 'vendor', 'socle_e1'))
from pulse.langue import LangueConfig, build_model


class DeltaLoop(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, alpha, beta):
        b, L, h, dh = q.shape
        d = h * dh
        state = q.new_zeros(b, h, dh, dh)
        outputs = q.new_empty(b, L, d)
        states = q.new_empty(L, b, h, dh, dh)
        deltas = q.new_empty(b, L, h, dh)
        resids = q.new_empty(b, L, h, dh)
        for t in range(L):
            k_t = k[:, t]
            q_t = q[:, t]
            v_t = v[:, t]
            v_pred = torch.matmul(state, k_t.unsqueeze(-1)).squeeze(-1)
            resid = v_t - v_pred
            delta = resid * beta[:, t]
            state.mul_(alpha[:, t]).add_(delta.unsqueeze(-1) * k_t.unsqueeze(-2))
            outputs[:, t] = torch.matmul(state, q_t.unsqueeze(-1)).squeeze(-1).reshape(b, d)
            states[t] = state
            deltas[:, t] = delta
            resids[:, t] = resid
        ctx.save_for_backward(q, k, alpha, beta, states, deltas, resids)
        ctx.shape = (b, L, h, dh)
        return outputs

    @staticmethod
    def backward(ctx, grad_out):
        q, k, alpha, beta, states, deltas, resids = ctx.saved_tensors
        b, L, h, dh = ctx.shape
        BH = b * h
        go = grad_out.reshape(b, L, h, dh)
        dq = q.new_empty(b, L, h, dh)
        dk = q.new_empty(b, L, h, dh)
        dv = q.new_empty(b, L, h, dh)
        dalpha = q.new_empty(b, L, h, 1, 1)
        dbeta = q.new_empty(b, L, h, 1)
        zero_state = q.new_zeros(b, h, dh, dh)
        dS = go[:, L - 1].unsqueeze(-1) * q[:, L - 1].unsqueeze(-2)
        for t in range(L - 1, -1, -1):
            k_t = k[:, t]
            do_t = go[:, t]
            S_t = states[t]
            S_prev = states[t - 1] if t else zero_state
            if t != L - 1:
                dS.add_(do_t.unsqueeze(-1) * q[:, t].unsqueeze(-2))
            dq[:, t] = torch.matmul(
                S_t.reshape(BH, dh, dh).transpose(1, 2),
                do_t.reshape(BH, dh, 1)).reshape(b, h, dh)
            dalpha[:, t] = (dS * S_prev).sum(dim=(-2, -1), keepdim=True)
            dDelta = (dS * k_t.unsqueeze(-2)).sum(dim=-1)
            dk_outer = (dS * deltas[:, t].unsqueeze(-1)).sum(dim=-2)
            dbeta[:, t] = (dDelta * resids[:, t]).sum(dim=-1, keepdim=True)
            dres = dDelta * beta[:, t]
            dv[:, t] = dres
            dpred = -dres
            dk_pred = torch.matmul(
                S_prev.reshape(BH, dh, dh).transpose(1, 2),
                dpred.reshape(BH, dh, 1)).reshape(b, h, dh)
            dk[:, t] = dk_outer + dk_pred
            dS.mul_(alpha[:, t]).add_(dpred.unsqueeze(-1) * k_t.unsqueeze(-2))
        return dq, dk, dv, dalpha, dbeta


def delta_fast(self, x, return_state=False):
    from pulse.memory import _causal_shift
    b, length, d = x.shape
    heads, dh = self.n_heads, self.d_head
    keys_src = _causal_shift(x, self.key_shift)
    q = F.normalize(self.q_proj(x).view(b, length, heads, dh), dim=-1)
    k = F.normalize(self.k_proj(keys_src).view(b, length, heads, dh), dim=-1)
    v = self.v_proj(x).view(b, length, heads, dh)
    alpha = torch.sigmoid(self.alpha_gate(x)).view(b, length, heads, 1, 1)
    beta = torch.sigmoid(self.beta_gate(x)).view(b, length, heads, 1)
    out_stack = DeltaLoop.apply(q, k, v, alpha, beta)
    out = self.out_proj(out_stack)
    return {"out": out}


if __name__ == "__main__":
    torch.set_num_threads(1)
    cfg = LangueConfig(d_model=48, n_heads=2, n_subspaces=2, tie_output=True,
                       adapter_hidden=4842, vocab_size=1024, tokenizer="bpe1024_oov",
                       seq_len=128, batch_size=8, lr=3e-3, weight_decay=0.01,
                       grad_clip=1.0, seed=0, max_steps=2800, max_seconds=1e9,
                       eval_every=500, checkpoint_every=500, val_seq_len=128, val_batches=64)
    m = build_model(cfg)
    m.load_state_dict(torch.load(os.path.join(os.path.dirname(__file__), '..', '..', 'etape10-exec', 'work', 'base', 'base_s0.pt'), map_location='cpu', weights_only=False)['model'])
    mod = m.memory.delta
    x0 = torch.randn(8, 128, 48, generator=torch.Generator().manual_seed(1))
    g0 = torch.randn(8, 128, 48, generator=torch.Generator().manual_seed(3))

    def run(use_fast):
        mod.zero_grad(set_to_none=True)
        x = x0.detach().clone().requires_grad_(True)
        o = delta_fast(mod, x)["out"] if use_fast else mod(x)["out"]
        o.backward(g0)
        grads = {name: p.grad.detach().clone() for name, p in mod.named_parameters() if p.grad is not None}
        return o.detach(), x.grad.detach(), grads

    o1, gx1, p1 = run(False)
    o2, gx2, p2 = run(True)
    print("out equal:", torch.equal(o1, o2), "gx equal:", torch.equal(gx1, gx2))
    print("params equal:", all(torch.equal(p1[n], p2[n]) for n in p1))
    for name in p1:
        if not torch.equal(p1[name], p2[name]):
            print("DIFF", name, float((p1[name] - p2[name]).abs().max()))

    def bench(use_fast, reps=4):
        ts = []
        for _ in range(reps):
            mod.zero_grad(set_to_none=True)
            x = x0.detach().clone().requires_grad_(True)
            t0 = time.perf_counter()
            o = delta_fast(mod, x)["out"] if use_fast else mod(x)["out"]
            t1 = time.perf_counter()
            o.backward(g0)
            t2 = time.perf_counter()
            ts.append((t1 - t0, t2 - t1))
        return round(sum(a for a, _ in ts) / reps * 1000, 1), round(sum(b for _, b in ts) / reps * 1000, 1)

    print("ref fwd/bwd ms", bench(False))
    print("fast fwd/bwd ms", bench(True))
    print("ref fwd/bwd ms", bench(False))
    print("fast fwd/bwd ms", bench(True))
