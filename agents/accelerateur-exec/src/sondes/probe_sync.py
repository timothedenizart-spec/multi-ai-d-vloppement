"""Sonde : SynchronizationState (premier tick) avec Function autograd dediee."""
import sys, os, time, types, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'etape10-exec', 'vendor', 'socle_e1'))
from pulse.langue import LangueConfig, build_model


class SyncLoop(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, raw_decay):
        d = z.shape[-1]
        outer = z.unsqueeze(-1) * z.unsqueeze(-2)
        trace = outer.diagonal(dim1=-2, dim2=-1).sum(-1) / d
        denom = trace.unsqueeze(-1).unsqueeze(-1) + 1e-6
        state = outer / denom
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(z, denom, state)
        return state

    @staticmethod
    def backward(ctx, grad_state):
        z, denom, state = ctx.saved_tensors
        d = z.shape[-1]
        go = grad_state
        g_outer = go / denom
        t = state / denom
        t.neg_()
        t.mul_(go)
        g_denom = t.sum(dim=(-2, -1), keepdim=True)
        g_trace = g_denom.squeeze(-1).squeeze(-1) / d
        diag = torch.diag_embed(g_trace.unsqueeze(-1).expand(g_trace.shape[0], g_trace.shape[1], d))
        g_outer.add_(diag)
        gz1 = (g_outer * z.unsqueeze(-2)).sum(dim=-1)
        gz2 = (g_outer * z.unsqueeze(-1)).sum(dim=-2)
        gz = gz1 + gz2
        return gz, None


def sync_forward_fast(self, z, previous=None):
    if previous is not None:
        # fallback identique a l'original (ticks > 1)
        d = z.shape[-1]
        outer = z.unsqueeze(-1) * z.unsqueeze(-2)
        rho = self.decay().to(z.dtype)
        state = rho * previous + (1.0 - rho) * outer
        trace = state.diagonal(dim1=-2, dim2=-1).sum(-1) / d
        state = state / (trace.unsqueeze(-1).unsqueeze(-1) + 1e-6)
        return state, self.decay()
    state = SyncLoop.apply(z, self.raw_decay)
    return state, self.decay()


if __name__ == "__main__":
    torch.set_num_threads(1)
    from pulse.ctm import SynchronizationState
    b, L, d = 8, 128, 48
    payload = torch.load(os.path.join(os.path.dirname(__file__), '..', '..', 'etape10-exec', 'work', 'base', 'base_s0.pt'), map_location='cpu', weights_only=False)
    mod = SynchronizationState()
    mod.load_state_dict({'raw_decay': payload['model']['ctm.sync.raw_decay']})
    z0 = torch.randn(b, L, d, generator=torch.Generator().manual_seed(0))
    go = torch.randn(b, L, d, d, generator=torch.Generator().manual_seed(1))

    def run(fast):
        mod.zero_grad(set_to_none=True)
        z = z0.clone().requires_grad_(True)
        if fast:
            st, rho = sync_forward_fast(mod, z)
        else:
            st, rho = mod(z)
        st.backward(go)
        return st.detach(), z.grad.detach(), rho.detach()

    a = run(False)
    b_ = run(True)
    print("state eq", torch.equal(a[0], b_[0]), "gz eq", torch.equal(a[1], b_[1]),
          "rho eq", torch.equal(a[2], b_[2]))

    def bench(fast, reps=3):
        ts = []
        for _ in range(reps):
            mod.zero_grad(set_to_none=True)
            z = z0.clone().requires_grad_(True)
            t0 = time.perf_counter()
            st, rho = sync_forward_fast(mod, z) if fast else mod(z)
            t1 = time.perf_counter()
            st.backward(go)
            t2 = time.perf_counter()
            ts.append((t1 - t0, t2 - t1))
        return round(sum(x for x, _ in ts) / reps * 1000, 1), round(sum(y for _, y in ts) / reps * 1000, 1)

    print("ref  fwd/bwd ms", bench(False))
    print("fast fwd/bwd ms", bench(True))
    print("ref  fwd/bwd ms", bench(False))
    print("fast fwd/bwd ms", bench(True))
