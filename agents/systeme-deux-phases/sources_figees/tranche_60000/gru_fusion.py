"""GRUPredictor fusionne bit-exact : un noeud autograd pour toute la boucle.

Le predicteur SG-JEPA fait une boucle Python sur les mots (W ~ 45-70) et, a
chaque pas, deux couches GRU sur des matrices (8 x 128).  PyTorch cree des
centaines de noeuds autograd par pas.  Ce module remplace la boucle par un
seul noeud autograd dont le forward et le backward appellent exactement les
memes operations ATen, dans le meme ordre et avec les memes accumulateurs que
le chemin d'origine :

    u = silu(prep(cat([cur, c, h], -1)))
    gi = linear(u, Wih, bih) ; gh = linear(h, Whh, bhh)
    r = sigmoid(gi_r + gh_r) ; z = sigmoid(gi_z + gh_z)
    n = tanh(gi_n + r * gh_n)
    h_new = n + z * (h - n)            # identique a nn.GRU sur un pas
    cur = cur + h_new                  # residu de ResGRULayer
    out_t = linear(cur, Wout, bout)    # une projection par pas

Le backward utilise les operations backward natives (tanh_backward,
sigmoid_backward, silu_backward) et les memes produits matriciels que
l'autograd de PyTorch, accumules dans l'ordre inverse des pas.  Aucun poids,
aucune formule ni aucun calendrier ne change : test_optimisations_systeme.py
verifie l'egalite au bit pres des sorties, des gradients, des poids et des
optimiseurs face au chemin d'origine.
"""
from __future__ import annotations

import types

import torch
import torch.nn.functional as F


class GRUPredictorFusion(torch.autograd.Function):
    """Forward + backward fusionnes du GRUPredictor a 2 couches (h_states=None)."""

    @staticmethod
    def forward(ctx, x, c_seq, *params):
        # params : (Wp0,bp0,Wih0,bih0,Whh0,bhh0, Wp1,bp1,Wih1,bih1,Whh1,bhh1, Wout,bout)
        (Wp0, bp0, Wih0, bih0, Whh0, bhh0,
         Wp1, bp1, Wih1, bih1, Whh1, bhh1,
         Wout, bout) = params
        layer_w = ((Wp0, bp0, Wih0, bih0, Whh0, bhh0),
                   (Wp1, bp1, Wih1, bih1, Whh1, bhh1))
        B, T, H = x.shape
        D_out = Wout.shape[0]
        ctx.H = H
        ctx.B = B
        ctx.T = T
        ctx.C = c_seq.shape[-1]

        h_states = [x.new_zeros(B, H), x.new_zeros(B, H)]
        outs = []
        saved_a = [[None] * T for _ in range(2)]
        saved_p = [[None] * T for _ in range(2)]
        saved_u = [[None] * T for _ in range(2)]
        saved_hp = [[None] * T for _ in range(2)]
        saved_r = [[None] * T for _ in range(2)]
        saved_z = [[None] * T for _ in range(2)]
        saved_n = [[None] * T for _ in range(2)]
        saved_ghn = [[None] * T for _ in range(2)]
        saved_cur_out = [[None] * T for _ in range(2)]

        for t in range(T):
            cur = x[:, t]
            ct = c_seq[:, t]
            for li in range(2):
                Wp, bp, Wih, bih, Whh, bhh = layer_w[li]
                hp = h_states[li]
                a = torch.cat([cur, ct, hp], dim=-1)
                p = F.linear(a, Wp, bp)
                u = F.silu(p)
                gi = F.linear(u, Wih, bih)
                gh = F.linear(hp, Whh, bhh)
                gir, giz, gin = gi.chunk(3, dim=-1)
                ghr, ghz, ghn = gh.chunk(3, dim=-1)
                r = torch.sigmoid(gir + ghr)
                z = torch.sigmoid(giz + ghz)
                n = torch.tanh(gin + r * ghn)
                h_new = n + z * (hp - n)
                cur = cur + h_new
                saved_a[li][t] = a
                saved_p[li][t] = p
                saved_u[li][t] = u
                saved_hp[li][t] = hp
                saved_r[li][t] = r
                saved_z[li][t] = z
                saved_n[li][t] = n
                saved_ghn[li][t] = ghn
                saved_cur_out[li][t] = cur
                h_states[li] = h_new
            outs.append(F.linear(cur, Wout, bout))
        out = torch.stack(outs, dim=1)

        # ne conserver que ce qui est utile au backward
        ctx.layer_w = layer_w
        ctx.Wout = Wout
        ctx.saved_a = saved_a
        ctx.saved_p = saved_p
        ctx.saved_u = saved_u
        ctx.saved_hp = saved_hp
        ctx.saved_r = saved_r
        ctx.saved_z = saved_z
        ctx.saved_n = saved_n
        ctx.saved_ghn = saved_ghn
        # cur en entree de out_proj a chaque pas = saved_cur_out[1][t]
        ctx.saved_cur_final = saved_cur_out[1]
        return out, h_states[0].unsqueeze(0), h_states[1].unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_out, grad_h0, grad_h1):
        Wout = ctx.Wout
        layer_w = (ctx.layer_w[0], ctx.layer_w[1])
        B, T, H = ctx.B, ctx.T, ctx.H
        grads = {}  # nom -> tenseur accumule dans l'ordre inverse des pas

        def accum(name, g):
            prev = grads.get(name)
            if prev is None:
                grads[name] = g
            else:
                prev.add_(g)

        grad_x = None
        grad_c = torch.empty(B, T, ctx.C, dtype=grad_out.dtype)
        grad_h_next = [torch.zeros(B, H, dtype=grad_out.dtype),
                       torch.zeros(B, H, dtype=grad_out.dtype)]
        if grad_h0 is not None:
            grad_h_next[0] = grad_h_next[0] + grad_h0[0]
        if grad_h1 is not None:
            grad_h_next[1] = grad_h_next[1] + grad_h1[0]

        for t in range(T - 1, -1, -1):
            gy = grad_out[:, t]
            cur_final = ctx.saved_cur_final[t]
            # out_proj par pas
            grad_cur = gy @ Wout
            accum("Wout", gy.t() @ cur_final)
            accum("bout", gy.sum(0))
            for li in (1, 0):
                Wp, bp, Wih, bih, Whh, bhh = layer_w[li]
                a = ctx.saved_a[li][t]
                p = ctx.saved_p[li][t]
                u = ctx.saved_u[li][t]
                hp = ctx.saved_hp[li][t]
                r = ctx.saved_r[li][t]
                z = ctx.saved_z[li][t]
                n = ctx.saved_n[li][t]
                ghn = ctx.saved_ghn[li][t]

                # cur_out = cur_in + h_new  (residu de ResGRULayer)
                grad_h_new = grad_cur + grad_h_next[li]
                # backward cellule GRU
                grad_hp_cell = grad_h_new * z
                grad_z = grad_h_new * (hp - n)
                grad_n = grad_h_new - grad_h_new * z
                grad_pre_n = torch.ops.aten.tanh_backward(grad_n, n)
                grad_r = grad_pre_n * ghn
                grad_ghn = grad_pre_n * r
                grad_sumr = torch.ops.aten.sigmoid_backward(grad_r, r)
                grad_sumz = torch.ops.aten.sigmoid_backward(grad_z, z)
                grad_gi = torch.cat([grad_sumr, grad_sumz, grad_pre_n], dim=-1)
                grad_gh = torch.cat([grad_sumr, grad_sumz, grad_ghn], dim=-1)
                grad_u = grad_gi @ Wih
                accum(f"Wih{li}", grad_gi.t() @ u)
                accum(f"bih{li}", grad_gi.sum(0))
                grad_hp = grad_hp_cell + grad_gh @ Whh
                accum(f"Whh{li}", grad_gh.t() @ hp)
                accum(f"bhh{li}", grad_gh.sum(0))
                # backward prep + silu
                grad_p = torch.ops.aten.silu_backward(grad_u, p)
                grad_a = grad_p @ Wp
                accum(f"Wp{li}", grad_p.t() @ a)
                accum(f"bp{li}", grad_p.sum(0))
                # gradient de cur : residu (grad_cur) + prep
                grad_cur = grad_cur + grad_a[:, :H]
                grad_ct = grad_a[:, H:H + grad_c.shape[-1]]
                grad_hp = grad_hp + grad_a[:, H + grad_c.shape[-1]:]
                if li == 1:
                    grad_c[:, t] = grad_ct
                else:
                    grad_c[:, t].add_(grad_ct)
                grad_h_next[li] = grad_hp
            if grad_x is None:
                grad_x = grad_out.new_empty(B, T, H)
            grad_x[:, t] = grad_cur

        # ordre des retours : x, c_seq, puis les 14 parametres dans l'ordre forward
        names = ["Wp0", "bp0", "Wih0", "bih0", "Whh0", "bhh0",
                 "Wp1", "bp1", "Wih1", "bih1", "Whh1", "bhh1",
                 "Wout", "bout"]
        return (grad_x, grad_c) + tuple(grads.get(n) for n in names)


def forward_fused(self, z_seq: torch.Tensor, c_seq: torch.Tensor, h_states=None):
    if h_states is not None:
        return self._forward_origine(z_seq, c_seq, h_states=h_states)
    x = self.in_proj(z_seq)
    L0, L1 = self.layers[0], self.layers[1]
    params = (
        L0.prep.weight, L0.prep.bias,
        L0.gru.weight_ih_l0, L0.gru.bias_ih_l0, L0.gru.weight_hh_l0, L0.gru.bias_hh_l0,
        L1.prep.weight, L1.prep.bias,
        L1.gru.weight_ih_l0, L1.gru.bias_ih_l0, L1.gru.weight_hh_l0, L1.gru.bias_hh_l0,
        self.out_proj.weight, self.out_proj.bias,
    )
    out, h0, h1 = GRUPredictorFusion.apply(x, c_seq, *params)
    return out, [h0, h1]


def activer_gru_predictor(model):
    """Remplace forward du GRUPredictor par le noeud fusionne ; retourne restore()."""
    gp = model.jepa_predictor
    if getattr(gp, "_fusion_active", False):
        return lambda: None
    orig = gp.forward
    gp._forward_origine = orig
    gp.forward = types.MethodType(forward_fused, gp)
    gp._fusion_active = True

    def restaurer():
        if getattr(gp, "_fusion_active", False):
            gp.forward = orig
            gp._fusion_active = False

    return restaurer
