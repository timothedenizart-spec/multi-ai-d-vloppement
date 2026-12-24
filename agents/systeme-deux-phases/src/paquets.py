"""Levier ``paquets`` : boucles recurrentes executees par paquet de pas.

Profil mesure (lot 8 x 128, 1 thread) : environ 17 % du pas part dans le
surcout Python/dispatch des deux noeuds autograd fusionnes (DeltaLoop et
GRUPredictorFusion).  Chaque pas de temps y fait plusieurs dizaines d'appels
ATen minuscules ; le cout dominant n'est pas le calcul mais la boucle Python
qui les enchaine (tranches ``[:, t]``, copies, allocations, recherches dans un
dictionnaire).

Le levre ``paquets`` traite le paquet de pas d'un seul tenant :

  - les vues par pas sont decoupees une seule fois par ``torch.unbind`` (un
    appel C++ pour L pas) au lieu d'une tranche ATen par pas et par tenseur ;
  - les sorties et les tampons intermediaires sont prealloues et ecrits via
    leurs vues (plus de select/copy redondants) ;
  - les accumulateurs de gradient du GRUPredictor sont des variables locales
    au lieu d'un dictionnaire avec cles formatees a chaque pas.

Aucune operation mathematique ne change : memes operateurs ATen, memes
operandes, meme ordre d'accumulation.  L'egalite au bit pres (sorties,
gradients, poids, optimiseurs, pertes) est verifiee contre le chemin
d'origine par test_optimisations_paquets.py.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# DeltaNet : DeltaLoop par paquet de pas
# --------------------------------------------------------------------------- #
class DeltaLoopPaquet(torch.autograd.Function):
    """DeltaLoop bit-exact avec vues par pas pre-decoupees et sorties preallouees."""

    @staticmethod
    def forward(ctx, q, k, v, alpha, beta):
        b, L, h, dh = q.shape
        d = h * dh
        need = ctx.needs_input_grad[0]
        state = q.new_zeros(b, h, dh, dh)
        outputs = q.new_empty(b, L, d)
        out_views = torch.unbind(outputs, dim=1)
        tmp = q.new_empty(b, h, dh, dh)

        k_cols = torch.unbind(k.unsqueeze(-1), dim=1)
        k_rows = torch.unbind(k.unsqueeze(-2), dim=1)
        q_cols = torch.unbind(q.unsqueeze(-1), dim=1)
        v_ts = torch.unbind(v, dim=1)
        alphas = torch.unbind(alpha, dim=1)
        betas = torch.unbind(beta, dim=1)

        if need:
            states = q.new_empty(L, b, h, dh, dh)
            state_views = torch.unbind(states, dim=0)
            deltas = q.new_empty(b, L, h, dh)
            delta_views = torch.unbind(deltas, dim=1)
            resids = q.new_empty(b, L, h, dh)
            resid_views = torch.unbind(resids, dim=1)

        matmul = torch.matmul
        mul = torch.mul
        for t in range(L):
            v_pred = matmul(state, k_cols[t]).squeeze(-1)
            resid = v_ts[t] - v_pred
            delta = resid * betas[t]
            mul(delta.unsqueeze(-1), k_rows[t], out=tmp)
            state.mul_(alphas[t]).add_(tmp)
            out_views[t].copy_(matmul(state, q_cols[t]).squeeze(-1).reshape(b, d))
            if need:
                state_views[t].copy_(state)
                delta_views[t].copy_(delta)
                resid_views[t].copy_(resid)
        if need:
            ctx.save_for_backward(q, k, alpha, beta, states, deltas, resids)
            ctx.shape = (b, L, h, dh)
        return outputs

    @staticmethod
    def backward(ctx, grad_out):
        q, k, alpha, beta, states, deltas, resids = ctx.saved_tensors
        b, L, h, dh = ctx.shape
        BH = b * h
        d = h * dh
        go = grad_out.reshape(b, L, h, dh)
        dq = q.new_empty(b, L, h, dh)
        dk = q.new_empty(b, L, h, dh)
        dv = q.new_empty(b, L, h, dh)
        dalpha = q.new_empty(b, L, h, 1, 1)
        dbeta = q.new_empty(b, L, h, 1)
        zero_state = q.new_zeros(b, h, dh, dh)
        tmp = q.new_empty(b, h, dh, dh)
        tmp_mv = q.new_empty(BH, dh, 1)
        tmp_vec = q.new_empty(b, h, dh)
        dDelta = q.new_empty(b, h, dh)
        dk_outer = q.new_empty(b, h, dh)
        dres = q.new_empty(b, h, dh)
        dpred = q.new_empty(b, h, dh)

        mul = torch.mul
        sum_ = torch.sum
        bmm = torch.bmm
        neg = torch.neg

        # Vues par pas decoupees une fois.
        states_t = torch.unbind(states, dim=0)
        states_bh_t = torch.unbind(
            states.reshape(L, BH, dh, dh).transpose(2, 3), dim=0)
        zero_t = zero_state.reshape(BH, dh, dh).transpose(1, 2)
        go_ts = torch.unbind(go, dim=1)
        go_col_ts = torch.unbind(go.unsqueeze(-1), dim=1)
        go_bh3 = torch.unbind(
            go.unsqueeze(-1).permute(1, 0, 2, 3, 4).reshape(L, BH, dh, 1), dim=0)
        q_row_ts = torch.unbind(q.unsqueeze(-2), dim=1)
        k_row_ts = torch.unbind(k.unsqueeze(-2), dim=1)
        alphas = torch.unbind(alpha, dim=1)
        betas = torch.unbind(beta, dim=1)
        deltas_ts = torch.unbind(deltas, dim=1)
        deltas_col_ts = torch.unbind(deltas.unsqueeze(-1), dim=1)
        resids_ts = torch.unbind(resids, dim=1)
        dq_ts = torch.unbind(dq, dim=1)
        dk_ts = torch.unbind(dk, dim=1)
        dv_ts = torch.unbind(dv, dim=1)
        dalpha_ts = torch.unbind(dalpha, dim=1)
        dbeta_ts = torch.unbind(dbeta, dim=1)
        tmp_mv_3d = tmp_mv.view(BH, dh, 1)
        tmp_mv_4d = tmp_mv.view(b, h, dh)
        dpred_3d = dpred.view(BH, dh, 1)
        dpred_col = dpred.unsqueeze(-1)

        dS = go_col_ts[L - 1] * q_row_ts[L - 1]
        for t in range(L - 1, -1, -1):
            S_t = states_t[t]
            S_prev = states_t[t - 1] if t else zero_state
            if t != L - 1:
                mul(go_col_ts[t], q_row_ts[t], out=tmp)
                dS.add_(tmp)
            bmm(states_bh_t[t], go_bh3[t], out=tmp_mv_3d)
            dq_ts[t].copy_(tmp_mv_4d)
            mul(dS, S_prev, out=tmp)
            sum_(tmp, dim=(-2, -1), keepdim=True, out=dalpha_ts[t])
            mul(dS, k_row_ts[t], out=tmp)
            sum_(tmp, dim=-1, out=dDelta)
            mul(dS, deltas_col_ts[t], out=tmp)
            sum_(tmp, dim=-2, out=dk_outer)
            mul(dDelta, resids_ts[t], out=tmp_vec)
            sum_(tmp_vec, dim=-1, keepdim=True, out=dbeta_ts[t])
            mul(dDelta, betas[t], out=dres)
            dv_ts[t].copy_(dres)
            neg(dres, out=dpred)
            bmm(states_bh_t[t - 1] if t else zero_t, dpred_3d, out=tmp_mv_3d)
            dk_ts[t].copy_(dk_outer)
            dk_ts[t].add_(tmp_mv_4d)
            mul(dpred_col, k_row_ts[t], out=tmp)
            dS.mul_(alphas[t]).add_(tmp)
        return dq, dk, dv, dalpha, dbeta


# --------------------------------------------------------------------------- #
# GRUPredictor : GRUPredictorFusion par paquet de pas
# --------------------------------------------------------------------------- #
class GRUPredictorPaquet(torch.autograd.Function):
    """GRUPredictorFusion bit-exact, boucle Python allegee (locaux, vues uniques)."""

    @staticmethod
    def forward(ctx, x, c_seq, *params):
        (Wp0, bp0, Wih0, bih0, Whh0, bhh0,
         Wp1, bp1, Wih1, bih1, Whh1, bhh1,
         Wout, bout) = params
        layer_w = ((Wp0, bp0, Wih0, bih0, Whh0, bhh0),
                   (Wp1, bp1, Wih1, bih1, Whh1, bhh1))
        B, T, H = x.shape
        ctx.H = H
        ctx.B = B
        ctx.T = T
        ctx.C = c_seq.shape[-1]

        linear = F.linear
        silu = F.silu
        sigmoid = torch.sigmoid
        tanh = torch.tanh
        cat = torch.cat

        h_states = [x.new_zeros(B, H), x.new_zeros(B, H)]
        outs = [None] * T

        sa0, sa1 = [None] * T, [None] * T
        sp0, sp1 = [None] * T, [None] * T
        su0, su1 = [None] * T, [None] * T
        sh0, sh1 = [None] * T, [None] * T
        sr0, sr1 = [None] * T, [None] * T
        sz0, sz1 = [None] * T, [None] * T
        sn0, sn1 = [None] * T, [None] * T
        sg0, sg1 = [None] * T, [None] * T
        sc1 = [None] * T
        sa = (sa0, sa1)
        sp = (sp0, sp1)
        su = (su0, su1)
        sh = (sh0, sh1)
        sr = (sr0, sr1)
        sz = (sz0, sz1)
        sn = (sn0, sn1)
        sg = (sg0, sg1)

        x_ts = torch.unbind(x, dim=1)
        c_ts = torch.unbind(c_seq, dim=1)
        for t in range(T):
            cur = x_ts[t]
            ct = c_ts[t]
            for li in (0, 1):
                Wp, bp, Wih, bih, Whh, bhh = layer_w[li]
                hp = h_states[li]
                a = cat((cur, ct, hp), dim=-1)
                p = linear(a, Wp, bp)
                u = silu(p)
                gi = linear(u, Wih, bih)
                gh = linear(hp, Whh, bhh)
                gir, giz, gin = gi.chunk(3, dim=-1)
                ghr, ghz, ghn = gh.chunk(3, dim=-1)
                r = sigmoid(gir + ghr)
                z = sigmoid(giz + ghz)
                n = tanh(gin + r * ghn)
                h_new = n + z * (hp - n)
                cur = cur + h_new
                sa[li][t] = a
                sp[li][t] = p
                su[li][t] = u
                sh[li][t] = hp
                sr[li][t] = r
                sz[li][t] = z
                sn[li][t] = n
                sg[li][t] = ghn
                if li == 1:
                    sc1[t] = cur
                h_states[li] = h_new
            outs[t] = linear(cur, Wout, bout)
        out = torch.stack(outs, dim=1)

        ctx.layer_w = layer_w
        ctx.Wout = Wout
        ctx.saved_a = sa
        ctx.saved_p = sp
        ctx.saved_u = su
        ctx.saved_hp = sh
        ctx.saved_r = sr
        ctx.saved_z = sz
        ctx.saved_n = sn
        ctx.saved_ghn = sg
        ctx.saved_cur_final = sc1
        return out, h_states[0].unsqueeze(0), h_states[1].unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_out, grad_h0, grad_h1):
        Wout = ctx.Wout
        layer_w = ctx.layer_w
        B, T, H = ctx.B, ctx.T, ctx.H
        C = ctx.C

        tanh_bw = torch.ops.aten.tanh_backward
        sigmoid_bw = torch.ops.aten.sigmoid_backward
        cat = torch.cat

        gWp = [None, None]
        gbp = [None, None]
        gWih = [None, None]
        gbih = [None, None]
        gWhh = [None, None]
        gbhh = [None, None]
        gWout = None
        gbout = None

        grad_x = grad_out.new_empty(B, T, H)
        gx_ts = torch.unbind(grad_x, dim=1)
        grad_c = torch.empty(B, T, C, dtype=grad_out.dtype)
        gc_ts = torch.unbind(grad_c, dim=1)
        gy_ts = torch.unbind(grad_out, dim=1)

        grad_h_next = [torch.zeros(B, H, dtype=grad_out.dtype),
                       torch.zeros(B, H, dtype=grad_out.dtype)]
        if grad_h0 is not None:
            grad_h_next[0] = grad_h_next[0] + grad_h0[0]
        if grad_h1 is not None:
            grad_h_next[1] = grad_h_next[1] + grad_h1[0]

        saved_a = ctx.saved_a
        saved_p = ctx.saved_p
        saved_u = ctx.saved_u
        saved_hp = ctx.saved_hp
        saved_r = ctx.saved_r
        saved_z = ctx.saved_z
        saved_n = ctx.saved_n
        saved_ghn = ctx.saved_ghn
        saved_cur_final = ctx.saved_cur_final

        for t in range(T - 1, -1, -1):
            gy = gy_ts[t]
            cur_final = saved_cur_final[t]
            grad_cur = gy @ Wout
            g = gy.t() @ cur_final
            if gWout is None:
                gWout = g
            else:
                gWout.add_(g)
            g = gy.sum(0)
            if gbout is None:
                gbout = g
            else:
                gbout.add_(g)
            for li in (1, 0):
                Wp, bp, Wih, bih, Whh, bhh = layer_w[li]
                a = saved_a[li][t]
                p = saved_p[li][t]
                u = saved_u[li][t]
                hp = saved_hp[li][t]
                r = saved_r[li][t]
                z = saved_z[li][t]
                n = saved_n[li][t]
                ghn = saved_ghn[li][t]

                grad_h_new = grad_cur + grad_h_next[li]
                grad_hz = grad_h_new * z
                grad_hp_cell = grad_hz
                grad_z = grad_h_new * (hp - n)
                grad_n = grad_h_new - grad_hz
                grad_pre_n = tanh_bw(grad_n, n)
                grad_r = grad_pre_n * ghn
                grad_ghn = grad_pre_n * r
                grad_sumr = sigmoid_bw(grad_r, r)
                grad_sumz = sigmoid_bw(grad_z, z)
                grad_gi = cat((grad_sumr, grad_sumz, grad_pre_n), dim=-1)
                grad_gh = cat((grad_sumr, grad_sumz, grad_ghn), dim=-1)
                grad_u = grad_gi @ Wih
                g = grad_gi.t() @ u
                if gWih[li] is None:
                    gWih[li] = g
                else:
                    gWih[li].add_(g)
                g = grad_gi.sum(0)
                if gbih[li] is None:
                    gbih[li] = g
                else:
                    gbih[li].add_(g)
                grad_hp = grad_hp_cell + grad_gh @ Whh
                g = grad_gh.t() @ hp
                if gWhh[li] is None:
                    gWhh[li] = g
                else:
                    gWhh[li].add_(g)
                g = grad_gh.sum(0)
                if gbhh[li] is None:
                    gbhh[li] = g
                else:
                    gbhh[li].add_(g)
                grad_p = torch.ops.aten.silu_backward(grad_u, p)
                grad_a = grad_p @ Wp
                g = grad_p.t() @ a
                if gWp[li] is None:
                    gWp[li] = g
                else:
                    gWp[li].add_(g)
                g = grad_p.sum(0)
                if gbp[li] is None:
                    gbp[li] = g
                else:
                    gbp[li].add_(g)
                grad_a_cur, grad_ct, grad_a_hp = grad_a.split((H, C, H), dim=-1)
                grad_cur = grad_cur + grad_a_cur
                grad_hp = grad_hp + grad_a_hp
                if li == 1:
                    gc_ts[t].copy_(grad_ct)
                else:
                    gc_ts[t].add_(grad_ct)
                grad_h_next[li] = grad_hp
            gx_ts[t].copy_(grad_cur)

        return (grad_x, grad_c,
                gWp[0], gbp[0], gWih[0], gbih[0], gWhh[0], gbhh[0],
                gWp[1], gbp[1], gWih[1], gbih[1], gWhh[1], gbhh[1],
                gWout, gbout)


# --------------------------------------------------------------------------- #
# Activation / desactivation : remplace les deux classes de noeuds fusionnes
# --------------------------------------------------------------------------- #
def activer_paquets(model=None):
    """Branche DeltaLoopPaquet et GRUPredictorPaquet ; retourne restaurer()."""
    import accelerateur as acc
    import gru_fusion as gf

    ancien_delta = acc.DeltaLoop
    ancien_gru = gf.GRUPredictorFusion
    acc.DeltaLoop = DeltaLoopPaquet
    gf.GRUPredictorFusion = GRUPredictorPaquet

    def restaurer():
        acc.DeltaLoop = ancien_delta
        gf.GRUPredictorFusion = ancien_gru

    return restaurer
