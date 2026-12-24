"""Ponts et concepts de calcul pour l'étude d'amélioration.

Bras :
  - base384        : contrôle dense 48->384->48 (identique v7 / sprint-ponts)
  - nab            : NAB d'origine (pool 512, top-128 actifs, gather)
  - nab_mask       : NAB même mathématique, calcul dense masqué (sans gather) — moins cher en temps
  - nab_256_64     : NAB plus étroit (pool 256, top-64) — moitié des MACs et des params
  - nab_384_96     : NAB intermédiaire (pool 384, top-96)
  - nab_tied       : adresses partagées avec les entrées (routeur = u) — moins de params et de MACs
  - nab_block      : routage arrondi en blocs de 32 (16 blocs, top-4 blocs) — routeur quasi gratuit
  - nab_wide       : NAB plus large (pool 1024, top-128, mêmes frontières actives)
  - nab_512_256    : NAB même pool 512, top-256 actifs (plus fort, mêmes params)
  - nab_hybrid     : fusion pont dense 384 + NAB(256,64) résiduel (plus fort)
  - nab_late       : NAB 512/128 placé après CTM+raffineur au lieu d'avant CTM (position)
  - sursaut        : pont dense 384 + 2e passe conditionnelle top-25% surprise
  - vital          : NAB 512/128 + fatigue homéostatique (trace U) + ré-adressage
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBridgeMLP(nn.Module):
    """MLP résiduel 48 -> hidden -> 48, porte vectorielle 48 (contrôle v7)."""

    def __init__(self, d_model: int = 48, hidden: int = 384):
        super().__init__()
        self.d_model = d_model
        self.hidden = hidden
        self.norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.gate * self.out(F.gelu(self.inp(self.norm(h))))


class NeuronAddressBridge(nn.Module):
    """Pool de neurones adressés, routage top-k dur, calcul des seuls neurones actifs."""

    def __init__(self, d_model: int = 48, n_neurons: int = 512, top_k: int = 128,
                 aux_weight: float = 0.01, mode: str = "gather", tied: bool = False):
        super().__init__()
        if top_k < 1 or top_k > n_neurons:
            raise ValueError("top_k must be in [1, n_neurons]")
        if mode not in ("gather", "masked"):
            raise ValueError(f"mode inconnu: {mode}")
        self.d_model = d_model
        self.n_neurons = int(n_neurons)
        self.top_k = int(top_k)
        self.aux_weight = float(aux_weight)
        self.mode = mode
        self.tied = bool(tied)
        # Ordre d'initialisation identique à NAB d'origine : norme, routeur, u, v, porte.
        self.norm = nn.LayerNorm(d_model)
        if not self.tied:
            self.router = nn.Linear(d_model, self.n_neurons)
        self.u = nn.Linear(d_model, self.n_neurons)
        self.v_weight = nn.Parameter(torch.empty(self.n_neurons, d_model))
        self.v_bias = nn.Parameter(torch.zeros(d_model))
        bound = 0.5 / math.sqrt(float(self.top_k))
        with torch.no_grad():
            self.v_weight.uniform_(-bound, bound)
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))
        self.last_idx: torch.Tensor | None = None

    def forward(self, h: torch.Tensor) -> dict:
        b, length, d = h.shape
        z = self.norm(h).reshape(-1, d)                 # (BT, d)
        if self.tied:
            pre_all = self.u(z)                          # (BT, N) : score = préactivation
            scores = pre_all
            top_s, idx = torch.topk(scores, self.top_k, dim=-1)
            w = torch.softmax(top_s, dim=-1) * self.top_k
            pre_sel = torch.gather(pre_all, 1, idx)
            act = F.gelu(pre_sel) * w
            v_sel = self.v_weight[idx]
            out = torch.bmm(act.unsqueeze(1), v_sel).squeeze(1) + self.v_bias
        elif self.mode == "masked":
            scores = self.router(z)                      # (BT, N)
            top_s, idx = torch.topk(scores, self.top_k, dim=-1)
            w_sel = torch.softmax(top_s, dim=-1) * self.top_k
            mask = torch.zeros_like(scores)
            mask.scatter_(1, idx, w_sel)
            pre = self.u(z)                              # (BT, N)
            act = F.gelu(pre) * mask
            out = F.linear(act, self.v_weight.t(), self.v_bias)
        else:
            scores = self.router(z)
            top_s, idx = torch.topk(scores, self.top_k, dim=-1)
            w = torch.softmax(top_s, dim=-1) * self.top_k
            u_sel = self.u.weight[idx]                   # (BT, k, d)
            pre = torch.bmm(u_sel, z.unsqueeze(-1)).squeeze(-1) + self.u.bias[idx]
            act = F.gelu(pre) * w
            v_sel = self.v_weight[idx]
            out = torch.bmm(act.unsqueeze(1), v_sel).squeeze(1) + self.v_bias
        delta = (self.gate * out).reshape(b, length, d)

        with torch.no_grad():
            sel = torch.bincount(idx.reshape(-1), minlength=self.n_neurons).to(scores.dtype)
            f = sel / sel.sum().clamp_min(1.0)
        p_all = torch.softmax(scores, dim=-1).mean(dim=0)
        aux = self.n_neurons * (f * p_all).sum()
        self.last_idx = idx.detach()
        return {"delta": delta, "aux": aux, "idx": idx}


class BlockRoundedNAB(nn.Module):
    """NAB à routage arrondi en blocs : 16 blocs de 32 neurones, top-4 blocs (128 neurones)."""

    def __init__(self, d_model: int = 48, n_neurons: int = 512, block: int = 32,
                 top_blocks: int = 4, aux_weight: float = 0.01):
        super().__init__()
        assert n_neurons % block == 0
        self.d_model = d_model
        self.n_neurons = int(n_neurons)
        self.block = int(block)
        self.n_blocks = n_neurons // block
        self.top_blocks = int(top_blocks)
        self.top_k = self.top_blocks * self.block
        self.aux_weight = float(aux_weight)
        self.norm = nn.LayerNorm(d_model)
        self.router = nn.Linear(d_model, self.n_blocks)
        self.u = nn.Linear(d_model, self.n_neurons)
        self.v_weight = nn.Parameter(torch.empty(self.n_neurons, d_model))
        self.v_bias = nn.Parameter(torch.zeros(d_model))
        bound = 0.5 / math.sqrt(float(self.top_k))
        with torch.no_grad():
            self.v_weight.uniform_(-bound, bound)
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))
        self.last_idx: torch.Tensor | None = None

    def forward(self, h: torch.Tensor) -> dict:
        b, length, d = h.shape
        z = self.norm(h).reshape(-1, d)
        bscores = self.router(z)                          # (BT, n_blocks)
        top_bs, bidx = torch.topk(bscores, self.top_blocks, dim=-1)
        bw = torch.softmax(top_bs, dim=-1) * self.top_blocks
        offsets = torch.arange(self.block, device=z.device)
        idx = (bidx.unsqueeze(-1) * self.block + offsets).reshape(-1, self.top_k)
        w = bw.unsqueeze(-1).expand(-1, -1, self.block).reshape(-1, self.top_k)
        u_sel = self.u.weight[idx]
        pre = torch.bmm(u_sel, z.unsqueeze(-1)).squeeze(-1) + self.u.bias[idx]
        act = F.gelu(pre) * w
        v_sel = self.v_weight[idx]
        out = torch.bmm(act.unsqueeze(1), v_sel).squeeze(1) + self.v_bias
        delta = (self.gate * out).reshape(b, length, d)
        with torch.no_grad():
            sel = torch.bincount(idx.reshape(-1), minlength=self.n_neurons).to(bscores.dtype)
            f = sel / sel.sum().clamp_min(1.0)
        p_all = torch.softmax(bscores, dim=-1).mean(dim=0)
        aux = self.n_blocks * (f.reshape(self.n_blocks, self.block).sum(1) *
                               p_all).sum()
        self.last_idx = idx.detach()
        return {"delta": delta, "aux": aux, "idx": idx}


class VitalNAB(nn.Module):
    """NAB 512/128 + fatigue homéostatique -beta*log(U+eps), trace U causale, ré-adressage."""

    def __init__(self, d_model: int = 48, n_neurons: int = 512, top_k: int = 128,
                 aux_weight: float = 0.01, gamma: float = 0.99, beta_init: float = 0.1,
                 eps: float = 1e-3):
        super().__init__()
        self.d_model = d_model
        self.n_neurons = int(n_neurons)
        self.top_k = int(top_k)
        self.aux_weight = float(aux_weight)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.norm = nn.LayerNorm(d_model)
        self.router = nn.Linear(d_model, self.n_neurons)
        self.u = nn.Linear(d_model, self.n_neurons)
        self.v_weight = nn.Parameter(torch.empty(self.n_neurons, d_model))
        self.v_bias = nn.Parameter(torch.zeros(d_model))
        bound = 0.5 / math.sqrt(float(self.top_k))
        with torch.no_grad():
            self.v_weight.uniform_(-bound, bound)
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))
        self.beta = nn.Parameter(torch.tensor(float(beta_init)))
        self.last_idx: torch.Tensor | None = None
        self.last_readdress = 0

    def forward(self, h: torch.Tensor) -> dict:
        b, length, d = h.shape
        z = self.norm(h)
        zf = z.reshape(-1, d)
        base_scores = self.router(zf).reshape(b, length, self.n_neurons)
        with torch.no_grad():
            U = torch.zeros(b, self.n_neurons, device=z.device, dtype=z.dtype)
            idx_list = []
            logU_list = []
            beta_d = self.beta.detach()
            for t in range(length):
                logU = torch.log(U + self.eps)
                s_t = base_scores[:, t, :] - beta_d * logU
                idx_t = torch.topk(s_t, self.top_k, dim=-1).indices
                idx_list.append(idx_t)
                logU_list.append(torch.gather(logU, 1, idx_t))
                U = U * self.gamma
                U.scatter_add_(1, idx_t, torch.full_like(idx_t, 1.0 - self.gamma, dtype=z.dtype))
            idx = torch.stack(idx_list, dim=1)            # (b, L, k)
            logU_sel = torch.stack(logU_list, dim=1)
        top_base = torch.gather(base_scores, 2, idx)
        top_s = top_base - self.beta * logU_sel
        w = torch.softmax(top_s, dim=-1) * self.top_k   # (b, L, k)
        w_flat = w.reshape(-1, self.top_k)
        idx_flat = idx.reshape(-1, self.top_k)
        u_sel = self.u.weight[idx_flat]
        pre = torch.bmm(u_sel, zf.unsqueeze(-1)).squeeze(-1) + self.u.bias[idx_flat]
        act = F.gelu(pre) * w_flat
        v_sel = self.v_weight[idx_flat]
        out = torch.bmm(act.unsqueeze(1), v_sel).squeeze(1) + self.v_bias
        delta = (self.gate * out).reshape(b, length, d)
        with torch.no_grad():
            sel = torch.bincount(idx_flat.reshape(-1), minlength=self.n_neurons).to(z.dtype)
            f = sel / sel.sum().clamp_min(1.0)
        p_all = torch.softmax(base_scores, dim=-1).mean(dim=(0, 1))
        aux = self.n_neurons * (f * p_all).sum()
        self.last_idx = idx.detach()
        self.last_z = z.detach()
        return {"delta": delta, "aux": aux, "idx": idx}

    @torch.no_grad()
    def readdress(self, dormant: torch.Tensor, z_tokens: torch.Tensor,
                  losses: torch.Tensor) -> int:
        """Ré-adresse les neurones dormants vers les 5 % de jetons les plus mal prédits."""
        n_dorm = int(dormant.sum())
        if n_dorm == 0:
            return 0
        flat_z = z_tokens.reshape(-1, self.d_model)
        flat_l = losses.reshape(-1)
        k = max(1, int(0.05 * flat_l.numel()))
        top = torch.topk(flat_l, k).indices
        pool = F.normalize(flat_z[top], dim=-1)
        dormant_ids = torch.nonzero(dormant, as_tuple=True)[0]
        bound = 0.5 / math.sqrt(float(self.top_k))
        for n, j in enumerate(dormant_ids.tolist()):
            direction = pool[n % pool.shape[0]]
            self.router.weight[j].copy_(direction)
            self.u.weight[j].copy_(direction)
            noise = torch.empty(self.d_model, dtype=self.v_weight.dtype)
            noise.uniform_(-bound, bound)
            self.v_weight[j].copy_(noise)
        self.last_readdress = n_dorm
        return n_dorm


class SursautBridge(nn.Module):
    """Pont dense 384 + 2e passe conditionnelle sur les 25 % de jetons les plus surprenants."""

    def __init__(self, d_model: int = 48, hidden: int = 384, q: float = 0.25,
                 lambda_pred: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.hidden = hidden
        self.q = float(q)
        self.lambda_pred = float(lambda_pred)
        self.mlp = DenseBridgeMLP(d_model, hidden)       # G, init identique au contrôle
        self.predictor = nn.Linear(d_model, d_model)     # P : 48->48
        self.e_step = nn.Parameter(torch.zeros(d_model))
        self.g2 = nn.Parameter(torch.full((d_model,), 0.1))
        self.last_mask: torch.Tensor | None = None
        self.last_s: torch.Tensor | None = None

    def forward(self, h: torch.Tensor) -> dict:
        b, length, d = h.shape
        delta1 = self.mlp(h)
        h1 = h + delta1
        # Prédicteur causal d'un pas : ĥ_t = P(h_{t-1}), ĥ_0 = 0.
        prev = torch.zeros_like(h)
        prev[:, 1:, :] = h[:, :-1, :].detach()
        h_hat = self.predictor(prev)
        err = h - h_hat
        s = err.norm(dim=-1) / math.sqrt(float(d))
        with torch.no_grad():
            n_keep = max(1, int(round(length * self.q)))
            top_idx = torch.topk(s, n_keep, dim=-1).indices     # (b, n_keep)
            mask = torch.zeros(b, length, dtype=torch.bool, device=h.device)
            mask.scatter_(1, top_idx, True)
        sel_flat = mask.reshape(-1)
        h1_flat = h1.reshape(-1, d)
        delta2 = torch.zeros_like(h1_flat)
        if bool(sel_flat.any()):
            sel_h = h1_flat[sel_flat] + self.e_step
            delta2[sel_flat] = self.mlp(sel_h)
        delta2 = delta2.reshape(b, length, d)
        delta = delta1 + self.g2 * delta2
        # moyenne de l'erreur quadratique par composante (||e||²/d) : même ordre de grandeur que la CE
        pred_loss = (err * err).mean()
        self.last_mask = mask.detach()
        self.last_s = s.detach()
        return {"delta": delta, "aux": pred_loss, "sel_mask": mask.detach(),
                "s": s.detach()}


class HybridBridge(nn.Module):
    """Fusion : pont dense 384 + NAB(256,64) résiduel."""

    def __init__(self, d_model: int = 48, hidden: int = 384, n_neurons: int = 256,
                 top_k: int = 64, aux_weight: float = 0.01):
        super().__init__()
        self.mlp = DenseBridgeMLP(d_model, hidden)
        self.nab = NeuronAddressBridge(d_model, n_neurons=n_neurons, top_k=top_k,
                                       aux_weight=aux_weight)
        self.last_idx = None

    def forward(self, h: torch.Tensor) -> dict:
        out_m = self.mlp(h)
        out_n = self.nab(h)
        delta = out_m + out_n["delta"]
        self.last_idx = out_n["idx"]
        return {"delta": delta, "aux": out_n["aux"], "idx": out_n["idx"]}


def build_bridge(arm: str, d_model: int = 48) -> tuple[nn.Module, str, str]:
    """Retourne (module pont, type logique, position dans PulseBridge)."""
    if arm == "base384":
        return DenseBridgeMLP(d_model, 384), "dense", "pre"
    if arm == "nab":
        return NeuronAddressBridge(d_model, 512, 128), "nab", "pre"
    if arm == "nab_mask":
        return NeuronAddressBridge(d_model, 512, 128, mode="masked"), "nab", "pre"
    if arm == "nab_256_64":
        return NeuronAddressBridge(d_model, 256, 64), "nab", "pre"
    if arm == "nab_384_96":
        return NeuronAddressBridge(d_model, 384, 96), "nab", "pre"
    if arm == "nab_tied":
        return NeuronAddressBridge(d_model, 512, 128, tied=True), "nab", "pre"
    if arm == "nab_block":
        return BlockRoundedNAB(d_model, 512, 32, 4), "nab_block", "pre"
    if arm == "nab_wide":
        return NeuronAddressBridge(d_model, 1024, 128), "nab", "pre"
    if arm == "nab_512_256":
        return NeuronAddressBridge(d_model, 512, 256), "nab", "pre"
    if arm == "nab_hybrid":
        return HybridBridge(d_model, 384, 256, 64), "hybrid", "pre"
    if arm == "nab_late":
        return NeuronAddressBridge(d_model, 512, 128), "nab", "post"
    if arm == "sursaut":
        return SursautBridge(d_model, 384, 0.25, 0.1), "sursaut", "pre"
    if arm == "vital":
        return VitalNAB(d_model, 512, 128), "vital", "pre"
    raise ValueError(f"bras inconnu: {arm!r}")


class PulseBridge(nn.Module):
    """Socle figé + un pont (même ordre de forward que PulseSprint/v7)."""

    def __init__(self, base: nn.Module, arm: str = "base384"):
        super().__init__()
        self.arm = arm
        self.base = base
        self.d_model = base.d_model
        self.bridge, self.kind, self.position = build_bridge(arm, self.d_model)

    def bridge_params(self) -> list[nn.Parameter]:
        return list(self.bridge.parameters())

    def _apply_bridge(self, h: torch.Tensor):
        if self.arm == "sursaut":
            out = self.bridge(h)
        elif self.kind == "dense":
            out = {"delta": self.bridge(h)}
        else:
            out = self.bridge(h)
        return h + out["delta"], out

    def forward(self, x: torch.Tensor) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        aux = None
        sel_mask = None
        if self.position == "pre":
            h, out = self._apply_bridge(h)
            aux = out.get("aux")
            sel_mask = out.get("sel_mask")
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        if self.position == "post":
            h, out = self._apply_bridge(h)
            aux = out.get("aux")
            sel_mask = out.get("sel_mask")
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        res = {"logits": logits}
        if aux is not None:
            res["aux"] = aux
        if sel_mask is not None:
            res["sel_mask"] = sel_mask
        return res

    def last_idx(self):
        b = self.bridge
        if self.kind in ("nab", "nab_block", "vital"):
            return b.last_idx
        if self.kind == "hybrid":
            return b.last_idx
        return None

    def gates_info(self) -> dict:
        if self.kind == "dense":
            return {"gate_abs_mean": float(self.bridge.gate.detach().abs().mean())}
        if self.kind == "sursaut":
            return {"gate1_abs_mean": float(self.bridge.mlp.gate.detach().abs().mean()),
                    "g2_abs_mean": float(self.bridge.g2.detach().abs().mean()),
                    "e_step_abs_mean": float(self.bridge.e_step.detach().abs().mean())}
        if self.kind == "vital":
            return {"gate_abs_mean": float(self.bridge.gate.detach().abs().mean()),
                    "beta": float(self.bridge.beta.detach())}
        if self.kind == "hybrid":
            return {"dense_gate_abs_mean": float(self.bridge.mlp.gate.detach().abs().mean()),
                    "nab_gate_abs_mean": float(self.bridge.nab.gate.detach().abs().mean())}
        return {"gate_abs_mean": float(self.bridge.gate.detach().abs().mean())}

    def param_counts(self) -> dict:
        base_n = int(sum(p.numel() for p in self.base.parameters()))
        mod_n = int(sum(p.numel() for p in self.bridge.parameters()))
        return {"base": base_n, "bridge": mod_n, "total": base_n + mod_n}
