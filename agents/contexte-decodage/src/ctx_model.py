"""Modèles de la piste contexte-décodage.

- PulseRef  : référence v6 retenue = pont MLP dense 48->384->48 seul (sans clé ni mémoire).
- PulseMTP  : socle + tête multi-jetons (MTP) récurrente partagée. La tête ne modifie jamais
              les logits principaux ; elle sert d'agent de brouillon pour le décodage spéculatif.
- Contrôle  : socle P.U.L.S.E. seul (construit par pulse.langue.build_model).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from v6_model import DenseBridgeMLP


class PulseRef(nn.Module):
    """Référence v6 retenue : DenseBridgeMLP 48->384->48 seul (42 978 p totales avec le socle)."""

    def __init__(self, base: nn.Module, seed: int = 0, hidden: int = 384):
        super().__init__()
        self.base = base
        self.mlp = DenseBridgeMLP(base.d_model, hidden=hidden, seed=seed)

    def bridge_params(self) -> list[nn.Parameter]:
        return list(self.mlp.parameters())

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h = h + self.mlp(h)
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        out = {"logits": logits}
        if return_internals:
            out["hidden"] = h
        return out

    def param_counts(self) -> dict:
        base_n = int(sum(p.numel() for p in self.base.parameters()))
        mlp_n = int(sum(p.numel() for p in self.mlp.parameters()))
        return {"base": base_n, "head": 0, "bridge": mlp_n, "total": base_n + mlp_n}


class MTPHead(nn.Module):
    """Tête MTP récurrente partagée sur les profondeurs j = 0..depth-1.

    À chaque profondeur j, elle reçoit l'état z (initialisé à h_t, état caché du socle
    après l'adaptateur), le jeton précédent (embarquement partagé du socle) et un biais
    de profondeur appris ; elle met à jour z par résidu, puis lit les logits via
    norm + head partagés du socle.

    Profondeur j = 0 entraînée à prédire y[t+1] sachant h_t et y[t] (le jeton suivant
    prédit par le socle) : au décodage, le 1er brouillon vient du socle, les suivants
    viennent de cette tête.
    """

    def __init__(self, d_model: int = 48, hidden: int = 96, depth: int = 3):
        super().__init__()
        self.d_model = d_model
        self.hidden = hidden
        self.depth = int(depth)
        self.norm = nn.LayerNorm(2 * d_model)
        self.inp = nn.Linear(2 * d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        self.step_emb = nn.Embedding(self.depth, hidden)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.normal_(self.step_emb.weight, std=0.02)

    def forward_step(self, z: torch.Tensor, prev_tok: torch.Tensor, base: nn.Module,
                     j: int, aux_prior: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """z: (..., d), prev_tok: (...) long -> (z_next (..., d), logits (..., V)).

        Le brouillon lit la tête du socle sur l'état mis à jour, plus la lecture
        auxiliaire CTM du socle à la position de départ (comme les logits du socle,
        sans quoi le brouillon ignore le terme aux_scale * aux_logits).
        """
        e = base.emb(prev_tok)
        u = F.gelu(self.inp(self.norm(torch.cat([z, e], dim=-1))) + self.step_emb.weight[j])
        z_next = z + self.out(u)
        logits = base.head(base.norm(z_next))
        if aux_prior is not None:
            logits = logits + base.aux_scale * aux_prior
        return z_next, logits

    def loss(self, h: torch.Tensor, y: torch.Tensor, base: nn.Module,
             aux_logits: torch.Tensor) -> tuple[torch.Tensor, list]:
        """Perte MTP moyenne sur les profondeurs.

        h: (B, L, d) états cachés du socle (position t) ; y: (B, L) cibles du socle
        (y[t] = jeton à la position t+1) ; aux_logits: (B, L, V) lecture CTM du socle.
        Pour j=0..depth-1, prédit y[t+j+1] à partir de y[t+j] (professeur forcé).
        """
        L = y.shape[1]
        z = h[:, :-1]
        aux = aux_logits[:, :-1]
        losses = []
        for j in range(self.depth):
            lz = L - 1 - j
            if lz < 2:
                break
            z = z[:, :lz]
            aux = aux[:, :lz]
            prev = y[:, j : j + lz]
            tgt = y[:, j + 1 : j + 1 + lz]
            z, logits = self.forward_step(z, prev, base, j, aux_prior=aux)
            losses.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1)))
        return torch.stack(losses).mean(), losses




class _DetachedBaseView:
    """Vue sans gradient des modules partagés du socle (emb, norm, head, aux_scale).

    Sert à entraîner la tête MTP sans modifier le socle (gradient MTP coupé).
    """

    def __init__(self, base: nn.Module):
        self.emb = lambda tok: F.embedding(tok, base.emb.weight.detach())
        self.norm = lambda z: F.layer_norm(z, (base.d_model,), base.norm.weight.detach(),
                                           base.norm.bias.detach(), base.norm.eps)
        w = base.head.weight.detach()
        b = base.head.bias.detach() if base.head.bias is not None else None
        self.head = lambda z: F.linear(z, w, b)
        self.aux_scale = base.aux_scale.detach()

class PulseMTP(nn.Module):
    """Socle + tête MTP. Les logits principaux sont ceux du socle, inchangés."""

    def __init__(self, base: nn.Module, depth: int = 3, hidden: int = 96):
        super().__init__()
        self.base = base
        self.head = MTPHead(base.d_model, hidden=hidden, depth=depth)

    def head_params(self) -> list[nn.Parameter]:
        return list(self.head.parameters())

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> dict:
        out = self.base(x, return_aux=return_internals)
        result = {"logits": out["logits"]}
        if return_internals:
            result["hidden"] = out["hidden"]
            result["aux_logits"] = out["aux_logits"]
        return result

    def mtp_loss(self, hidden: torch.Tensor, y: torch.Tensor,
                 aux_logits: torch.Tensor) -> tuple[torch.Tensor, list]:
        return self.head.loss(hidden, y, self.base, aux_logits)

    def mtp_loss_detached(self, hidden: torch.Tensor, y: torch.Tensor,
                          aux_logits: torch.Tensor) -> tuple[torch.Tensor, list]:
        view = _DetachedBaseView(self.base)
        return self.head.loss(hidden.detach(), y, view, aux_logits.detach())

    def param_counts(self) -> dict:
        base_n = int(sum(p.numel() for p in self.base.parameters()))
        head_n = int(sum(p.numel() for p in self.head.parameters()))
        return {"base": base_n, "head": head_n, "bridge": 0, "total": base_n + head_n}

    @torch.no_grad()
    def draft(self, h_last: torch.Tensor, first_tok: torch.Tensor,
              aux_last: torch.Tensor) -> list[torch.Tensor]:
        """Brouillons gloutons : d1 (fourni par le socle) + depth jetons de la tête.

        h_last: (1, d) état caché du socle à la dernière position du contexte ;
        first_tok: (1,) jeton prédit par le socle ; aux_last: (1, V) lecture CTM.
        """
        z = h_last
        tok = first_tok
        drafts = [tok]
        for j in range(self.head.depth):
            z, logits = self.head.forward_step(z, tok, self.base, j, aux_prior=aux_last)
            tok = logits.argmax(dim=-1)
            drafts.append(tok)
        return drafts
