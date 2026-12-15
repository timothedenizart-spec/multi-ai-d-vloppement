"""Le petit modèle de langue et les variantes de couplage du module liquide.

Réseau principal : embedding BPE → GRU (une couche) → tête de sortie. Tous les bras
partagent les mêmes dimensions ; seule la façon de coupler le liquide change.

Couplages :
  base    : h_t → W_out                       (référence)
  placebo : h_t + MLP(h_t) → W_out            (mêmes paramètres à peu près, AUCUNE dynamique)
  read    : g_t = sigmoid(W_r [h_t ; z_t]) ;  logits = W_out(h_t * g_t)
  loop    : z_t est projeté et ajouté à l'embedding du pas t+1 du réseau principal
  loose   : logits = W_out(h_t) + W_z(z_t)    (somme de projections, couplage lâche)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .liquid import LiquidCell

MODES = ("base", "placebo", "read", "loop", "loose")


@dataclass
class ModelConfig:
    vocab_size: int
    d_emb: int = 64
    d_hidden: int = 96
    mode: str = "base"
    liquid_units: int = 4
    n_inner: int = 3
    placebo_mid: int = 0  # 0 = apparié automatiquement à read4

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode inconnu: {self.mode}")
        if self.placebo_mid <= 0:
            self.placebo_mid = matched_placebo_mid(self.d_hidden, self.liquid_units,
                                                   self.n_inner)


def liquid_param_count(d_hidden: int, units: int) -> int:
    """Paramètres exacts du module liquide et de la porte de lecture (mode `read`)."""
    cell = 3 * ((d_hidden + units) * units + units)
    gate = (d_hidden + units) * d_hidden + d_hidden
    return cell + gate


def matched_placebo_mid(d_hidden: int, units: int, n_inner: int = 3) -> int:
    """Largeur cachée du MLP placebo pour approcher au mieux le budget de `read`."""
    target = liquid_param_count(d_hidden, units)
    best = min(range(1, 4 * d_hidden),
               key=lambda m: abs((2 * d_hidden * m + m + d_hidden) - target))
    return best


class TinyLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        v, d, h, n = cfg.vocab_size, cfg.d_emb, cfg.d_hidden, cfg.liquid_units
        self.emb = nn.Embedding(v, d)
        self.cell = nn.GRUCell(d, h)
        self.liquid: LiquidCell | None = None
        self.out = nn.Linear(h, v)
        self.liquid = None

        if cfg.mode in ("read", "loop", "loose"):
            self.liquid = LiquidCell(h, n, n_inner=cfg.n_inner)
        if cfg.mode == "read":
            self.read_gate = nn.Linear(h + n, h)
        elif cfg.mode == "loop":
            self.back = nn.Linear(n, d)
        elif cfg.mode == "loose":
            self.out_z = nn.Linear(n, v)
            nn.init.normal_(self.out_z.weight, std=0.02)
            nn.init.zeros_(self.out_z.bias)
        elif cfg.mode == "placebo":
            self.placebo = nn.Sequential(
                nn.Linear(h, cfg.placebo_mid), nn.Tanh(),
                nn.Linear(cfg.placebo_mid, h),
            )

    # ------------------------------------------------------------------ forward
    def forward(self, idx: torch.Tensor, return_features: bool = False):
        """idx: (B, T) long → logits (B, T, V) [+ (h, z) empilés (B, T, d_hidden)]"""
        cfg, B, T = self.cfg, *idx.shape
        h = torch.zeros(B, cfg.d_hidden, device=idx.device)
        z = None
        if self.liquid is not None:
            z = self.liquid.init_state(B, idx.device)
        logits, hs, zs, inp = [], [], [], None

        for t in range(T):
            e = self.emb(idx[:, t])
            if self.liquid is not None and cfg.mode == "loop" and t > 0:
                e = e + self.back(z)
            h = self.cell(e, h)

            if self.liquid is not None:
                x = h.unsqueeze(1)                 # le liquide lit l'état caché courant
                z_seq, z = self.liquid(x, z)
                zt = z_seq[:, 0]

            if cfg.mode == "base":
                out = self.out(h)
            elif cfg.mode == "placebo":
                out = self.out(h + self.placebo(h))
            elif cfg.mode == "read":
                g = torch.sigmoid(self.read_gate(torch.cat([h, zt], dim=-1)))
                out = self.out(h * g)
            elif cfg.mode == "loop":
                out = self.out(h)
            else:  # loose : projections indépendantes sommées (témoin de couplage lâche)
                out = self.out(h) + self.out_z(zt)

            logits.append(out)
            hs.append(h)
            zs.append(zt if self.liquid is not None else None)

        out = torch.stack(logits, dim=1)
        if return_features:
            z_out = (torch.stack(zs, dim=1) if self.liquid is not None
                     else torch.zeros(B, T, 1, device=out.device))
            return out, torch.stack(hs, dim=1), z_out
        return out

    # ------------------------------------------------------------------ helpers
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def liquid_params(self) -> int:
        if self.liquid is None:
            return 0
        return sum(p.numel() for p in self.liquid.parameters())


def lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """logits (B,T,V), targets (B,T) — le dernier pas est ignoré (pas de cible)."""
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        targets[:, 1:].reshape(-1),
    )


def build_model(vocab_size: int, mode: str, units: int = 4) -> TinyLM:
    return TinyLM(ModelConfig(vocab_size=vocab_size, mode=mode, liquid_units=units))
