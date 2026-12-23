"""Armes de confirmation sur le protocole complet v7.

Protocole v7 (identique a agents/assemblage-v7/src/train_v7.py) :
- socle PULSE base_s{seed}.pt (605 538 p, 2800 pas) ;
- ordre B : 600 pas conjoints (batchs 3601..4200, lr socle 1,5e-3, lr ponts 3e-3)
  puis 800 pas geles (batchs 2801..3600, socle fige, lr ponts 3e-3) ;
- AdamW wd 0,01, clip 1,0, batch 8, seq 128, 1 thread.

Bras (une seule modification par bras isole, + bras combine) :
- base384   : controle = DenseBridgeMLP 48->384->48 GELU + porte 48 (d_mlp384 v7).
- relu2     : meme bloc, activation ReLU au carre a la place de GELU.
             0 p ajoute, +384 multiplications/jeton.
- swiglu256 : SwiGLUBridge 48->256->48 (SiLU(wg)*wv), 37 568 p pont (+128),
             memes MACs matriciels (3*48*256 = 36 864 = 2*48*384).
- ls005     : lissage des etiquettes 0,05 dans la CE d'entrainement (2 phases),
             architecture identique a base384, 0 p ajoute.
- all3      : relu2 + swiglu256 + ls005 : SwiGLU 256 dont la branche porte utilise
             ReLU^2 a la place de SiLU (hidden = relu(wg(hn))^2 * wv(hn)), + lissage 0,05.
             37 568 p pont, +256 multiplications/jeton (mise au carre de la porte).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from v7_model import DenseBridgeMLP

ARMS = ("base384", "relu2", "swiglu256", "ls005", "all3")
# Reglage par defaut adopte apres la confirmation v7 : lissage 0,05 (= bras ls005).
DEFAULT_ARM = "ls005"

ARM_SPEC = {
    "base384": {"bridge": "dense384", "act": "gelu", "ls": 0.0},
    "relu2": {"bridge": "dense384", "act": "relu2", "ls": 0.0},
    "swiglu256": {"bridge": "swiglu256", "act": "silu", "ls": 0.0},
    "ls005": {"bridge": "dense384", "act": "gelu", "ls": 0.05},
    "all3": {"bridge": "swiglu256", "act": "relu2", "ls": 0.05},
}

BASE_PARAMS = 605_538
TOTAL_MACS_PER_TOKEN_BASE_MODEL = 634_819.5  # chiffre v5/v7 hors ajout de l'arme


def _act_fn(name: str):
    if name == "relu2":
        return lambda x: F.relu(x).square()
    if name == "silu":
        return F.silu
    return F.gelu


class SwiGLUBridge(nn.Module):
    """MLP SwiGLU 48 -> hidden -> 48, porte vectorielle 48 (identique ajustements-structure).

    act='silu' : gate = SiLU(wg(hn)) ; act='relu2' : gate = ReLU(wg(hn))^2.
    """

    def __init__(self, d_model: int = 48, hidden: int = 256, act: str = "silu"):
        super().__init__()
        self.act_name = act
        self.norm = nn.LayerNorm(d_model)
        self.wg = nn.Linear(d_model, hidden)
        self.wv = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h)
        g = self.wg(hn)
        if self.act_name == "relu2":
            g = F.relu(g).square()
        else:
            g = F.silu(g)
        return self.gate * self.out(g * self.wv(hn))


class PulseConfirm(nn.Module):
    """Socle PULSE + un bloc-pont v7 modifie (bras de confirmation)."""

    def __init__(self, base: nn.Module, arm: str = DEFAULT_ARM):
        super().__init__()
        if arm not in ARM_SPEC:
            raise ValueError(f"bras inconnu {arm!r} (choix : {ARMS})")
        spec = ARM_SPEC[arm]
        self.arm = arm
        self.base = base
        self.d_model = base.d_model
        self.label_smoothing = float(spec["ls"])
        if spec["bridge"] == "dense384":
            # Meme construction / meme tirage RNG que PulseV7(d_mlp384).
            self.mlp = DenseBridgeMLP(self.d_model, hidden=384)
            act = _act_fn(spec["act"])
            mlp = self.mlp

            def fwd(h: torch.Tensor, _m=mlp, _act=act) -> torch.Tensor:
                return _m.gate * _m.out(_act(_m.inp(_m.norm(h))))

            self.mlp.forward = fwd
        elif spec["bridge"] == "swiglu256":
            self.mlp = SwiGLUBridge(self.d_model, hidden=256, act=spec["act"])
        else:
            raise ValueError(spec["bridge"])

    def bridge_params(self) -> list[nn.Parameter]:
        return list(self.mlp.parameters())

    def base_params(self) -> list[nn.Parameter]:
        return list(self.base.parameters())

    def forward(self, x: torch.Tensor) -> dict:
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
        return {"logits": logits}

    def param_counts(self) -> dict:
        base_n = int(sum(p.numel() for p in self.base.parameters()))
        bridge_n = int(sum(p.numel() for p in self.bridge_params()))
        return {"base": base_n, "bridge": bridge_n, "total": base_n + bridge_n}

    def macs_per_token(self) -> dict:
        d = self.d_model
        spec = ARM_SPEC[self.arm]
        if spec["bridge"] == "dense384":
            mat = 2 * d * 384
            square = 384 if spec["act"] == "relu2" else 0
        else:
            mat = 3 * d * 256
            square = 256 if spec["act"] == "relu2" else 0
        extra_model = square
        return {
            "bridge_macs": mat,
            "square_mults": square,
            "total_added_mults": extra_model,
            "pct_total_macs": 100.0 * extra_model / TOTAL_MACS_PER_TOKEN_BASE_MODEL,
        }
