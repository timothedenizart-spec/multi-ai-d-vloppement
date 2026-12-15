"""Petit modèle de langue (GRU) avec mémoire Titans et/ou TTT optionnelles.

Le socle est identique dans tous les bras ; seule l'option change, pour que le
budget de pas et de paramètres reste comparable (comptage exact : ``count_params``).

``decouple=True`` (essai de correction de l'interférence Titans + TTT) :
la mémoire est lue sur l'état GRU brut, et le TTT travaille aussi sur l'état
brut ; les deux lectures sont calculées sur la même entrée, donc la lecture de
la mémoire est figée pour ce pas et n'est pas modifiée par la mise à jour TTT.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from pulse.titans import TitansMemory
from pulse.ttt import TTTAdapter


class GRULM(nn.Module):
    def __init__(self, vocab: int, emb: int = 64, hidden: int = 128,
                 use_titans: bool = False, titans_variant: str = "momentum",
                 use_ttt: bool = False, d_k: int = 32, d_v: int = 32,
                 ttt_rank: int = 16, ttt_block: int = 32, ttt_inner: int = 2,
                 decouple: bool = False):
        super().__init__()
        self.decouple = decouple
        self.emb = nn.Embedding(vocab, emb)
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocab)
        self.titans = (TitansMemory(hidden, d_k=d_k, d_v=d_v, variant=titans_variant)
                       if use_titans else None)
        self.ttt = (TTTAdapter(hidden, rank=ttt_rank, block=ttt_block, n_inner=ttt_inner)
                    if use_ttt else None)

    def parts(self, idx: torch.Tensor, state: dict | None = None):
        """Sorties intermédiaires : (h, lecture mémoire, lecture TTT)."""
        st = state or {}
        h, hn = self.gru(self.emb(idx), st.get("h"))
        y_mem, mstate = (None, None)
        if self.titans is not None:
            y_mem, mstate = self.titans(h, st.get("M"))
        src = h if (self.decouple or y_mem is None) else h + y_mem
        y_ttt, vstate = (None, None)
        if self.ttt is not None:
            y_ttt, vstate = self.ttt(src, st.get("V"))
        out = h
        if y_mem is not None:
            out = out + y_mem
        if y_ttt is not None:
            out = out + y_ttt
        return out, y_mem, y_ttt, hn, mstate, vstate

    def forward(self, idx: torch.Tensor, state: dict | None = None):
        """idx (B,T) -> logits (B,T,V), nouvel état."""
        out, _, _, hn, mstate, vstate = self.parts(idx, state)
        return self.head(out), {"h": hn, "M": mstate, "V": vstate}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


ARMS = {
    "base": dict(use_titans=False, use_ttt=False),
    "titans": dict(use_titans=True, use_ttt=False),
    "ttt": dict(use_titans=False, use_ttt=True),
    "both": dict(use_titans=True, use_ttt=True),
    "both_fixed": dict(use_titans=True, use_ttt=True, decouple=True),
}


def build(arm: str, vocab: int, titans_variant: str = "momentum", **kw) -> GRULM:
    if arm not in ARMS:
        raise ValueError(arm)
    return GRULM(vocab, titans_variant=titans_variant, **ARMS[arm], **kw)
