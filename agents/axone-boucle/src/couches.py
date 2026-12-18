"""Couches de liaison P.U.L.S.E. <-> AXONE (plusieurs couches reelles, portes a zero).

1. Adaptateur de latents AXONE 256-D -> etat P.U.L.S.E. 48-D (`AxoneLatentAdapter`).
2. Couche de routage / selection d'expert (`ExpertRouter`) : score cosinus du signal
   AXONE 256-D avec les centroides d'experts (72 centroides exportes).
3. Couche d'injection du signal de retour (`FeedbackInjector`) : vecteur de retour
   (like/dislike/correction) -> 48-D.
4. Couche de verification (`src/verification.py`, module separe).

Insertion dans l'etat cache apres emb(x) + memory(h), avant CTM, comme la couche
AXONE deja mesuree :
    h' = h + gate_latent * adapter(signal) + gate_feedback * feedback_vec
Toutes les portes sont initialisees a 0 exactement : delta logits = 0.0 au depart.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from axone_hash import EMBED_DIM, cosine, encode_signal, normalize, tokenize

DEFAULT_SPEC = Path(__file__).resolve().parents[1] / "assets" / "axone_spec.json"


class AxoneLatentAdapter(nn.Module):
    """AXONE 256-D -> 48-D, porte vectorielle a zero."""

    def __init__(self, d_model: int = 48, hidden: int = 128, in_dim: int = EMBED_DIM):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.gate = nn.Parameter(torch.zeros(d_model))

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        return self.gate * self.fc2(F.gelu(self.fc1(self.norm(signal))))


class FeedbackInjector(nn.Module):
    """Vecteur de retour (dim fb_dim) -> 48-D, porte a zero."""

    def __init__(self, d_model: int = 48, fb_dim: int = 4, hidden: int = 32):
        super().__init__()
        self.fc1 = nn.Linear(fb_dim, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.gate = nn.Parameter(torch.zeros(d_model))

    def forward(self, fb: torch.Tensor) -> torch.Tensor:
        return self.gate * self.fc2(F.gelu(self.fc1(fb)))


class ExpertRouter:
    """Routage par cosinus du signal AXONE sur les 72 centroides d'experts exportes."""

    def __init__(self, spec_path: Path | None = None):
        path = Path(spec_path) if spec_path else DEFAULT_SPEC
        d = json.loads(path.read_text(encoding="utf-8"))
        self.experts = d.get("experts", [])
        self.names = [e.get("stableId", e.get("name", str(i))) for i, e in enumerate(self.experts)]

    def scores(self, signal: list[float]) -> list[tuple[str, float]]:
        out = []
        for i, e in enumerate(self.experts):
            vec = e.get("centroid") or e.get("vector") or e.get("centroidVector")
            if not vec:
                continue
            out.append((self.names[i], cosine(signal, vec)))
        out.sort(key=lambda z: -z[1])
        return out

    def route(self, text: str, top_k: int = 3) -> dict:
        sig = encode_signal(tokenize(text))
        ranked = self.scores(sig)
        top = ranked[:top_k]
        return {"signal_l2": float(sum(v * v for v in sig) ** 0.5),
                "top": [{"expert": n, "score": round(s, 6)} for n, s in top],
                "selected": top[0][0] if top else None,
                "score": round(top[0][1], 6) if top else None}


class PulseAxoneBoucle(nn.Module):
    """P.U.L.S.E. (base) + couches de liaison AXONE, portes a zero.

    base : modele socle (pulse.langue) ou reference v6. Si `with_v6_bridge`,
    on ajoute le pont MLP dense 384 comme dans la reference v6 (d).
    """

    def __init__(self, base: nn.Module, d_model: int = 48, with_v6_bridge: bool = False):
        super().__init__()
        self.base = base
        self.d_model = d_model
        self.latent = AxoneLatentAdapter(d_model)
        self.feedback = FeedbackInjector(d_model)
        self.v6 = None
        if with_v6_bridge:
            from model_v6 import DenseBridgeMLP
            self.v6 = DenseBridgeMLP(d_model, hidden=384)

    def forward(self, x: torch.Tensor, signal: torch.Tensor | None = None,
                feedback_vec: torch.Tensor | None = None, return_internals: bool = False) -> dict:
        b = x.shape[0]
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        if self.v6 is not None:
            h = h + self.v6(h)
        delta = torch.zeros_like(h)
        if signal is not None:
            delta = delta + self.latent(signal).unsqueeze(1)
        if feedback_vec is not None:
            delta = delta + self.feedback(feedback_vec).unsqueeze(1)
        h = h + delta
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
            out["delta_norm"] = float(delta.detach().norm())
        return out

    def gates_info(self) -> dict:
        return {
            "latent_gate_norm": float(self.latent.gate.detach().norm()),
            "latent_gate_abs_mean": float(self.latent.gate.detach().abs().mean()),
            "feedback_gate_norm": float(self.feedback.gate.detach().norm()),
            "feedback_gate_abs_mean": float(self.feedback.gate.detach().abs().mean()),
        }

    def liaison_params(self) -> dict:
        n_lat = sum(p.numel() for p in self.latent.parameters())
        n_fb = sum(p.numel() for p in self.feedback.parameters())
        return {"adapter": n_lat, "feedback": n_fb, "total_liaison": n_lat + n_fb}


def signal_tensor(texts: list[str]) -> torch.Tensor:
    """Signal AXONE 256-D par texte (encode_signal sur les jetons AXONE)."""
    return torch.tensor([encode_signal(tokenize(t)) for t in texts], dtype=torch.float32)
