"""Couche SG-JEPA pour les mots sur le socle P.U.L.S.E. reel.

Composants (parametres exacts, mesures par test) :
- WordEncoder 48->256->256 (LayerNorm + 2 Linear)        78 432 p
- ActionGravityEncoder Conv1d(40->128,k=3)+Linear(128->256) 48 512 p
- GRUPredictor 2 couches residuelles largeur 128        395 392 p
- Injector Linear(256->48) + gate(48) init 0             12 384 p
Total couche GRU 534 720 p ; socle 605 538 ; ensemble 1 140 258 p.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sgjepa_data import word_index_batch, pool_word_tensor
from actions import N_ACTIONS, N_GRAV, D_COND


class WordEncoder(nn.Module):
    """s_w (B,W,48) -> z_w (B,W,256)."""

    def __init__(self, d_model: int = 48, d_z: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_z)
        self.fc2 = nn.Linear(d_z, d_z)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.fc1.weight)
            self.fc1.bias.zero_()
            nn.init.xavier_uniform_(self.fc2.weight)
            self.fc2.weight.mul_(0.5)
            self.fc2.bias.zero_()

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(self.norm(s))))


class ActionGravityEncoder(nn.Module):
    """Condition (B,T,40) -> c_t (B,T,256) : Conv1d(k=3)+SiLU+Linear."""

    def __init__(self, d_cond: int = D_COND, hidden: int = 128, d_z: int = 256):
        super().__init__()
        self.conv = nn.Conv1d(d_cond, hidden, kernel_size=3, padding=1)
        self.out = nn.Linear(hidden, d_z)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        squeeze = cond.dim() == 2
        if squeeze:
            cond = cond.unsqueeze(1)
        x = cond.transpose(1, 2)  # (B,40,T)
        x = F.silu(self.conv(x)).transpose(1, 2)  # (B,T,128)
        out = self.out(x)
        return out[:, 0] if squeeze else out


class Injector(nn.Module):
    """z_w (B,W,256) -> gate(48) * W_out(z_w) (B,W,48), gate init exactement 0."""

    def __init__(self, d_z: int = 256, d_model: int = 48):
        super().__init__()
        self.out = nn.Linear(d_z, d_model)
        self.gate = nn.Parameter(torch.zeros(d_model))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.gate * self.out(z)


class ResGRULayer(nn.Module):
    def __init__(self, d_pred: int = 128, d_z: int = 256):
        super().__init__()
        self.prep = nn.Linear(d_pred + d_z + d_pred, d_pred)  # 512 -> 128
        self.gru = nn.GRU(d_pred, d_pred, num_layers=1)

    def forward(self, cur: torch.Tensor, c: torch.Tensor, h: torch.Tensor):
        u = F.silu(self.prep(torch.cat([cur, c, h.squeeze(0)], dim=-1)))
        o, h_new = self.gru(u.unsqueeze(0), h)
        cur = cur + o.squeeze(0)
        return cur, h_new


class GRUPredictor(nn.Module):
    """Predicteur recurrent 2 couches residuelles, largeur 128, entree z/c 256."""

    def __init__(self, d_z: int = 256, d_pred: int = 128, n_layers: int = 2):
        super().__init__()
        self.d_z = d_z
        self.d_pred = d_pred
        self.n_layers = n_layers
        self.in_proj = nn.Linear(d_z, d_pred)
        self.layers = nn.ModuleList([ResGRULayer(d_pred, d_z) for _ in range(n_layers)])
        self.out_proj = nn.Linear(d_pred, d_z)

    def forward(self, z_seq: torch.Tensor, c_seq: torch.Tensor, h_states=None):
        b, t, _ = z_seq.shape
        x = self.in_proj(z_seq)
        if h_states is None:
            h_states = [z_seq.new_zeros(1, b, self.d_pred) for _ in range(self.n_layers)]
        outs = []
        for step in range(t):
            cur = x[:, step]
            new_h = []
            for layer, h in zip(self.layers, h_states):
                cur, h2 = layer(cur, c_seq[:, step], h)
                new_h.append(h2)
            h_states = new_h
            outs.append(self.out_proj(cur))
        return torch.stack(outs, dim=1), h_states

    def step_single(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward(z.unsqueeze(1), c.unsqueeze(1))
        return out[:, -1]

    def rollout(self, z_hist: torch.Tensor, c_hist: torch.Tensor,
                c_future: torch.Tensor, k_steps: int) -> torch.Tensor:
        """z_hist (B,H,256), c_hist (B,H,256), c_future (B,K,256) -> preds (B,K,256)."""
        out, h = self.forward(z_hist, c_hist)
        feed = out[:, -1]
        preds = [feed]
        for k in range(1, k_steps):
            o, h = self.forward(feed.unsqueeze(1), c_future[:, k:k + 1], h_states=h)
            feed = o[:, -1]
            preds.append(feed)
        return torch.stack(preds, dim=1)


class PulseSGJEPA(nn.Module):
    """Socle P.U.L.S.E. + couche SG-JEPA injectee apres emb + memory."""

    def __init__(self, base: nn.Module, seed: int = 0, variant: str = "sgjepa_gru",
                 tok=None):
        super().__init__()
        self.variant = variant
        self.base = base
        self.d_model = base.d_model
        self.tok = tok
        if variant == "ctrl":
            self.word_encoder = None
            self.action_encoder = None
            self.predictor = None
            self.injector = None
            return
        if variant != "sgjepa_gru":
            raise ValueError(f"variante non implementee : {variant!r}")
        # Graine locale pour ne pas decaler l'init du socle deja construit.
        g = torch.Generator(device="cpu").manual_seed(7_000_003 + int(seed) * 7919)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=g).item()))
            self.word_encoder = WordEncoder(self.d_model, 256)
            self.action_encoder = ActionGravityEncoder(D_COND, 128, 256)
            self.predictor = GRUPredictor(256, 128, 2)
            self.injector = Injector(256, self.d_model)

    def set_tok(self, tok):
        self.tok = tok

    def layer_modules(self):
        return [self.word_encoder, self.action_encoder, self.predictor, self.injector]

    def layer_params(self):
        out = []
        for mod in self.layer_modules():
            if mod is not None:
                out.extend(list(mod.parameters()))
        return out

    def base_params(self):
        return list(self.base.parameters())

    def injector_params(self):
        return list(self.injector.parameters()) if self.injector is not None else []

    def forward(self, x: torch.Tensor, word_index: torch.Tensor | None = None,
                return_internals: bool = False) -> dict:
        if self.variant == "ctrl":
            return {"logits": self.base(x)["logits"]}
        h_pre = self.base.emb(x)
        h_pre = h_pre + self.base.memory(h_pre)
        if word_index is None:
            if self.tok is None:
                raise ValueError("word_index ou tok requis pour injecter la couche")
            word_index, n_words = word_index_batch(x, self.tok)
        else:
            n_words = int(word_index.max().item()) + 1 if word_index.numel() else 1
            n_words = max(n_words, 1)
        s_w, valid, cnt = pool_word_tensor(h_pre, word_index, n_words)
        z_w = self.word_encoder(s_w)
        r_w = self.injector(z_w)  # (B,W,48), exactement 0 si gate=0
        # Injection causale a la frontiere de mot : le latent du mot w n'est
        # injecte qu'aux positions STRICTEMENT posterieures a son dernier token.
        # A la position t, on injecte donc le dernier mot deja termine avant t
        # (le mot precedent), jamais un mot qui contient t ou le suit. Le mot
        # courant n'est lu que par le pooling complet (cible JEPA auxiliaire),
        # jamais reinjecte dans ses propres tokens. Gate=0 => token_r=0 exact.
        ended = torch.where(word_index >= 0, word_index,
                            torch.full_like(word_index, -1))
        last_flag = torch.ones_like(word_index, dtype=torch.bool)
        if h_pre.shape[1] > 1:
            last_flag[:, :-1] = word_index[:, :-1] != word_index[:, 1:]
        ended = torch.where(last_flag, ended, torch.full_like(ended, -1))
        prefix = torch.cummax(ended, dim=1).values
        prev = torch.full_like(word_index, -1)
        if h_pre.shape[1] > 1:
            prev[:, 1:] = prefix[:, :-1]
        idx = prev.clamp(min=0)
        mask = (prev >= 0).to(h_pre.dtype).unsqueeze(-1)
        token_r = r_w.gather(1, idx.unsqueeze(-1).expand_as(h_pre)) * mask
        h = h_pre + token_r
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
            out.update({"h_pre": h_pre, "s_words": s_w, "z_words": z_w,
                        "word_valid": valid, "word_counts": cnt,
                        "word_index": word_index})
        return out

    def gates_info(self) -> dict:
        if self.variant == "ctrl":
            return {}
        gate = self.injector.gate.detach()
        return {
            "gate_abs_mean": float(gate.abs().mean()),
            "gate_norm": float(gate.norm()),
            "gate_numel": int(gate.numel()),
        }

    def param_groups_counts(self) -> dict:
        def count(mod):
            return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0

        return {
            "base": count(self.base),
            "encodeur_mot": count(self.word_encoder),
            "encodeur_action_gravite": count(self.action_encoder),
            "predicteur_GRU": count(self.predictor),
            "pont_injection": count(self.injector),
            "couche": sum(count(m) for m in self.layer_modules()),
            "total": int(sum(p.numel() for p in self.parameters())),
        }
