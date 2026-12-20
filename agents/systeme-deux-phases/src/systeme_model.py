"""Modele etendu du systeme en deux phases.

Reference : PulseRefV6 (PULSE 605 538 p + pont MLP dense 384, 642 978 p),
poids ref_v6_s<seed>.pt inchanges.

Ajouts (tous branches par une porte initialisee exactement a 0) :
- KeyBridge : reconnaissance, 260 cles + tete de tache 10 classes ;
- couche SG-JEPA logique : WordEncoder, ActionGravityEncoder, GRUPredictor,
  Injector (gate 48 dimensions a 0), importee du chantier sg-jepa-causal ;
- porte "je ne sais pas" apprise (UnknownGate, gate a 0), hors logits.

A porte nulle, les logits du modele etendu doivent etre identiques au bit pres
a ceux de la reference. Le test bloquant est test_zero_gate.py.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sgjepa_model import (ActionGravityEncoder, GRUPredictor, Injector,
                          WordEncoder)
from sgjepa_data import pool_word_tensor, word_index_batch
from actions import D_COND


class KeyBridge(nn.Module):
    """Reconnaissance : 260 cles apprises, requete, residu et 10 logits de tache.

    Copie de la couche existante (assemblage-v6/src/v3_model.py), avec une porte
    scalaire initialisee exactement a 0.
    """

    def __init__(self, d_model: int = 48, n_keys: int = 260, n_tasks: int = 10, seed: int = 0):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(2_000_003 + int(seed) * 7919)
        self.keys = nn.Parameter(torch.randn(n_keys, d_model, generator=g) * 0.05)
        self.q = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(4.0)))
        key_tasks = torch.arange(n_keys, dtype=torch.long) % n_tasks
        self.register_buffer("task_mask", F.one_hot(key_tasks, n_tasks).float())
        self.n_tasks = n_tasks

    def forward(self, h: torch.Tensor):
        q = F.normalize(self.q(h), dim=-1)
        k = F.normalize(self.keys, dim=-1)
        scale = F.softplus(self.log_scale) + 0.1
        attn_logits = (q @ k.T) * scale
        attn = torch.softmax(attn_logits, dim=-1)
        retrieved = attn @ self.keys
        residual = self.gate * self.out(retrieved)
        task_probs = attn @ self.task_mask
        key_task_logits = torch.log(task_probs.clamp_min(1e-8))
        return residual, task_probs, key_task_logits


class UnknownGate(nn.Module):
    """Porte apprise 'je sais / je ne sais pas' sur l'etat cache moyenne.

    Sortie scalaire dans [0, 1] ; a l'initialisation la porte vaut 0 donc la
    sortie est exactement 0.5, sans modifier les logits du modele de langue.
    """

    def __init__(self, d_model: int = 48):
        super().__init__()
        self.head = nn.Linear(d_model, 1)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        pooled = h.mean(dim=1)
        return 0.5 + self.gate * torch.tanh(self.head(pooled)).squeeze(-1)


class SystemeEtendu(nn.Module):
    """PulseRefV6 + reconnaissance + JEPA logique + porte 'je ne sais pas'."""

    def __init__(self, ref_v6: nn.Module, seed: int = 0):
        super().__init__()
        self.ref = ref_v6
        self.base = ref_v6.base
        self.mlp = ref_v6.mlp
        self.d_model = ref_v6.d_model
        self.tok = None
        self.key = KeyBridge(self.d_model, seed=seed)
        g = torch.Generator(device="cpu").manual_seed(7_000_003 + int(seed) * 7919)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=g).item()))
            self.jepa_word = WordEncoder(self.d_model, 256)
            self.jepa_action = ActionGravityEncoder(D_COND, 128, 256)
            self.jepa_predictor = GRUPredictor(256, 128, 2)
            self.jepa_injector = Injector(256, self.d_model)
        self.unknown = UnknownGate(self.d_model)

    def set_tok(self, tok) -> None:
        self.tok = tok

    def new_modules(self) -> list[nn.Module]:
        return [self.key, self.jepa_word, self.jepa_action,
                self.jepa_predictor, self.jepa_injector, self.unknown]

    def new_params(self) -> list[nn.Parameter]:
        out = []
        for mod in self.new_modules():
            out.extend(list(mod.parameters()))
        return out

    def gates_info(self) -> dict:
        return {
            "key_gate": float(self.key.gate.detach()),
            "key_gate_numel": int(self.key.gate.numel()),
            "jepa_gate_abs_max": float(self.jepa_injector.gate.detach().abs().max()),
            "jepa_gate_abs_mean": float(self.jepa_injector.gate.detach().abs().mean()),
            "jepa_gate_numel": int(self.jepa_injector.gate.numel()),
            "unknown_gate": float(self.unknown.gate.detach()),
            "unknown_gate_numel": int(self.unknown.gate.numel()),
        }

    def param_groups_counts(self) -> dict:
        def count(mod):
            return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0

        groups = {
            "reference": count(self.ref),
            "key_reconnaissance": count(self.key),
            "jepa_word_encoder": count(self.jepa_word),
            "jepa_action_encoder": count(self.jepa_action),
            "jepa_predictor": count(self.jepa_predictor),
            "jepa_injector": count(self.jepa_injector),
            "jepa_layer": sum(count(m) for m in (self.jepa_word, self.jepa_action,
                                                  self.jepa_predictor, self.jepa_injector)),
            "unknown_gate": count(self.unknown),
        }
        groups["ajouts"] = groups["key_reconnaissance"] + groups["jepa_layer"] + groups["unknown_gate"]
        groups["total"] = int(sum(p.numel() for p in self.parameters()))
        return groups

    def _jepa_token_residual(self, h_pre: torch.Tensor, word_index: torch.Tensor,
                             n_words: int) -> tuple[torch.Tensor, dict]:
        s_w, valid, cnt = pool_word_tensor(h_pre, word_index, n_words)
        # Le tronc ne recoit pas le gradient de la perte JEPA : seuls les
        # modules JEPA apprennent sur cette representation detachee.
        z_w = self.jepa_word(s_w.detach())
        r_w = self.jepa_injector(z_w)  # (B,W,48), exactement 0 si gate=0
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
        return token_r, {"s_words": s_w, "z_words": z_w, "word_valid": valid, "word_counts": cnt}

    def forward(self, x: torch.Tensor, word_index: torch.Tensor | None = None,
                return_internals: bool = False) -> dict:
        h_pre = self.base.emb(x)
        h_pre = h_pre + self.base.memory(h_pre)

        internals = {"h_pre": h_pre}
        if word_index is None and self.tok is not None:
            word_index, n_words = word_index_batch(x, self.tok)
        elif word_index is not None:
            n_words = int(word_index.max().item()) + 1 if word_index.numel() else 1
            n_words = max(n_words, 1)
        if word_index is not None:
            token_r, jinfo = self._jepa_token_residual(h_pre, word_index, n_words)
            h = h_pre + token_r
            internals.update(jinfo)
            internals["word_index"] = word_index
        else:
            h = h_pre

        r_key, task_probs, _ = self.key(h)
        # Les logits de tache ne doivent pas entrainer le tronc hors porte.
        _, _, key_task_logits = self.key(h.detach())
        h = h + r_key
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
            out.update(internals)
            out.update({"task_probs": task_probs, "key_task_logits": key_task_logits,
                        "unknown_prob": self.unknown(h), "hidden": h})
        return out


def build_extended(seed: int = 0, load_reference: bool = True):
    """Construit le modele etendu ; charge les poids ref_v6 dans base et mlp."""
    from systeme_common import build_reference, load_ref_payload
    if load_reference:
        ref, payload, path = build_reference(seed)
    else:
        payload, path = load_ref_payload(seed)
        from model_v6 import PulseRefV6
        from pulse.langue import build_model
        from systeme_common import cfg_from_payload
        ref = PulseRefV6(build_model(cfg_from_payload(payload)), hidden=384, seed=seed)
    model = SystemeEtendu(ref, seed=seed)
    return model, payload, path
